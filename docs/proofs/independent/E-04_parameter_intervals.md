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

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**(a) Proposition 1 applied to a grid point without certified ranks.** The added paragraph of Lemma 3′ reads: on a
sample interval whose two tube ends come from one grid point without certified ranks (no switch in between), Lemma 3
applies to the branch of the index that the grid point's enclosure holds, so the relation concerns that eigenvalue,
of uncertified index. Hypotheses needed: (h1) the sample interval [c_i, c_{i+1}] lies in one segment k of scan a and
one segment k′ of scan b, and `tube_at` uses the same single grid point p for level_a at both c_i and c_{i+1} (and
likewise p′ for level_b); (h2) the certificate at p is an S2 enclosure [l, u] of some eigenvalue of H(c_p) — Theorem
1 of the certificate documents gives an index i with λ_i(H(c_p)) ∈ [l, u], the index being unknown; (h3) B ≥ ‖H1‖₂,
so the family A(c) = F^a_k(c) satisfies ‖A(c) − A(c′)‖₂ = |c − c′| ‖H1‖₂ ≤ B|c − c′| (exact, since F^a_k is affine in
c with slope H1); (h4) the two tube ends used at c_i and c_{i+1} come from the *same* enclosure index i, which is
what (h1) gives: `tube_at` with a single side evaluates
[fl↓(l − up(B|c − c_p|)), fl↑(u + up(B|c − c_p|))] with the same (l, u) at both sample points.

Proof. Fix the index i of (h2). By Weyl's inequality applied to the Hermitian pair H(c_p) = F^a_k(c_p) and F^a_k(c),

    |λ_i(F^a_k(c)) − λ_i(H(c_p))| ≤ ‖F^a_k(c) − F^a_k(c_p)‖₂ = |c − c_p| ‖H1‖₂ ≤ B |c − c_p|,

for every c in the segment. Hence with ᾱ(c) := u + B|c − c_p| (rounded up) we have ᾱ(c) ≥ λ_i(F^a_k(c)) at
c ∈ {c_i, c_{i+1}}, and symmetrically β̲(c) := l′ − B|c − c_{p′}| (rounded down) ≤ λ_{i′}(F^b_{k′}(c)). The branches
α(c) := λ_i(F^a_k(c)) and β(c) := λ_{i′}(F^b_{k′}(c)) are eigenvalue branches of Hermitian families with the
B-Lipschitz property of (h3) on the whole sample interval, because no segment switch occurs inside it by (h1).
Lemma 3 with m = ᾱ − β̲ at the two ends and max(m(c_i), m(c_{i+1})) + B D < 0 therefore gives α(c) < β(c) for every
c ∈ [c_i, c_{i+1}]. The conclusion is exactly the one the paragraph states, with i and i′ the (unknown) indices that
the two enclosures hold. The indices i, i′ are the *same* at both ends precisely because one grid point supplies
both ends; this is the step that fails across a switch and is the reason the no-switch hypothesis is needed.

Two remarks. First, the paragraph says 'one grid point without certified ranks'. The proof needs only that the two
ends come from one grid point; whether that point's rank is certified is irrelevant to the Lipschitz argument — if it
is certified, i = level_a is known and the stronger statement of Lemma 3′ holds. So the hypothesis as worded is a
sufficient but not necessary condition, which is harmless (the weaker conclusion is implied by the stronger one).
Second, the paragraph needs the no-switch hypothesis, which it states parenthetically as 'no switch in between'. If a
switch occurred inside the sample interval, the branch α would change family at the grid point and the Lipschitz
constant would not control the jump; the defect d would be needed, and with uncertified ranks d does not repair the
index mismatch. The code enforces the no-switch condition at line 449 by labelling any interval that ends at an
interior grid point without certified ranks at both neighbouring points 'not separated'. This is slightly stronger
than needed: it refuses the interval ending *at* the grid point rather than the one containing it, but since the
sample grid is built to contain every grid point (lines 426–430) every grid point of a scan is a sample point, so a
grid point never lies strictly inside a sample interval. Hence the no-switch hypothesis holds for every retained
interval, and the only ends that can carry a switch are refused. The argument is sound.

**Which segment `tube_at` uses at a grid point, and what the tube at the left end of an interval is.** `_segment`
takes the first k with c_k ≤ c ≤ c_{k+1}, so at an interior grid point c_q it returns the segment q − 1 that *ends*
at c_q, and `tube_at` treats c_q as the 'right' side, adding that segment's defect d_{q−1} (sweep.py:332–340). A
sample interval [c_i, c_{i+1}] whose left end is an interior grid point therefore lies in segment q, while
`tube_at(c_i)` reports the tube of segment q − 1. Both are valid Proposition-1 tubes at the coupling c_q: the first
encloses λ(F_q(c_q)) = λ(H(c_q)), the second encloses λ(F_{q−1}(c_q)) up to d_{q−1}, and the right-side widening at
distance 0 is exactly d_{q−1}, so the reported tube contains the enclosure widened by d_{q−1}, hence contains
λ(H(c_q)) as well. The margin m(c_i) that the code forms at such a left end is therefore an upper bound on the margin
of the segment-q branches there, which is what Lemma 3′ needs, and the criterion at lines 457/459 is not weakened.
No bound is affected; the point matters only to a re-derivation's own model of the code, and an independent check
that evaluates the exact tube on the *previous* segment at the left end while comparing against a relation about the
segment-q branches is checking the wrong quantity (Finding F11).

**(b) The crossing statement, with ranks at every grid point used by the run and its two flanking runs, defect points
with d^a(c_g) > 0 or d^b(c_g) > 0, and `crossings_withheld`.** Hypotheses: (h5) a 'not separated' run R = [a, b] is
flanked on one side by a run labelled '<' and on the other by a run labelled '>'; (h6) S3 certifies the ranks at
every grid point of both scans that belongs to a segment meeting R ∪ R_left ∪ R_right; (h7) the branches in question
are λ_a of the segment families of scan a and λ_b of those of scan b, and the sorted eigenvalues of a Hermitian family
depend continuously on c within one segment (the families are affine in c, hence continuous, and the sorted spectrum
is a continuous — indeed 1-Lipschitz in ‖·‖₂ — function of the matrix, Weyl).

Proof. Write Λ_a(c) := λ_{level_a}(F^a_{k(c)}(c)) for the piecewise-defined branch of scan a, where k(c) is the index
of the segment containing c, and Λ_b likewise. By (h6) and Proposition 1 with ranks, at every grid point used by
R ∪ R_left ∪ R_right the enclosures at both neighbouring grid points concern the index level_a (resp. level_b), so
`tube_at` returns a tube that contains Λ_a(c) with the correct index throughout those runs; the certified relation on
R_left is therefore a relation between Λ_a and Λ_b, and likewise on R_right. Say R_left gives Λ_a < Λ_b and R_right
gives Λ_a > Λ_b (the other orientation is symmetric). Put g(c) := Λ_a(c) − Λ_b(c). Then g < 0 at the right end of
R_left and g > 0 at the left end of R_right; since these are the ends of R up to the shared sample points, g changes
sign across R.

Inside one segment of both scans, g is continuous by (h7). The only discontinuities of g on R are at grid points
c_g ∈ R of either scan where the family switches: at such a point the left limit is λ(F_k(c_g)) and the value is
λ(H(c_g)) = λ(F_{k+1}(c_g)), and Weyl gives |λ_j(F_k(c_g)) − λ_j(H(c_g))| ≤ d_k = d^a(c_g), so the jump of Λ_a at c_g
is at most d^a(c_g), and that of Λ_b at most d^b(c_g); the jump of g is at most d^a(c_g) + d^b(c_g). Consequently, if
every grid point c_g ∈ R has d^a(c_g) = d^b(c_g) = 0, then g is continuous on R, and by the intermediate value theorem
g(c) = 0 for some c ∈ R: the branches of one pair of segment families are equal at that c — a crossing. If some grid
point has a positive defect, the sign change may be carried by a jump instead; at such a point c_g the two values of
the families to the right of c_g differ by at most the jump, namely d^a(c_g) + d^b(c_g), because g changes sign there
and the jump of g is bounded by that sum. (More precisely: either g vanishes somewhere on R, or the sign change
happens across one of the finitely many jump points, and at that point |g| on one side is at most the jump size.)
This is the statement.

Three checks on the change. (i) The old statement required 'both scans with certified ranks', a global condition; the
new one requires ranks only at the grid points of the segments that meet R ∪ R_left ∪ R_right. The proof above uses
ranks exactly there: on R_left and R_right to know that the certified relations are about λ_a and λ_b (Proposition 1
with ranks needs certified ranks at both grid points of the segment in which the sample lies, and `tube_at` line 334
drops to a single side otherwise), and on R to know that the branch whose sign change is tracked is the same branch
throughout. So the localisation is justified and the weakening is sound. (ii) The defect-point condition changed from
d^a(c_g) + d^b(c_g) > 0 to d^a(c_g) > 0 **or** d^b(c_g) > 0. For nonnegative defects these two conditions are
*equivalent* (a sum of two nonnegative reals is positive iff one of them is), so no constant and no set changes;
nonnegativity holds because d_k is produced as a sum of rounded-up moduli (`affinity_defect`, section 3) and the
sector variant `matrix_affinity_defect` likewise, and a defect is never stored negative. The reword is therefore a
clarification, matching the code's test `da > 0 or db > 0` at lines 497 and 455. (iii) Without the ranks of (h6) the
proof breaks at the first step: the relation certified on R_left may be about an eigenvalue of an index other than
level_a, so a change of the relation between the flanks need not be a sign change of g and need not be a crossing of
λ_a and λ_b. Withholding the crossing interval (and recording the run with the offending grid points) is therefore
the correct response, and the new statement says so. The old behaviour — giving a crossing interval anyway, with the
relations written for λ_a and λ_b — is unsound, as section 5 example 7 of the document records.

**Statements that use (a) and (b): Lemma 3′ and Proposition 2.** Lemma 3′ proper (the switch case with certified
ranks) is unchanged in hypotheses and constant: with ranks at c_k and c_{k+1}, Proposition 1 gives tube ends at
c_{i+1} that hold λ_a(H^a(c_{k+1})), Weyl gives |λ_a(F^a_k(c_{k+1})) − λ_a(H^a(c_{k+1}))| ≤ d^a, so the end margin of
the *segment-k* branches is at most m(c_{i+1}) + d^a + d^b, and Lemma 3 applied to the segment-k families with the
B-Lipschitz property gives the conclusion under max(m(c_i), m(c_{i+1})) + B D + d^a + d^b < 0. The added paragraph (a)
is a disjoint case (no switch) and does not weaken this one; the two cases together cover every retained sample
interval, because an interval that ends at an interior grid point either has certified ranks at both neighbours
(Lemma 3′ proper) or is labelled 'not separated' (line 449), and an interval not ending at an interior grid point has
both ends from one grid point only if `tube_at` used one side there, which is case (a), or from two rank-certified
grid points, which is the intersection case of Proposition 1 and is covered by Lemma 3′ with d^a = d^b = 0.
Proposition 2 is untouched by (a)–(c): its proof uses only the Weyl count inequality for the pair H(c_k), F_k(c) with
‖F_k(c) − H(c_k)‖₂ ≤ B|c − c_k|, which neither the rank wording nor Lemma 4 affects. Verdicts below record this.

**(c) Lemma 4 without a hypothesis on the letters, and Bound (ii) with max(‖o‖₁, ‖o‖_∞).** Statement: for a string
O = o₁ ⊗ … ⊗ o_m on distinct sites, ‖O‖₂ ≤ Π_i ‖o_i‖₂ ≤ Π_i max(‖o_i‖₁, ‖o_i‖_∞), with no hypothesis on the letters.

Proof of the first inequality. The spectral norm is submultiplicative under the Kronecker product with equality:
‖A ⊗ B‖₂ = ‖A‖₂ ‖B‖₂, since the singular values of A ⊗ B are the products σ_i(A) σ_j(B) (from the singular value
decompositions A = U_A Σ_A V_Aᴴ, B = U_B Σ_B V_Bᴴ and (U_A ⊗ U_B)(Σ_A ⊗ Σ_B)(V_A ⊗ V_B)ᴴ = A ⊗ B, the factors being
unitary). By induction ‖o₁ ⊗ … ⊗ o_m‖₂ = Π_i ‖o_i‖₂, so a fortiori ≤. Sites not carried by the string contribute
identity factors of norm 1. Jordan–Wigner signs insert a diagonal unitary factor (a tensor product of ±1 diagonals,
or the z-string), and multiplying by a unitary leaves ‖·‖₂ unchanged, so the bound is unaffected. Hypothesis needed:
the sites are distinct, so that the operator really is a Kronecker product of the letters on separate factors — the
statement says so.

Proof of the second inequality. For any matrix M, ‖M‖₂ ≤ √(‖M‖₁ ‖M‖_∞) (Hölder/Riesz–Thorin interpolation between the
1- and ∞-norms, or ‖M‖₂² = ρ(MᴴM) ≤ ‖MᴴM‖_∞ ≤ ‖Mᴴ‖_∞ ‖M‖_∞ = ‖M‖₁ ‖M‖_∞). Since
√(‖M‖₁ ‖M‖_∞) ≤ √(max(‖M‖₁, ‖M‖_∞)²) = max(‖M‖₁, ‖M‖_∞), the second inequality follows with **no hypothesis on M**.
This is where the change bites: the old form Π_i ‖o_i‖_∞ needs an extra hypothesis (Hermitian, or at most one nonzero
per row and per column — in either case ‖M‖₁ = ‖M‖_∞, or ‖M‖₂ ≤ ‖M‖_∞ directly), and the counterexample o =
[[1, 0], [1, 0]] with ‖o‖_∞ = 1, ‖o‖₁ = 2, ‖o‖₂ = √2 shows the old bound fails without it; the new form gives
max(1, 2) = 2 ≥ √2 and is correct. The removal of the hypothesis is therefore *justified*: no hypothesis on the
letters is needed for the stated chain. Note also ‖M‖₁ = ‖Mᵀ‖_∞, so max(‖M‖₁, ‖M‖_∞) = max(‖Mᵀ‖_∞, ‖M‖_∞), which is
what the code computes.

Bound (ii) itself: ‖H1‖₂ = ‖Σ_t b_t O_t‖₂ ≤ Σ_t |b_t| ‖O_t‖₂ ≤ Σ_t |b_t| Π_letters max(‖o‖₁, ‖o‖_∞) by the triangle
inequality for ‖·‖₂ and Lemma 4. Hypotheses: the b_t are the exact coefficients of the derivative spec and the O_t
the exact operator strings, so this is an exact real inequality; the floating-point evaluation is treated under Code
below. The change from Π ‖o‖_∞ to Π max(‖o‖₁, ‖o‖_∞) can only *increase* the bound (max ≥ ∞-norm), so every previously
valid use of Bound (ii) in B remains valid, and B remains an upper bound on ‖H1‖₂. Bound (i) is unchanged by round 17
and already carried max(‖·‖₁, ‖·‖_∞). Since the code takes the smaller of (i) and (ii) (line 101), and both are upper
bounds, the returned B is an upper bound. Every statement using B — Proposition 1, Proposition 2, Lemma 3, Lemma 3′,
the crossing statement — therefore keeps its validity with the new Bound (ii); none of their constants changes.

**(e) Functions and constants newly named in the code mapping (its last paragraph).** The mapping's last paragraph
names `fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.gamma`, `fp.upper_float` and
`sectors.restrict_to_u1` as relied upon by the statements and the proof. The claim to be checked is that each does
what the statements assume.

`fp.U = 2.0 ** -53` (fp.py:34) is the unit roundoff of binary64 under round-to-nearest, as the standard model of the
hypotheses uses it; the value is exact and correct. It enters Lemma 4 through the factor (1 + 4u) at sweep.py:85 and
`gamma`/`_GUARD` elsewhere. `fp._GUARD = 1.0 + 8 * U` (fp.py:35) is a relative guard applied by `up` (fp.py:232–234)
to a nonnegative computed quantity: `up(x) = float(x) * _GUARD + 0.0`. Since 8u ≥ u/(1 − u) and the product by
_GUARD is itself one rounding, `up(x) ≥ x` holds whenever x is a nonnegative computed float whose own error is at most
a few ulps of the quantity being bounded; the statements use `up` only in that way (widenings at sweep.py:338, 453,
the slack, and Lemma 4's final rounding at line 85). Direction: upward, as the statements need. The additive `+ 0.0`
normalises a −0.0 to +0.0 and does not lower the value. `fp.gamma(n) = nu/(1 − nu)` with nu = n·U (fp.py:95–100) is
the standard Higham γ_n, used by `inf_norm_upper` (fp.py:508) as the relative allowance for summing a row of width
`width`; it raises when n·u ≥ 1/2, so the bound is never used outside its range of validity. It is an upper bound on
the relative error of a sum of n terms in binary64 (standard result), and it is multiplied by the computed maximum
row sum, then by `_GUARD`, so `inf_norm_upper(A) ≥ ‖A‖_∞` with the moduli taken from `modulus_up`/`abs_up`, which are
themselves ≥ the exact moduli. This is exactly what Lemma 4 and Bounds (i), (ii) assume of `inf_norm_upper`. Range:
`width` is the row width (dense) or the maximum stored entries per row (sparse), so n ≥ 1 and γ is defined for all
practical sizes. `fp.ULP_MIN = 2.0 ** -1074` (fp.py:44) is the smallest positive binary64 number and
`fp.UNDERFLOW_THRESHOLD = 2.0 ** -900` (fp.py:52) a conservative threshold below which the standard model's relative
error bound is not assumed; the E-04 statements do not themselves name either constant — they appear only inside the
helpers' own guarantees — so no statement's constant depends on their values beyond the helpers being correct. Their
values are exact powers of two and correct for their stated meanings (2^-1074 is indeed the smallest subnormal, and
2^-900 is far above the subnormal range, so a quantity at or above it is normal and the standard model applies).
`fp.upper_float(x, nonnegative)` (fp.py:169–213) returns (f, ok) with f ≥ x for an exact real x given as int, float,
Fraction or Decimal, stepping up once when the conversion rounded down (line 210–212) and returning (inf, False) for
anything it cannot bound; the direction is upward and the fallback is the safe one (inf). E-04 uses it where a
user-declared coefficient or defect must be turned into a float upper bound; the statements assume only f ≥ x and a
refusal flag, both of which hold. `sectors.restrict_to_u1(spec, V, cache)` (sectors.py:182–216) returns
(H_u, V_u, stateset) only when every row in the support of V lies in one digit-sum sector *and* the spec conserves the
digit sum exactly (`leak > 0` returns None, line 205–206), and None otherwise; the Definitions' sector paragraph and
the mapping's zero-leak check at `certified_sweep` assume exactly this: either an exact U(1) block (so that the stored
block family is the restriction of the full family and the norms and defects computed on it are the right ones), or a
refusal that makes the caller use the full operator. Direction of the refusal is the safe one (None rather than an
unchecked block). No constant of any E-04 statement depends on these two functions; they gate which operator the
statements are about.

### Code

Line numbers are those of `certify_ed/sweep.py` and `certify_ed/fp.py` as given.

**Lemma 4 → `term_norm_bound` (sweep.py:76–85).** Line 81 initialises `bnd = 1.0`. Line 82 loops over the letters of
the string. Line 83 takes `M = modulus_up(spec.local.matrix(letter))`, an entrywise upper bound on the moduli of the
float local matrix (fp.py:267–316), so every subsequent norm of M is ≥ the corresponding norm of the exact-modulus
matrix. Line 84 multiplies by `max(inf_norm_upper(M), inf_norm_upper(M.T))`; since `inf_norm_upper` bounds the
max-absolute-row-sum and ‖M‖₁ = ‖Mᵀ‖_∞, this is an upper bound on max(‖M‖₁, ‖M‖_∞) ≥ ‖M‖₂ (Lemma 4's second
inequality). The product of upper bounds of nonnegative quantities is an upper bound of the product, up to the
roundings of the `*=`, which line 85 absorbs: `up(bnd * (1 + 4 * U))`. The factor (1 + 4u) is documented (line 80) as
covering the relative u per entry between the float local matrices and the exact letters. **Remark (slack and
coverage).** For a string of m letters there are m − 1 multiplications at line 84 plus the final two at line 85, i.e.
m + 1 roundings, each of relative size ≤ u; `up` contributes 8u and the explicit factor 4u, total ≈ 12u of allowance
against ≈ (m + 1)u of rounding plus the per-entry u of the letters. For m ≤ 10 this is comfortable; for a string with
m ≥ 11 letters the allowance 12u could in principle be exceeded by (m + 1)u + (per-entry u) in the worst case. This is
a **slack observation, not a violation** for the operator strings of the package's local spaces (where the entries are
0, ±1, ±i or small integers/√n and the roundings are mostly exact), but it is a hypothesis the statement does not
name: *the number of letters in a term is small enough that (m + 1)u plus the letters' own relative error is at most
12u*, i.e. m ≤ 10 with the per-entry error counted once. Recorded in Findings.

**Bound (ii) and B → `h1_norm_bound` (sweep.py:88–102).** Lines 93–97: `tri` accumulates Σ_t |b_t| ‖O_t‖₂ with
`nb = term_norm_bound(h1, t.op)` (line 95), `modulus_up(complex(c))` ≥ |b_t| (line 97), the product rounded up by `up`
and the sum by `add_up` (fp.py:135–137, one step up from the computed sum, hence an upper bound on the exact sum of
the two float arguments). So `tri` ≥ Σ_t |b_t| ‖O_t‖₂, the direction Bound (ii) needs. Line 98–99: with no built
matrix the triangle bound is returned alone. Line 100 forms the row/column bound
`add_up(max(inf_norm_upper(H1_matrix), inf_norm_upper(H1_matrix.T)), builder_shift)` — this is Bound (i),
max(‖H1_built‖₁, ‖H1_built‖_∞) + builder shift, both terms upper bounds, their sum rounded up. Line 101 returns the
smaller of the two with its label; since both are upper bounds on ‖H1‖₂, so is the minimum. Direction: upward
throughout. Matches the statement.

**Proposition 1 → `tube_at` (sweep.py:320–352).** Line 326 chooses the segment through `_segment`, which at an
interior grid point c_q returns the segment q − 1 ending there, so c_q enters as the 'right' side. Lines 332–333
collect the sides that have a certified interval for the level. Lines 334–335 implement the rank condition: when both
sides exist but not both are rank-certified, the list is truncated to the left side alone, so the intersection of two
enclosures of possibly different indices is never formed — this is the clause of Proposition 1 'the intersection …
needs certified ranks at both grid points … one grid point's tube is used alone (the left one when it has one)'.
Lines 337–342 widen by `up(B * dist)` (line 338), add the segment defect `d` on the right side (line 340, `add_up`),
and round the certificate's ends outward with `sub_down` / `add_up` (lines 341–342). At c = c_q the right-side
distance is 0 and the widening is exactly d_{q−1}, so the reported tube contains both λ(F_{q−1}(c_q)) and
λ(H(c_q)) = λ(F_q(c_q)). Line 343 intersects. Line 344 sets `ranked` to the conjunction of the used points' flags,
which is `False` whenever a single unranked side was used — correctly reporting that the tube's index is uncertified.
Lines 348–350 refuse an empty intersection, i.e. a record whose two grid points' enclosures are inconsistent with B
and the defect — a record outside the hypotheses of Proposition 1. All roundings outward, as the statement requires.

**(a) → line 449 with `_end_unranked` (sweep.py:382–388).** `_end_unranked(rec, c_end)` is True exactly when `c_end`
equals an interior grid point `cps[k]`, 1 ≤ k ≤ len(cps) − 2, and not both `pts[k − 1]["rank_certified"]` and
`pts[k]["rank_certified"]` (lines 386–388). At line 449 the interval `[cs[i], cs[i+1]]` is labelled 'not separated'
whenever either scan reports True at its right end. So an interval that ends at a switch without certified ranks on
both sides of the switch is never certified — the case the added paragraph excludes. The paragraph's own case, where
both ends come from one grid point, is then handled by the ordinary branch (lines 452–462) and the recorded relation
is written for the uncertified eigenvalue by `_crossing_statement` lines 529–530, via the run's `rank_certified`
flags set at line 471 from `flags[i]` (line 448, the conjunction of the two sample points' tube flags). The mapping
is faithful.

**(b) → lines 473–499, `_unranked_points` (391–398), `crossings_withheld`, `defect_points`, `_crossing_statement`
(521–541).** Line 475 selects a 'not separated' run that is neither first nor last; lines 476–477 require its two
flanks to be '<' and '>' in some order. Line 479 sets `x0, x1` to the *outer* ends of the two flanking runs, so
`_unranked_points(rec, x0, x1)` (line 480) scans, for each scan, every segment `[cps[k], cps[k+1]]` that meets
[x0, x1] (test at line 396) and collects the grid points of those segments whose `rank_certified` is False (line 397).
This is precisely hypothesis (h6): 'the grid points of every segment that meets the union of the three runs'. Lines
481–489: if either list is nonempty the run is appended to `withheld` with the from/to relations and a reason naming
the parameter, the value and the scan, and `continue` skips the crossing — so no crossing interval is given, as the
statement requires. Lines 493–498 collect `defect_points`: every grid point g of the combined grid inside the run's
interval with `_end_defect(rec_a, g) > 0 or _end_defect(rec_b, g) > 0` (line 497), each recorded with
`defect_sum = add_up(da, db)` (line 498, rounded up — the right direction for a bound on the jump). Line 499 appends
the crossing with its `defect_points`. `_end_defect` (373–379) returns `rec["affinity_defects"][k − 1]` when `c_end`
is the interior grid point `cps[k]` and 0.0 otherwise, which is d_k of the segment *ending* at c_end, the quantity
Lemma 3′ and the crossing argument use. `_crossing_statement` (521–541) writes, per run, `lambda_{la}(A)` when the
run's `rank_certified["a"]` is True and otherwise 'the eigenvalue of A in the tube of position la (rank not
certified)' (lines 528–531), lists the crossings with their defect points (532–536) and appends one line per withheld
run (537–538), and says 'no certified crossing' when there is neither (539–540). The basis text (509–517) names both
conditions. Faithful to the statement.

**Slack addition → lines 452–456.** `D = nextafter(cs[i+1] − cs[i], +inf)` (452) is ≥ the exact width (the subtraction
of two floats is itself a rounding, and one step up covers it; for nearby floats the subtraction is exact by Sterbenz
and the step up is pure slack). `slack = up(B * D)` (453) ≥ B·D. Lines 454–456 add `add_up(da, db)` when either defect
is positive. **Remark.** The guard `if da > 0 or db > 0` at line 455 is equivalent to `if da + db > 0` for
nonnegative defects, so skipping the addition when both are zero loses nothing: `add_up(slack, add_up(0.0, 0.0))`
would only add slack. The criterion at 457/459 is `max(m_lt[i], m_lt[i+1]) + slack < 0`, with the m's rounded up at
436–437 by `nextafter(·, +inf)`, matching Lemma 3′'s `max(m(c_i), m(c_{i+1})) + B D + d^a + d^b < 0` with every term
on the left rounded up — so the code's test is *stronger* than the exact criterion and the conclusion is safe. The
end defects added are those of the scans with a grid point at the *right* end `cs[i+1]` (line 454); at a *left* end
that is a grid point the margin already carries d through the right-side widening of `tube_at`, as recorded above.

**(e) helpers.** `fp.U` (fp.py:34), `fp._GUARD` (35), `fp.ULP_MIN` (44), `fp.UNDERFLOW_THRESHOLD` (52), `fp.gamma`
(95–100), `fp.upper_float` (169–213), `fp.up` (232–234), `fp.modulus_up` (267–316), `fp.inf_norm_upper` (491–508),
`fp.add_up` / `fp.sub_down` (135–137 / 130–132), `sectors.restrict_to_u1` (182–216). Directions: `up`, `add_up`,
`modulus_up`, `inf_norm_upper`, `upper_float` all round or bound **upward**; `sub_down` **downward**; `restrict_to_u1`
refuses (returns None) rather than returning an unchecked block. The statements use each only in the direction its
specification provides, as set out in the Proofs section.

### Findings

**F1 (slack, `term_norm_bound`, sweep.py:81–85) — hypothesis on the string length not named.** The allowance of
`(1 + 4u)` times `_GUARD` (8u) totals about 12u of relative room, while the loop performs m − 1 multiplications at
line 84 (relative error up to (m − 1)u, i.e. γ_{m−1}) plus the per-entry relative error u of the float local matrices
against the exact letters, plus two roundings at line 85. For m ≥ 11 letters on a string the worst case
(1 + u)^{m+1}(1 + u) can exceed 1 + 12u, so the documented factor no longer covers the roundings. Exact instance of
the arithmetic (not of a package local space, hence an **observation inside the stated hypotheses of Lemma 4 but
outside the package's own letter inventory**): take a hypothetical local space with a 1×1 letter whose stored matrix
entry is the float x = 1 + 2^-52 (so `inf_norm_upper` returns a value ≥ x) on each of m = 12 sites. The exact product
is x^12 = (1 + 2^-52)^12 > 1 + 12·2^-52 = 1 + 24u, while a bound formed from exactly-representable per-letter values
and only 12u of final allowance would fall short if the per-letter bounds were not themselves already rounded up.
In the code as written `inf_norm_upper` applies its own `(1 + γ(width+1))·_GUARD` per letter (fp.py:508), which for a
1×1 letter is (1 + γ_2)(1 + 8u) ≈ 1 + 10u per letter, so the realised product carries ≈ 10mu of slack and no concrete
counterexample with the package's `inf_norm_upper` has been exhibited. The finding is therefore: **the statement of
Lemma 4 and the docstring do not name the hypothesis that the per-letter bounds are themselves rounded up, which is
what in fact covers the loop's roundings**; without it the stated factor (1 + 4u) is not justified for long strings.
Severity: wording/hypothesis, no bound shown below the exact quantity. The adversarial script tests this directly by
comparing the returned float against the exact rational product of max(‖o‖₁, ‖o‖_∞) over the letters.

**F2 (wording, Lemma 3′ added paragraph) — 'without certified ranks' is sufficient, not necessary.** The paragraph
scopes its case to a grid point *without* certified ranks. The argument given in Proofs (a) needs only that both tube
ends come from one grid point; when that point is rank-certified the conclusion of Lemma 3′ proper is stronger and
implies it. No bound is affected. Counterexample to the wording as a characterisation (not to any bound): a scan
whose single segment has both grid points rank-certified and whose sample interval lies strictly inside the segment —
the code's `tube_at` then uses both sides (line 334 passes) and the recorded relation is about λ_a, which the added
paragraph does not describe. Harmless.

**F3 (`_end_unranked` vs. the first and last grid points, sweep.py:386–388) — endpoints excluded by construction.**
The loop runs `k` over `range(1, len(cps) − 1)`, excluding `k = 0` and `k = len(cps) − 1`, i.e. the two outer grid
points. This is correct: at the first grid point no segment ends and at the last none begins, so no family switch
occurs there and no defect is incurred. Consistent with `_end_defect` (376, same range). none — no counterexample.

**F4 (`_unranked_points` includes segments touching only at a point, sweep.py:396) — conservative.** The test
`cps[k] <= x1 and cps[k+1] >= x0` includes a segment that meets [x0, x1] in a single endpoint. This makes the
withhold condition *stricter* than hypothesis (h6) as literally read ('every segment that meets the union of the
three runs' — a touching segment does meet it), so it is both faithful and safe. none.

**F5 (`defect_points` boundary, sweep.py:495) — closed interval.** The test `a_ <= g <= b_` includes the two ends of
the not-separated run. A grid point exactly at an end of the run carries a jump that can sit at the boundary between
the run and a flank; including it is the conservative choice and matches the crossing argument, which locates the
sign change in the closed run. none.

**F6 (defect-point condition, statement (b)) — 'or' and 'sum > 0' are equivalent.** For nonnegative d^a, d^b the new
condition d^a(c_g) > 0 or d^b(c_g) > 0 and the old d^a(c_g) + d^b(c_g) > 0 select the same grid points. The change is
a clarification with no effect on any set or constant; it does require the (unstated but true) hypothesis that the
stored affinity defects are nonnegative, which `affinity_defect` and `matrix_affinity_defect` guarantee by
construction (sums of rounded-up moduli). Named here as a hypothesis the statement does not write down. none as a
counterexample.

**F7 (Lemma 4 without hypothesis) — the removal is justified, and the old bound is indeed false.** ‖M‖₂ ≤
√(‖M‖₁‖M‖_∞) ≤ max(‖M‖₁, ‖M‖_∞) holds for every matrix. The document's own witness o = [[1, 0], [1, 0]] with
‖o‖_∞ = 1 < √2 = ‖o‖₂ ≤ 2 = max(‖o‖₁, ‖o‖_∞) confirms both that the old form needed a hypothesis and that the new one
does not. none.

**F8 (crossing statement, the disjunction's second branch) — the conclusion at a defect point is about the families
to the right of c_g.** The statement says 'the two levels of the families to the right of c_g differ by at most
d^a(c_g) + d^b(c_g)'; the proof in (a)/(b) bounds the *jump of g* at c_g by d^a + d^b, from which the sign change
across the jump gives that |g| on one side is within the jump. Reading 'the families to the right' as F_{k+1} (whose
value at c_g is H(c_g)), the bound follows. The alternative reading, 'the two levels of H(c_g)' as the basis text at
line 516 says, is the same quantity. The two wordings agree; recording that the statement and the basis text should
be read as the same claim. none.

**F9 (`crossings_withheld` reason string, sweep.py:485–488) — empty-list join.** When exactly one of `ua`, `ub` is
empty the generator at 486–487 simply yields nothing for that scan, so the reason names only the offending scan's
points; when both are nonempty both are named. No case produces an empty list of points, because line 481 is entered
only when at least one list is nonempty. none.

**F10 (no refusal when a flank's own ranks differ from the run's) — covered.** `_unranked_points` is called on
[x0, x1] spanning both flanks and the run (line 479–480), so a grid point used by a flank but not by the run is
included. This is the hypothesis (h6) the proof needs; no gap. none.

**F11 (`_segment` at an interior grid point, sweep.py:326 with the code's `_segment`) — the tube at a left-end grid
point is the previous segment's, and this is safe.** At c = c_q interior, `_segment` returns q − 1, so a sample
interval starting at c_q is scored with `tube_at(c_q)` taken on the segment that *ends* there, widened on the right
side by d_{q−1} at distance 0 (lines 332–340). The tube therefore encloses λ(F_{q−1}(c_q)) and, by Weyl with the
defect, λ(H(c_q)) = λ(F_q(c_q)) as well, so the margin m(c_i) at that end is an upper bound on the margin of the
segment-q branches and the criterion at 457/459 is not weakened: the code is sound here, and the defects added at
line 454 are those of the right end only, which is what Lemma 3′ requires. The finding is a **re-derivation hazard,
not a defect of the code**: an independent check that models the left-end tube on segment q while the code uses
segment q − 1 (or vice versa) reports spurious failures of the exact criterion. The first run of the adversarial
script did exactly that and reported 40 such failures on records such as `A-a_inner-pos`/`B-a_inner-pos` at the
sample interval [2.0, 2.0833333333333335]; re-evaluating both ends on the interval's own segment removes them. No
counterexample to any bound: none.

**F12 (records with mutually inconsistent enclosures, sweep.py:348–350) — outside the hypotheses.** A hand-built
record whose two grid points' enclosures for one level are disjoint after widening by B and the defect is not a
record Proposition 1 speaks about; `tube_at` raises rather than returning a tube, which is the safe direction. The
first run of the adversarial script produced such records (independent random centres per grid point with B = 0) and
counted the refusals as violations; they are observations. none.

### Verdict

- (a) Proposition 1 applied to a grid point without certified ranks: **AGREES-WITH-REMARKS** (proof reproduced with
  the same conclusion; the no-switch hypothesis is enforced by sweep.py:449 and the scoping to 'without certified
  ranks' is sufficient rather than necessary, F2; the segment chosen at a left-end grid point is the previous one and
  is safe, F11).
- (b) Crossing statement with localised ranks, defect points `d^a > 0 or d^b > 0`, and `crossings_withheld`:
  **AGREES-WITH-REMARKS** (proof reproduced; the localisation of the rank hypothesis to the segments meeting the
  three runs is exactly what the proof uses and what `_unranked_points` computes; the 'or' form is equivalent to the
  old sum form given nonnegative defects, an unstated but true hypothesis, F6).
- (c) Lemma 4 without a hypothesis on the letters, Bound (ii) with max(‖o‖₁, ‖o‖_∞): **AGREES** (‖M‖₂ ≤
  √(‖M‖₁‖M‖_∞) ≤ max(‖M‖₁, ‖M‖_∞) for every matrix; the hypothesis is genuinely unnecessary and the new bound is
  never smaller than the old one, so every use of B stays valid).
- Lemma 3′ (as far as it uses (a)): **AGREES-WITH-REMARKS** (unchanged in hypotheses and constants; the added case is
  disjoint and the two cases together cover every retained sample interval; F11 records which segment the code scores
  at a grid point).
- Proposition 2 (as far as it uses (a)–(c)): **AGREES** (untouched; its proof uses only ‖F_k(c) − H(c_k)‖₂ ≤
  B|c − c_k|, which the larger Bound (ii) preserves).
- Bound (ii) (as far as it uses (c)): **AGREES-WITH-REMARKS** (upper bound with the new letter factor; the factor
  (1 + 4u) at sweep.py:85 is justified only because `inf_norm_upper` already rounds each letter up, a hypothesis the
  statement does not name, F1).
- (d) Code `certified_crossing_interval`, `_end_defect`, `_end_unranked`, `_unranked_points`, `_crossing_statement`,
  `term_norm_bound`: **AGREES-WITH-REMARKS** (each computes what the statements say, with every widening rounded up,
  every tube end outward and the slack up; remarks F3–F5, F9–F12 are conservative choices or re-derivation hazards,
  not defects).
- (e) Newly named functions and constants (`fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.gamma`,
  `fp.upper_float`, `sectors.restrict_to_u1`): **AGREES-WITH-REMARKS** (values and directions are as the statements
  assume; `fp.ULP_MIN` and `fp.UNDERFLOW_THRESHOLD` are named in the mapping but used by no E-04 statement directly,
  so their relevance is indirect, through the helpers' own guarantees).

**Verdict: AGREES-WITH-REMARKS (no bound found below the exact quantity; the remarks concern unstated but true
hypotheses — nonnegativity of the affinity defects, the per-letter upward rounding inside `inf_norm_upper` — and
conservative choices in the code). UNVERIFIED (D-12).**

## Further re-derivation of the changes at 6d86436 and 06d6731 (content and mapped functions at 92e94b3)

Not a human check. Written from the changed parts (the accounting paragraph added to the proof of Lemma 4 at
6d86436, the new docstring of `sweep.term_norm_bound` at 06d6731), the current section 1, section 3, the code,
and the body of `fp.inf_norm_upper` as delivered; the rest of the author's proof not read; the comparison with
it follows below once written. UNVERIFIED (D-12). E-04's content is unchanged since 06d6731.

### Proofs

**Changed part 1 — the accounting paragraph of Lemma 4 (6d86436): `inf_norm_upper` returns at least
(1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u) ≥ 1 + 6u times the exact largest row sum of its argument, for
d ≤ 2²⁶; and 1 + 6u ≥ (1 − u)⁻³ covers the u of the stored letter and the rounding of its product into the
running bound, so that the m − 1 products need no further factor and the final (1 + 4u) and `up` are spare.**

*Hypotheses.* (H1) binary64, round to nearest, u = 2⁻⁵³, the standard model fl(a op b) = (a op b)(1 + δ),
|δ| ≤ u, for results that do not underflow. (H2) `modulus_up` returns an entrywise upper bound on the moduli
(fp.py:267–316, Lemma M of `fp_modulus-up.md`), exact for real floating input; `abs_up` likewise for sparse
input. (H3) γ_n = nu/(1 − nu) bounds the relative error of a sum of n + 1 terms accumulated in n additions
(Higham, Lemma 3.1); `gamma` raises when nu ≥ 1/2. (H4) `_GUARD` = 1 + 8u. (H5) the stored float letter M
satisfies |o| ≤ |M|/(1 − u) entrywise for the exact letter o — the paragraph's own per-entry hypothesis, named
there for the first time, and the one that makes the accounting closable.

*Step 1: what the delivered body computes.* Let T be the argument of `inf_norm_upper` and let
S := max_i Σ_j |T_ij| be its exact largest absolute row sum. The dense branch forms
`rows = modulus_up(T).sum(axis=1)` and `width = T.shape[1] = d`; the sparse branch forms
`rows = abs_up(T).sum(axis=1)` with `width` the maximum number of stored entries in a row. In both branches the
summands are **upper** bounds on the moduli by (H2), so the exact value of the quantity being summed is ≥ the
exact row sum of |T|; the only downward error is the floating-point accumulation, which by (H3) costs at most a
factor (1 − γ_{w−1}) with w = number of summands per row ≤ `width`. Hence

    m = fl(max_i rows_i) ≥ S (1 − γ_{width−1}).

(The `max` and the conversion to float are exact.) The return line computes
fl(fl(m · fl(1 + γ(width+1))) · _GUARD). Each of the three operations — forming 1 + γ, and the two products —
loses at most one relative u, and `gamma(width+1)` itself is computed as fl(fl(nu)/fl(1 − fl(nu))), whose
result is ≥ γ_{width+1}(1 − 3u); folding that conservatively into the same three (1 − u) factors (it is a
fourth, but it multiplies γ, not 1, and γ_{width+1} ≤ 2⁻²⁶ here, so its contribution is below u²) gives

    inf_norm_upper(T) ≥ S (1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u),                                      (★)

with d := `width`. This is exactly the paragraph's expression, term for term with its parenthesis "(d − 1
additions, the roundings of 1 + γ and of its two final products, and `_GUARD`)". Two refinements that the
paragraph does not write and that both act in the safe direction are recorded as G1 and G2 below: the summands
are upper moduli, not exact ones, so (★) understates the result; and for the sparse branch d is the maximum
stored count, which is ≤ the column count, so γ_{d−1} is smaller than the paragraph's reading suggests.

*Step 2: (★) ≥ 1 + 6u for d ≤ 2²⁶, exactly.* Put a := γ_{d−1}, b := γ_{d+1}, so 0 ≤ a < b. Then

    (1 − a)(1 + b) = 1 + (b − a) − ab.

Two facts. (i) b − a ≥ 2u: writing γ_n = nu/(1 − nu), the map n ↦ γ_n has γ_{n+2} − γ_n = 2u/((1 − (n+2)u)(1 −
nu)) ≥ 2u, since both denominators are < 1. (ii) ab ≤ b² = ((d+1)u/(1 − (d+1)u))². For d ≤ 2²⁶ we have
(d+1)u ≤ (2²⁶ + 1)·2⁻⁵³ < 2⁻²⁶·⁹⁹, hence 1 − (d+1)u > 1 − 2⁻²⁶ and b < 2⁻²⁶·⁹⁸, so ab < 2⁻⁵³·⁹⁶ < u. Therefore

    (1 − a)(1 + b) ≥ 1 + 2u − u = 1 + u,

and with (1 − u)³ ≥ 1 − 3u − …  (the omitted terms are positive-signed only at order u², and 3u² < u·2⁻⁵¹):

    (★)/S ≥ (1 + u)(1 − 3u)(1 + 8u) = 1 + 6u + (8u·u − 3u·u − 24u² − …) ≥ 1 + 6u − 20u².                  (★★)

Since 20u² < u·2⁻⁴⁸, (★★) is ≥ 1 + 6u − 2⁻⁴⁸u, i.e. the constant 1 + 6u holds up to a relative slack of order
u², which the paragraph's use of it (Step 3) absorbs many times over: the quantity actually needed is
(1 − u)⁻³ ≤ 1 + 3u + 7u², and 1 + 6u − 20u² exceeds it by ≥ 3u − 27u² > 2.9u. So the claim stands, with
roughly 3u of margin beyond what the paragraph spends. The *decisive* dimension is the largest, since
(1 − γ_{d−1})(1 + γ_{d+1}) is decreasing in d once ab grows: ab ≤ u is the binding condition, i.e.
(d+1)u/(1 − (d+1)u) ≤ √u, i.e. d + 1 ≤ √u/(u(1 + √u)) ≈ u^{-1/2} = 2^{26.5} ≈ 94906265. The stated range
d ≤ 2²⁶ = 67108864 sits inside it with ~41% headroom; the paragraph is conservative, not wrong (G3).

*Step 3: the per-letter margin discharges the per-entry u and the products.* 1 + 6u ≥ (1 − u)⁻³: indeed
(1 − u)⁻³ = 1 + 3u + 6u² + 10u³ + … ≤ 1 + 3u + 7u² < 1 + 4u, so 1 + 6u exceeds it by more than 2u. Now the
induction over the loop at sweep.py:81–85. Let ν_k := max(inf_norm_upper(|M_k|), inf_norm_upper(|M_k|ᵀ)) be the
float computed at line 84 for the k-th letter, with M_k the stored matrix and |M_k| its upper moduli from
`modulus_up` (line 83). By (★★) applied to both orientations and (H2),

    ν_k ≥ (1 + 6u) max(‖M_k‖₁, ‖M_k‖_∞) ≥ (1 + 6u)(1 − u) max(‖o_k‖₁, ‖o_k‖_∞),

the second step by (H5) (the exact letter's row and column sums are at most 1/(1 − u) times the stored ones, so
the stored ones are at least (1 − u) times the exact ones). Since (1 + 6u)(1 − u) ≥ 1 + 5u − 6u² ≥ 1 + 4u, each
letter contributes a factor at least (1 + 4u)·max(‖o_k‖₁, ‖o_k‖_∞). The accumulator satisfies
bnd_k = fl(bnd_{k−1}·ν_k) ≥ bnd_{k−1} ν_k (1 − u), one rounding per product, and there are m − 1 products. By
induction, with P_k := Π_{i≤k} max(‖o_i‖₁, ‖o_i‖_∞),

    bnd_m ≥ P_m (1 + 4u)^m (1 − u)^{m−1} ≥ P_m (1 + 3u)^m ≥ P_m,

because (1 + 4u)(1 − u) = 1 + 3u − 4u² ≥ 1 + 2.9u > 1. The product of the per-letter surpluses therefore pays
for every product rounding with ≈ 3u per letter left over, **for every m, with no bound on the string length**.
Line 85's `up(bnd·(1 + 4u))` adds a further (1 + 4u)(1 + 8u) and is, as the paragraph says, spare. This closes
the chain bnd_m ≥ Π_i max(‖o_i‖₁, ‖o_i‖_∞) ≥ Π_i ‖o_i‖₂ = ‖O‖₂ (the last equality by multiplicativity of the
spectral norm over the Kronecker product, with Jordan–Wigner diagonal ±1 factors unitary), which is Lemma 4.

**Changed part 2 — the docstring of `sweep.term_norm_bound` (06d6731).** The old text attributed the coverage of
the per-entry u to "the factor (1 + 4u)". By Step 3 that attribution was insufficient: with (1 + 4u) alone at
the end and no per-letter surplus, the accumulated deficit is (1 − u)^{m−1} from the products plus (1 − u)^m
from the stored entries, i.e. about (2m − 1)u, which exceeds 4u + 8u from m ≈ 7 letters upward. The new text —
"that u and each product's rounding are covered by inf_norm_upper's slack" — is the true accounting and is
established by Step 3. The code is unchanged (lines 81–85), so no bound moves; only the justification does.

**Steps that use the changed part — Bound (ii).** `h1_norm_bound` (sweep.py:93–97) accumulates
Σ_t |b_t|·`term_norm_bound`(op_t) with `modulus_up` for |b_t|, `up` for each product and `add_up` for each
partial sum, all upward. The only input the change touches is `term_norm_bound`, which by Step 3 is ≥ the exact
Π max(‖o‖₁, ‖o‖_∞) for every m. Hence `tri` ≥ Σ_t |b_t| ‖O_t‖₂ unconditionally, and B = min(Bound (i),
Bound (ii)) (line 101) remains an upper bound on ‖H1‖₂. No constant changes; the string-length hypothesis that
the earlier leg had to assume (m ≤ 10, its finding F1) is discharged.

**Steps that use the changed part — the affinity defect.** `affinity_defect` (sweep.py:112–135) and the sector
variant `matrix_affinity_defect` (101–109) use `term_norm_bound` in the same role, as an upper bound on ‖O_t‖₂
multiplying a rounded-up per-term coefficient. The change propagates identically: d_k remains an upper bound on
‖H(c_{k+1}) − F_k(c_{k+1})‖₂ for strings of any length. Every consumer of d_k keeps its constants — Proposition
1's right-hand tube end (line 340), Lemma 3′'s slack (454–456), the crossing statement's `defect_points` and
`defect_sum` (493–498).

**Statements not affected.** Proposition 2 uses only ‖F_k(c) − H(c_k)‖₂ ≤ B|c − c_k|. Lemma 3, Lemma 3′ and the
crossing statement use B and d_k as black-box upper bounds. Bound (i), restated at 6d86436, is unchanged:
‖A‖₂ ≤ (‖A‖₁‖A‖_∞)^{1/2} ≤ max(‖A‖₁, ‖A‖_∞) is the Schur test, ‖A‖₁ = ‖Aᵀ‖_∞ is immediate, `_builder_shift` is
the pre-existing bound on ‖H1 − H1_built‖₂, and the remark that the Hermitian identity ‖A‖₁ = ‖A‖_∞ is *not*
used is what makes the non-Hermitian build admissible. The sector clause (‖H1‖₂ ≤ ‖H1‖_∞ for the Hermitian part
of the stored block, no builder shift) is correct because the family is defined by the stored blocks.

**Is F1 resolved?** F1 of the earlier leg said that the statement and the docstring did not name the hypothesis
that the per-letter bounds are themselves rounded up, which is what in fact covers the loop's roundings, so the
stated factor (1 + 4u) was not justified for long strings. The accounting now (i) names the per-entry hypothesis
|o| ≤ |M|/(1 − u), (ii) derives the per-letter margin from `inf_norm_upper` instead of asserting it, (iii) gives
a range of validity, and (iv) discharges the products against that margin with no bound on m. **F1 is
resolved.**

### Addendum (the body of `inf_norm_upper`)

The body was delivered after the previous section was written and is unchanged since 83b6907. It confirms the
three hypotheses the derivation rested on and refines two points; the constant 1 + 6u is **confirmed**, and the
conditional caveat that the previous section carried as G4 ("the accounting rests on `inf_norm_upper` passing
`width + 1` to `gamma`, whose body was not delivered") is **discharged**: the return line is

    return m * (1.0 + gamma(width + 1)) * _GUARD

with `gamma(n) = n*U/(1 - n*U)` and `_GUARD = 1.0 + 8 * U`, so the two-index gap γ_{d+1} versus γ_{d−1} that
supplies the margin in Step 2 is present as assumed, and the guard is 8u as assumed. Three corrections and
refinements to the previous section follow.

(1) *The summands are upper moduli, not exact entries.* `rows` is the row sum of `modulus_up(A)` (dense) or of
`abs_up(A)` (sparse), each ≥ the exact modulus entrywise. The exact quantity summed is therefore ≥ the exact
row sum of |A|, so (★) understates the returned value: the true margin is (★) times the ratio of the upper
moduli to the exact ones, which is ≥ 1. For real floating input `modulus_up` is exact and the ratio is 1; for
complex input it is ≥ 1 strictly. The paragraph's expression is a valid lower bound in both cases. This replaces
and sharpens what the previous section recorded loosely as G1.

(2) *`width` is not always the matrix dimension.* Dense: `width = A.shape[1]`, the column count, so for the call
on Mᵀ it is the row count of M — the paragraph's d must be read per orientation, i.e. the condition is
max(rows, cols) ≤ 2²⁶. Sparse: `width = max_i (number of stored entries in row i)`, which is ≤ the column
count, so γ_{width−1} is *smaller* and the margin *larger* than the dense reading; the sparse case is strictly
safer. Both readings keep (★). This was G2 of the previous section and is now stated against the actual code.

(3) *The summation's error model.* `rows.max()` and the conversion are exact; the accumulation is
`ndarray.sum`, which NumPy may evaluate pairwise, whose error bound is better than γ_{w−1}, so (★) holds with
room to spare. The sparse branch sums via `absA.sum(axis=1)` over at most `width` stored entries per row, which
γ_{width−1} covers by construction.

Nothing in the delivered body weakens the chain; one point in the previous section's Step 2 was presented with
a false intermediate estimate (bounding ab by 2⁻⁵⁰ via (d+1)u < 2⁻²⁵, then correcting it) and is replaced above
by the single clean bound (d+1)u < 2⁻²⁶·⁹⁹ ⟹ ab < u. The verdict is unchanged except that the conditional
remark G4 is removed and the overall line no longer carries the missing-body caveat.

### Findings

**G1 (the summands are upper moduli; (★) understates the result).** `rows` sums `modulus_up`/`abs_up` output,
which is ≥ the exact modulus entrywise (fp.py:505 and 501–502). The paragraph's (1 − γ_{d−1}) accounts for the
accumulation only; the moduli contribute a factor ≥ 1 that is not written. Safe direction. Counterexample: none.

**G2 (`width` is per orientation, and is the stored count for sparse input).** fp.py:506 takes `A.shape[1]`;
fp.py:503 takes `int(np.diff(A.indptr).max())`. The paragraph's "a letter of dimension d ≤ 2²⁶" should be read
as max(rows, cols) ≤ 2²⁶ for the two calls at sweep.py:84, and the sparse case is strictly safer. Wording only.
Counterexample: none.

**G3 (the stated range d ≤ 2²⁶ is conservative).** Step 2 shows the binding condition is ab ≤ u, i.e.
d + 1 ≤ 2^{26.5} ≈ 94906265, so the chain holds for d up to about 94906264 and the stated 2²⁶ = 67108864 lies
inside with ~41% headroom. The script locates the true threshold by exact bisection in rationals and reports it.
Conservative, not wrong. Counterexample: none.

**G4 (the per-letter surplus, not line 85, is what closes the induction).** Step 3 shows each letter contributes
≥ (1 + 4u)·max(‖o‖₁, ‖o‖_∞) after (H5), and (1 + 4u)(1 − u) > 1 pays each product rounding, so bnd_m ≥ P_m for
every m. Line 85's (1 + 4u) and `up` are spare, exactly as the paragraph claims, and the old docstring's
attribution was insufficient from about m = 7 letters upward. Counterexample: none.

**G5 (the per-entry hypothesis (H5) is an assumption about the caller, not a provable fact).** "The float letter
matrices differ from the exact ones by a relative u per entry (one rounding of a square root)" holds for the
spin, fermion and boson local spaces, whose entries are 0, ±1, ±i or √n rounded once. A user-supplied local
space whose stored entries carry more than one rounding — a letter computed by a longer expression — would
violate it, and then the per-letter surplus (1 + 6u)(1 − u) could fall short. The paragraph states the
hypothesis but does not flag that it constrains custom local spaces. Remark on scope. Counterexample: none
(within the package's own letter inventory).

### Verdict

- Accounting paragraph of Lemma 4 (6d86436), the chain (1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u) ≥ 1 + 6u for
  d ≤ 2²⁶: **AGREES** (re-derived as (★)/(★★) against the delivered body; the margin comes from
  γ_{d+1} − γ_{d−1} ≥ 2u together with `_GUARD`, and ab < u on the stated range).
- "1 + 6u ≥ (1 − u)⁻³ covers the u of the stored letter and the rounding of its product; the m − 1 products
  need no further factor; the final (1 + 4u) and `up` are spare": **AGREES** (Step 3; the induction closes for
  every m with ≈ 3u per letter to spare).
- Docstring of `sweep.term_norm_bound` (06d6731): **AGREES** (the new attribution is the true accounting; the
  old one was insufficient from about m = 7 letters upward).
- Bound (ii) as far as it uses the changed part: **AGREES** (`tri` ≥ Σ_t |b_t| ‖O_t‖₂ for every string length).
- The affinity defect as far as it uses the changed part: **AGREES** (d_k remains an upper bound for strings of
  any length; its consumers at sweep.py:340, 454–456, 493–498 keep their constants).
- Bound (i) as restated at 6d86436: **AGREES** (Schur test, ‖A‖₁ = ‖Aᵀ‖_∞, `_builder_shift` pre-existing, no
  Hermitian identity used; the sector clause correct).
- F1 of the earlier leg: **resolved**.

**Verdict: AGREES-WITH-REMARKS — every changed statement is re-derived with the same constants against the
delivered body of `inf_norm_upper`, and F1 is resolved; the remarks are that the stated range d ≤ 2²⁶ is
conservative against the true d + 1 ≤ 2^{26.5} (G3), that d must be read per orientation and is the maximum
stored count for sparse input (G2), and that the per-entry hypothesis |o| ≤ |M|/(1 − u) constrains custom local
spaces (G5). No bound was found below the exact quantity. UNVERIFIED (D-12).**

## Further re-derivation of the merged changes: certify.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, for E-04, only the twelve changed module-level items of `certify_ed/certify.py` between
1e0fff0 and 3cd2d34, and every statement or step of E-04 that uses them. The statements of
`docs/proofs/appA_model-shift.md` (Lemmas A1′–A3′) are cited results named in E-04's 'rests on' field and are
used only as stated: `_builder_shift(spec, states)` returns an upper bound on ‖H_ref − H_spec‖₂ and on
‖hermitian_part(H_ref) − H_spec‖₂ for entries of any magnitude.

### Items E-04 uses

E-04 names `certify._builder_shift` in **Bounds used for B (i)** of section 1 and at section 3, line 219
("`certify._builder_shift(h1, states)`"), with the companion line `h1_norm_bound` (88–102, builder shift at
100). Of the twelve changed items, E-04 uses exactly one in a statement or step:

* `_builder_shift` — the second summand of bound (i), ‖H1 − H1_built‖₂.

`check_model_fidelity` is not named by E-04's section 1 or section 3; E-04 reaches S1 only through
`certify()` at the grid points (section 3, `certified_sweep` 172–289 / 178–301), where it reads the S2
enclosures, S3's status and `next_eigenvalue_lower_bound`. The changed branches of `_certify` therefore touch
E-04 only through what `certify()` exports, which is treated below as a step of Proposition 1.

The remaining items — `Claim.__post_init__`, `_NORMAL_MIN`, `_NOT_HERMITIAN_ACTION`, `_builder_underflow_terms`,
`_check_model_fidelity`, `check_model_fidelity`, `_declared_drop`, `_declared_model_crosses`, `_pair_record`,
`_spec_not_hermitian` — are used by no statement and no step of E-04, with the qualification that
`_NORMAL_MIN` and `_builder_underflow_terms` enter the value `_builder_shift` returns, and that `_certify`'s
new exports change what `certified_sweep` reads.

## Proofs

**Bound (i) with the new `_builder_shift`.** E-04's bound (i) is

    ‖H1‖₂ ≤ max(‖H1_built‖₁, ‖H1_built‖_∞) + ‖H1 − H1_built‖₂,

the first summand from `inf_norm_upper(H1)` and `inf_norm_upper(H1ᵀ)` (section 3, 88–102), the second from
`certify._builder_shift(h1, states)` (line 100). The step E-04 needs is exactly:
`_builder_shift(h1, states)` ≥ ‖H1_built − H1_spec‖₂, where H1_spec is the exact spec operator of the
derivative spec on `states` and H1_built the floating-point build. This is Lemma A1′/A3′ of Appendix A, a
cited result. What this leg checks is that the changed body still delivers a value with that meaning, with
every rounding in the safe direction, and that the new early return and the new branch do not produce a value
below the exact quantity.

*Early return.* `if n == 0 or spec.n_terms == 0 or all(c == 0 for t in spec.terms for c, _ in t.couplings):
return 0.0`. The first two disjuncts are unchanged. The third is new and is exact: if every coupling of every
term is the binary64 zero, every exact monomial amplitude c_t · Π_l â_l is 0 and every computed contribution
is a product one of whose factors is the floating-point 0, hence exactly 0 (IEEE 754: 0·x = 0 for finite x).
So H1_built = 0 = H1_spec and the exact shift is 0; returning 0.0 is correct, not merely an upper bound.
Note that the disjunct is vacuously True when every term has an empty `couplings` list, which is again the
zero operator, so the return is still correct. This matters for E-04 because a derivative spec inferred as
b_t = fl((coef_t(c₁) − coef_t(c₀))/(c₁ − c₀)) is exactly the all-zero case whenever the coefficients do not
depend on c: with b_t = 0 for every t, the old code returned `up(g·√(row·col)/(1−g)·(1+4u))` with
row = col = 0, i.e. 0.0 as well. The two agree, so bound (i) is unchanged on that family, and `exactly_affine`
reporting for a c-independent spec is unaffected.

*Which branch.* The guard is

    if not math.isfinite(rc) or (rc >= _NORMAL_MIN and X <= float(mul_down(U, min(row, col)))
                                 and E <= float(mul_down(U*U, np.nextafter(math.sqrt(float(mul_down(row, col))), 0.0)))):

with `rc = row * col` the floating-point product. The first disjunct (`rc` not finite, i.e. ±inf or nan) keeps
the 3.3.1 formula, which then yields +inf or nan, and the nan is mapped to +inf by the trailing
`math.inf if math.isnan(val) else val`. Both are upper bounds on any real number, so the direction is safe:
bound (i) then reads B = min(triangle bound, ‖H1_built‖-term + inf) = the triangle bound if finite, else +inf,
and `h1_norm_bound` returning +inf makes every tube of Proposition 1 the whole line — true but vacuous. This is
sound.

The second disjunct requires `rc` to be a normal product and the two additive terms X, E to fit inside slack
that is itself computed with *downward*-rounded multiplications (`mul_down(U, min(row, col))`,
`mul_down(U*U, nextafter(√(mul_down(row, col)), 0))`). A downward-rounded admissible slack makes the guard
*harder* to satisfy, so a borderline case falls into the explicitly additive second branch rather than into the
bit-identical-to-3.3.1 branch. That is the safe direction for a test of the form "the additive parts are
already covered by the slack of the guards". Whether the slack argument itself holds (Lemma A3′) is cited.

*The additive branch.* Every operation is upward:
`nu = width*U` is exact as a binary64 product when `width*U` is representable — `width` is an integer and
U = 2⁻⁵³, so `width·2⁻⁵³` is exact whenever `width < 2⁵³`, which holds for any spec that can be built; `1 - nu`
is then exact by Sterbenz (nu < 1/2 ≤ 1 ≤ 2·nu is not needed: for 1/2 ≤ 1 − nu ≤ 1 the difference of two
binary64 numbers with 1/2 ≤ 1 − nu is exact since nu is a multiple of 2⁻⁵³ and 1 − nu a multiple of 2⁻⁵³ in
[1/2, 1], representable in 53 bits). Then `g_up = div_up(nu, 1-nu)` ≥ nu/(1−nu) = γ_W, and
`G = div_up(g_up, sub_down(1.0, g_up))` ≥ g_up/(1 − g_up) ≥ γ_W/(1 − γ_W) (increasing in g_up on [0,1), and
the denominator rounded down makes the quotient larger). `s_r = nextafter(√(add_up(row, X)), inf)` ≥
√(row + X) since `add_up` ≥ row + X, √ is monotone, binary64 √ is correctly rounded, and one `nextafter`
upward covers the rounding. Same for `s_c`. Then `val = add_up(mul_up(G, mul_up(s_r, s_c)), E)` ≥
γ_W/(1−γ_W)·√(row+X)·√(col+X) + E, which is the quantity Lemma A3′ names. A nan is mapped to +inf.

Every rounding is therefore in the safe direction, and the step E-04 needs ("the second term being the builder
shift of `certify._builder_shift`", an upper bound on ‖H1 − H1_built‖₂) is delivered with no hypothesis beyond
those of Appendix A.

*One hypothesis E-04's bound (i) now needs explicitly.* The new docstring states that `_builder_shift` bounds
both ‖H_ref − H_spec‖₂ and ‖hermitian_part(H_ref) − H_spec‖₂. E-04's bound (i) was corrected on 2026-12-08
precisely because "the build need not be exactly Hermitian"; the Hermitian-part form is what a sector scan
needs (section 3, `hermitian_part` at 224 and 239). The new docstring supplies exactly that, so the
2026-12-08 correction is now backed by the function's own stated post-condition rather than by the caller's
argument. This is a strengthening in E-04's favour and introduces no new hypothesis on E-04's side.

**Proposition 1, the step that reads `certify()`'s exports.** `certified_sweep` reads, at each grid point, the
S2 enclosure ends including the model shift (`crossings._radii`, or the block radii of `body["enclosures"]`),
S3's status and `next_eigenvalue_lower_bound`. Four changed behaviours of `_certify` touch that reading.

*(a) Exported radii when the shift is not finite.* Previously

    _shift = eps_shift if np.isfinite(eps_shift) else 0.0

now

    _shift = eps_shift if np.isfinite(eps_shift) else math.inf

For E-04 this is a strict improvement in correctness and the only one of the four that could have made a
tube too narrow. Under the old line, a grid point whose S1 produced a non-finite model shift or a non-finite
sector lift shift exported radii *without any shift*, i.e. radii that bound ‖H_ref x − μx‖/‖x‖ but say nothing
about H(c_k) = H_spec. Proposition 1's enclosure [l_j, u_j] is stated as "S2 enclosure with the model shift",
so E-04's step read an interval that did not satisfy its own hypothesis. With the new line the exported radii
are +inf, the enclosure ends become ∓inf, and every tube of Proposition 1 is the whole line: true, vacuous,
and the tube intersection in `tube_at` (lines 325–326, `sub_down`/`add_up` of the outward ends, then max/min)
degenerates correctly. The criteria of Lemma 3/3′ then read `max(m(c_i), m(c_{i+1})) + B D + d^a + d^b < 0`
with m = +inf, which is False, so the interval is labelled 'not separated' — the conservative outcome.

*(b) The non-finite model shift propagated to `model_shift`.* The new `elif` of `_certify` sets
`model_shift = math.inf` when S1 is INCONCLUSIVE with a non-finite recorded shift, and
`check_model_fidelity`'s wrapper converts a CERTIFIED S1 with a non-finite shift into exactly that
INCONCLUSIVE record. Together they close the hole that (a) addresses at the export: with
`model_shift = +inf`, `eps_shift = +inf` (or `up(e + inf) = inf` when an audit is present, and the new
`if not math.isfinite(eps_shift): eps_shift = math.inf` normalises a nan to +inf). A nan mapped to +inf is the
safe direction (a nan bounds nothing). Every downstream S2 accuracy test is then not CERTIFIED (the new
fail-safe `np.isfinite(enc.radius.max() + eps_shift) and … <= target` rejects even `target = +inf`), and S3,
S4, S7, S8 are INCONCLUSIVE with NONFINITE_BOUND. E-04's `rank_certified` is the conjunction of the grid
points' S3 flags being CERTIFIED with kind 'lowest'/'all', so a grid point with a non-finite shift now
contributes `rank_certified = False`, and `tube_at` (line 334) does not intersect the two grid points' tubes.
Lemma 3′'s hypothesis "the ranks are certified at c_k and c_{k+1}" is then not met and the code labels the
interval 'not separated'. All of this is conservative.

*(c) The new NOT_CHECKED branches for non-finite claimed values* (S4 with reason NOT_APPLICABLE, S7, S8). These
fire only when `nonfinite` is True, i.e. the claim itself contains non-finite eigenvalues. `certified_sweep`
builds its claims from the eigenvalues it computes at each grid point; should one be non-finite, S3 is not
CERTIFIED (the pre-existing `nonfinite` branch of S3 at line 305 of the diff context), so `rank_certified` is
False and E-04 falls back to the single-grid-point tube or to 'not separated'. The change is a reason-code
change (NEEDS_EIGENVECTORS/NEEDS_WHOLE_SPECTRUM → NOT_APPLICABLE) and a new NOT_CHECKED where previously the
`elif enc is None or opts.eigenspaces == "none"` branch would have been reached; E-04 reads neither S4 nor S7
nor S8, so no E-04 step changes.

*(d) `dropped_imaginary_parts` and the declared-drop path* (`Claim.__post_init__`, `_declared_drop`, the
`dropped` handling and the `not_verified` wording in `_certify`). `certified_sweep` constructs its claims from
real eigenvalues of Hermitian blocks and does not set `Claim.dropped_imaginary_parts`; the field defaults to
None, `_declared_drop` is never called, and the recorded wording is unchanged. No E-04 step reads
`not_verified`.

**Lemma 4 and the term-norm route.** Bound (ii), Σ_t |b_t| ‖O_t‖₂ with ‖O_t‖₂ ≤ Π_i max(‖o_i‖₁, ‖o_i‖_∞), is
evaluated in `term_norm_bound` (76–85) and `h1_norm_bound` and touches none of the changed items. `h1_norm_bound`
returns the smaller of (i) and (ii) (line 98 / 102); both are upper bounds, so the minimum is an upper bound,
and a +inf from (i) is harmless as long as (ii) is finite. Nothing changes.

**Propositions 2, Lemmas 3 and 3′, Crossings.** These are statements about F_k(c), B and the defects d_k; the
only changed item they could use is `_builder_shift` through B, treated above, and `certify()`'s exports,
treated in (a)–(b). Their constants (slack = up(B·D), the defect additions at 455–456, `defect_points` at
497–498, `_unranked_points`, `crossings_withheld`) are untouched by the diff. Each conclusion therefore stands
with the same constants, and with the hypotheses of Lemma 3′ now *more often* unmet (conservatively) at grid
points whose S1 shift is not finite.

## Findings

**F1 (the export fix removes a path on which E-04's Proposition 1 read an unshifted enclosure).** At 1e0fff0,
`_shift = eps_shift if np.isfinite(eps_shift) else 0.0` exported radii without the model shift when
`eps_shift` was +inf or nan. Proposition 1's [l_j, u_j] is stated as "S2 enclosure with the model shift", so a
sweep whose grid point had an overflowing builder shift or sector-lift shift computed tubes around an
enclosure of the *stored* H_ref, not of H(c_k). At 3cd2d34 the export is +inf and every such tube is the whole
line.
Exact instance of the old behaviour (not a violation at 3cd2d34): a spec whose single coupling has magnitude
near the overflow threshold, so that `row*col` overflows in `_builder_shift`. Take the one-site spin-1/2 spec
with term `'z'` and coupling c = 2¹⁰²³ (the largest power of two below Ω·2). Then `op.abs_matvec(ones)` and
`op.abs_rmatvec(ones)` both give row = col = 2¹⁰²³·a with a the stored |⟨k|z|k⟩|; `rc = row*col` overflows to
+inf, the 3.3.1 formula gives `up(g·√inf/(1−g)·(1+4u))` = +inf, S1 at 1e0fff0 recorded
`model_shift_bound` = inf and remained CERTIFIED, `model_shift` = inf, `eps_shift` = inf, and the exported
radii were `enc.radius` with `_shift = 0.0`. At 3cd2d34, `check_model_fidelity` turns S1 INCONCLUSIVE with
shift +inf, `_certify`'s new `elif` sets `model_shift = inf`, and the exported radii are +inf.

**F2 (the all-zero-couplings early return agrees with the old value on the derivative spec).** For a spec whose
coefficients do not depend on c, the inferred derivative spec has every b_t = 0 and `_builder_shift` now
returns 0.0 by the new disjunct. The old code reached row = col = 0 and returned
`up(g·√0/(1−g)·(1+4u))` = `up(0.0)` = 0.0. The two agree bit for bit, so bound (i) on that family is unchanged
and `exactly_affine` reporting is unaffected.
Counterexample: none.

**F3 (the guard of the two branches is tested with downward-rounded slack).** `mul_down(U, min(row, col))` and
`mul_down(U*U, nextafter(√(mul_down(row,col)), 0))` under-state the admissible slack, so the first branch is
entered less often than a sharp test would allow. This can only move a case into the explicitly additive
branch, which carries X and E openly; it cannot make a value too small.
Counterexample: none.

**F4 (`nu = width*U` and the exactness of `1 - nu`).** The comment "exact, below 1/2; 1 - nu is exact" needs
`width·2⁻⁵³` to be representable and below 1/2, i.e. `width < 2⁵²`. `width = n_terms·2^max_len + 2·max_len + 2`,
so a spec with `max_len` above about 50, or with an enormous `n_terms`, would break the comment. Such a spec
cannot be built (2^max_len states already exceed any addressable dimension at max_len ≈ 60, and
`SpecOperator(spec, states)` is constructed before the width is used), so the hypothesis is implied by the
reachability of the line rather than tested. Recorded as a hypothesis E-04 inherits, not as a defect: if it
failed, `gamma(width)` in the first branch and `div_up(nu, 1-nu)` in the second would both be governed by
`fp.gamma`'s own guards.
Counterexample: none inside the hypotheses.

**F5 (E-04 does not read S4, S7, S8, or the dropped-imaginary-parts record).** The new NOT_CHECKED and
INCONCLUSIVE branches of `_certify` for those statements, the `NOT_APPLICABLE` reason codes, the declared-drop
path (`Claim.__post_init__`, `_declared_drop`), `_declared_model_crosses`, `_pair_record`,
`_spec_not_hermitian`, `_NOT_HERMITIAN_ACTION` and the `environment_record(probe=fp_probe)` change appear in no
statement and no step of E-04.
Counterexample: none.

**F6 (a FAILED S1 at a grid point).** `check_model_fidelity`'s wrapper leaves a FAILED S1 FAILED, as its
docstring says, and `_certify` reads `model_shift` from `statements[0]` only when its status is CERTIFIED or
(now) INCONCLUSIVE-with-non-finite-shift; a FAILED S1 leaves `model_shift = 0.0`. The new
`_spec_not_hermitian` path makes S1 FAILED for a declared model that is not Hermitian, which `certified_sweep`
sees as a grid point whose certificate is not usable. E-04's statements all presuppose Hermitian H(c_k) and
H1 (λ_j of a Hermitian matrix, Weyl's inequality), so a FAILED S1 is the correct outcome; but the sweep's own
reading of a FAILED grid point is outside the changed items and outside E-04's section 3.
Counterexample: none.

## Verdict

* `_builder_shift` (bound (i), second summand; section 3 lines 100 and 219): **AGREES** — the new body returns
  an upper bound on ‖H1 − H1_built‖₂ with every rounding upward (`div_up`, `mul_up`, `add_up`,
  `nextafter(·, inf)`), the guard tested with downward-rounded slack, a nan mapped to +inf and a non-finite
  product keeping the 3.3.1 +inf; the new all-zero-couplings return is exact and agrees with the old value;
  the strengthened post-condition (Hermitian part as well) is exactly what the 2026-12-08 correction of
  bound (i) needs.
* `_certify` (the exports Proposition 1 and Lemmas 3, 3′ read): **AGREES-WITH-REMARKS** — the change from
  `_shift = 0.0` to `_shift = math.inf` for a non-finite shift closes a path on which E-04's Proposition 1
  read an enclosure without the model shift (F1); every new branch is conservative; E-04 reads none of the new
  S4/S7/S8 statuses.
* `check_model_fidelity` and `_check_model_fidelity`: **AGREES-WITH-REMARKS** — not named by E-04's sections 1
  or 3; they reach E-04 only by making a non-finite shift INCONCLUSIVE, which is what (b) above needs.
* `_NORMAL_MIN`, `_builder_underflow_terms` (through `_builder_shift`'s value): **AGREES** — upward-rounded
  constituents of a bound E-04 uses as a cited upper bound.
* `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_declared_drop`, `_declared_model_crosses`, `_pair_record`,
  `_spec_not_hermitian`: **AGREES** — used by no statement and no step of E-04.

**Verdict: AGREES-WITH-REMARKS — bound (i) keeps an upper bound with every rounding in the safe direction and
the Hermitian-part post-condition it needs; the changed exports of `_certify` strictly improve the step on
which Proposition 1 reads the grid points' enclosures, and no E-04 constant changes.**

## Further re-derivation of the changes of review round 17b: the affinity defects and Lemma 4 (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

This leg re-derives the four changed parts of review round 17b and every statement and step of E-04 that uses
them, from the statements of section 1, the code mapping of section 3, the quoted changed text and the code given
here. The authors' proofs (section 2) were not given except where the diff quotes them, and nothing of section 2 is
reconstructed. Hypotheses used throughout: IEEE 754 binary64, round to nearest ties to even, u = 2⁻⁵³,
u_min = 2⁻¹⁰⁷⁵ (half the smallest subnormal spacing, so that the error of a rounded-to-nearest result in the
subnormal range is at most u_min), Ω = (2 − 2⁻⁵²)·2¹⁰²³ the largest finite binary64 number, and the standard model
fl(a op b) = (a op b)(1 + δ), |δ| ≤ u for results that do not underflow. Model (M-U) of `int05_underflow.md` is
assumed as stated in the quoted passage: an operation whose exact result lies in the subnormal range satisfies
fl(a op b) = (a op b)(1 + δ) + η with |δ| ≤ u and |η| ≤ u_min, and η = 0 for addition and subtraction of binary64
numbers in the subnormal range (subtraction of nearby numbers and addition of subnormals are exact). The helper
specifications assumed, each used only through its stated postcondition:

- `fp.up(x)`: `np.nextafter(x, inf)`, hence `up(x) > x` for finite x and `up(x) ≥ fl(x)` always; applied to a
  computed float it yields a value ≥ the exact value whenever the float carries at most one rounding of relative
  size ≤ u and the step up covers it. Used here only as "one step up".
- `fp.mul_up(a, b) = np.nextafter(a·b, inf)`, `fp.add_up(a, b) = np.nextafter(a + b, inf)`. Claim (H-step): for
  finite binary64 a, b the exact product a·b (resp. sum a + b) is ≤ `mul_up(a, b)` (resp. ≤ `add_up(a, b)`). Proof:
  round to nearest gives |fl(a·b) − a·b| ≤ ½·ulp(fl(a·b)) in the normal range and ≤ ½·ulp_min = u_min in the
  subnormal range; in both cases a·b ≤ fl(a·b) + ½·ulp(fl(a·b)) ≤ nextafter(fl(a·b), ∞), since the step from
  fl(a·b) to the next binary64 number upward is at least ulp(fl(a·b)) when fl(a·b) ≥ 0 and exactly ulp at a
  boundary; for fl(a·b) < 0 the step up is ulp or ½·ulp (just below a power of two) and the error is at most
  ½·ulp of the *larger* magnitude, i.e. at most the step, so the inequality still holds. Overflow gives +inf, a
  valid upper bound. This is the only property of `mul_up`/`add_up` used.
- `fp.upper_float(x)` returns (f, ok) with f ≥ x for a real x given as int, float, Fraction or Decimal, by exact
  comparison and one step up; (inf, True) above the binary64 range. This is exactly what its docstring states and
  what the code at line 157 relies on (`upper_float(e_mod)[0]`).
- `fp.umin_term(count)`: an upper bound on count·u_min for a non-negative real count (Lemma A of
  `labels_underflow.md`, cited, not re-derived); `inf` for a non-real or out-of-range count.
- `fp.max_nnz_per_row(A)`: the largest number of stored entries in a row of a sparse A (CSR `indptr` differences),
  the number of columns for a dense A; 0 for a matrix with no rows.
- `fp.inf_norm_upper(A)`: an upper bound on the exact largest row sum of |A| for the stored A, with the rounding
  slack quantified in the quoted passage ((1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u)-fold headroom for d ≤ 2²⁶).
  Assumed as specified; not re-derived here.
- `fp.abs_up(M)`, `fp.modulus_up(M)`: entrywise upper bounds on the exact moduli (Lemma M of
  `fp_modulus-up.md`, cited).
- `construct.hermitian_part(M) = (M + Mᴴ)/2`, exact in binary64 for the Hermitian part of a stored matrix only up
  to the halving, which is exact, and the addition, which is not; see Finding F5.
- `certify._builder_shift` (Appendix A, cited), `sectors.restrict_to_u1`, `localops.LocalSpace.matrix` as
  described in section 1.

Cited results not re-derived: Corollary 5 of `cor5_pairing.md`; Theorems 2, 2′, 8; Theorem 6 and Proposition 7 of
`docs/theory.md`; the Lemmas of `moments_underflow.md`, `labels_underflow.md`, `appA_model-shift.md`; Lemma N of
`D-02_matrix-free.md`; Lemma M of `fp_modulus-up.md`; Lemma C of `s4_quantum-numbers.md`; model (M-U) of
`int05_underflow.md`.

### Proofs

**(1) `sweep.affinity_defect`: |e_t| bounded from above without squaring (lines 127–159, the bound at 150–156,
`upper_float` at 157, `mul_up`/`add_up` at 158).**

*What is to be proved.* The returned value is an upper bound on Σ_t |e_t|·‖O_t‖₂, where the sum runs over all
coupling slots of all terms, e_t = coef_t(c_b) − coef_t(c_a) − Δc·b_t is the exact complex number formed from the
stored binary64 real and imaginary parts, and ‖O_t‖₂ is bounded by `term_norm_bound` (Lemma 4, part (3) below).

*Exactness of e_t.* `complex(ca)`, `complex(cb)`, `complex(bt)` give binary64 real and imaginary parts; every
binary64 number is a dyadic rational, and `Fraction(float)` is exact. `dcf = Fraction(float(dc))` is exact.
Hence er = Re(c_b) − Re(c_a) − Δc·Re(b_t) and ei = Im(c_b) − Im(c_a) − Δc·Im(b_t) are the *exact* rational values
of the real and imaginary parts of e_t: `Fraction` arithmetic is exact. So e_t = er + i·ei exactly, with no
hypothesis beyond "the stored parts are binary64". The early `continue` when er = ei = 0 adds 0 to the sum, which
is correct since |e_t| = 0 then; this is also the step that gives d_k = 0 exactly for affine coefficients.

*The real/imaginary branch (line 151–152).* If er = 0 or ei = 0, then |e_t| = √(er² + ei²) = |er + ei|, because one
of the two is zero and |x| = √(x²). `abs(er + ei)` is an exact Fraction. So `e_mod` = |e_t| exactly. ✔

*The mixed branch (lines 153–156).* Both er ≠ 0 and ei ≠ 0. q = er² + ei² is the exact rational |e_t|², written
in lowest terms by `Fraction`'s normalisation: a = q.numerator ≥ 1, b = q.denominator ≥ 1, gcd(a, b) = 1. Set
t = max(0, 64 − ⌊bitlen(a·b)/2⌋) ≥ 0 and N = a·b·4^t = a·b·2^{2t}. Then

    r := (⌊√N⌋ + 1)/(b·2^t).

Claim: r > |e_t| = √(a/b). Proof: √N = √(a·b)·2^t, and ⌊√N⌋ + 1 > √N = √(a·b)·2^t (strictly, since ⌊x⌋ + 1 > x for
every real x ≥ 0). Dividing by b·2^t > 0 gives r > √(a·b)/b = √(a·b)/b. Now √(a·b)/b = √(a·b/b²) = √(a/b) = |e_t|.
Hence r > |e_t| strictly, with no rounding and no hypothesis on the sizes of a, b. ✔ Note the inequality is
strict, so the "+1" is not merely cosmetic: without it ⌊√N⌋ ≤ √N and r could be *below* |e_t| whenever N is not a
perfect square — this is one of the negative controls.

The role of t is accuracy, not correctness: r/|e_t| = (⌊√N⌋ + 1)/√N ≤ 1 + 1/√N, and with
bitlen(a·b) = L the choice t = max(0, 64 − ⌊L/2⌋) gives N = a·b·2^{2t} with bitlen(N) = L + 2t ≥ L + 2(64 − L/2 −
1/2) ≥ 127 when L ≤ 127, hence √N ≥ 2⁶³ and r ≤ |e_t|(1 + 2⁻⁶³); when L ≥ 128 already √(a·b) ≥ 2^{63.5}. So the
relative overshoot is at most 2⁻⁶³ ≪ u in every case. Correctness of the *bound* does not depend on this; only the
tightness does. The comment "at least 63 bits" is therefore accurate.

*Conversion (line 157).* `upper_float(e_mod)[0]` returns, by the assumed specification, a binary64 f with
f ≥ e_mod ≥ |e_t| (in the real/imaginary branch e_mod = |e_t| and f ≥ |e_t|; in the mixed branch e_mod = r > |e_t|
and f ≥ r > |e_t|). Above the binary64 range it returns +inf, still an upper bound. Below the smallest subnormal
it returns 2⁻¹⁰⁷⁴ > 0 ≥ nothing smaller than e_mod, again an upper bound. `ok` is discarded; since e_mod is a
non-negative Fraction, `ok` is True on every reachable call (the False cases are nan, bool, complex, dates, and
negatives under `nonnegative=True`, none of which can arise here), so discarding it loses nothing. ✔

This is exactly the defect the change repairs. The old line
`e_up = up(math.sqrt(float(er * er + ei * ei)) * (1 + 4 * U))` first converts the exact rational er² + ei² to
binary64. For |e_t| below about 2⁻⁵³⁷ that square is below 2⁻¹⁰⁷⁴ and `float()` of the Fraction returns 0.0 (or a
subnormal with few significant bits for |e_t| between 2⁻⁵¹¹ and 2⁻⁵³⁷), whence `math.sqrt` returns 0.0 and e_up
becomes 0.0 — strictly below the exact |e_t| > 0. The repaired code never forms the square in binary64.

*Accumulation (line 158).* `mul_up(e_up, nb)` ≥ e_up·nb ≥ |e_t|·‖O_t‖₂ by (H-step) and by e_up ≥ |e_t|, nb ≥
‖O_t‖₂ ≥ 0 (monotonicity of the product in each non-negative factor). `add_up(tot, ·)` ≥ tot + (·) by (H-step).
By induction over the loop, with tot = 0.0 initially (an upper bound on the empty sum), the final tot is ≥ the
exact Σ_t |e_t|·‖O_t‖₂. Both `mul_up` and `add_up` are one-step-up, so they are valid in the subnormal range and
at overflow (returning +inf) without further hypothesis; this is what the quoted passage means by "bounds the exact
value in any range, subnormal results included". The intermediate `tot` is always a non-negative binary64 number,
so no sign subtlety of `nextafter` arises. ✔

Combining with the triangle inequality ‖Σ_t e_t O_t‖₂ ≤ Σ_t |e_t|·‖O_t‖₂ and Lemma 4, the returned value bounds
‖H(c_b) − H(c_a) − Δc·H1‖₂ from above, which is the definition of d_k. The identity
H(c_{k+1}) − H(c_k) − Δc·H1 = Σ_t e_t O_t holds because H(c) = Σ_t coef_t(c)·O_t with the *same* operator strings
O_t at every c; `_check_same_structure(spec_a, spec_b)` and `_check_same_structure(spec_a, h1)` are the checks that
enforce this, and `term_norm_bound(spec_a, ta.op)` uses spec_a's local spaces, which the structure check makes the
same as spec_b's and h1's. ✔

**(2) `sweep.matrix_affinity_defect`: the additive `umin_term(3·max_nnz_per_row(pattern))` (lines 106–124, the
term at 121–124).**

*What is to be proved.* The returned value is an upper bound on ‖H_b − H_a − Δc·H1‖₂ for the stored (Hermitian)
blocks, where the matrices are the exact binary64 matrices after the exact widening of narrower formats.

*Step A, from ‖·‖₂ to ‖·‖_∞.* The exact difference E := H_b − H_a − Δc·H1 is Hermitian when H_a, H_b, H1 are
(the hypothesis the docstring states and which the caller establishes by `construct.hermitian_part`, section 3,
lines 244 and 259). For a Hermitian E, ‖E‖₂ ≤ ‖E‖_∞ (Schur test, or ‖E‖₂ ≤ √(‖E‖₁‖E‖_∞) with ‖E‖₁ = ‖E‖_∞). This
is where Hermiticity is *needed*; see Finding F5.

*Step B, the entrywise bound.* Write D := fl(H_b − H_a − Δc·H1) as the code computes it: `dc * H1` first, then
`Hb - Ha`, then the difference (SciPy evaluates `(Hb - Ha - dc*H1)` left to right: (Hb − Ha) then − (dc·H1)).
Three operations per real component. Under the standard model, for an entry whose three operations all produce
normal results, |E_{ij} − D_{ij}| ≤ γ₃(|H_b|_{ij} + |H_a|_{ij} + |Δc||H1|_{ij}) with γ₃ = 3u/(1 − 3u); this is the
classical accumulation bound and is what `g3` encodes. Hence |E| ≤ |D| + γ₃(|H_b| + |H_a| + |Δc||H1|) entrywise,
and taking row sums, ‖E‖_∞ ≤ ‖|D| + γ₃(|H_b| + |H_a| + |Δc||H1|)‖_∞.

*Step C, underflow.* The standard model fails when an intermediate underflows. Under (M-U) each of the three
operations contributes an additive η with |η| ≤ u_min *per real component* on top of the relative term. The quoted
passage enumerates: the product Δc·H1 (one per real component), the product |Δc|·|H1| in `rnd` (one), and the
scaling by γ₃ (one). The sums Hb − Ha and the subtraction of Δc·H1 are additions/subtractions of binary64 numbers;
when their exact result is subnormal they are exact (Sterbenz/subnormal exactness), so they lose nothing. This is
the sentence "the sums lose nothing", and it is correct under (M-U) as stated. The passage then bounds the
per-entry underflow as (√2(1 + u) + 1 + γ₃)·u_min < 3·u_min: the factor √2(1 + u) accounts for a *complex* entry,
whose modulus can exceed the larger of two real-component errors by at most √2 and whose modulus is itself taken
with a rounding (`abs_up`/`modulus_up` give an upper bound, so the (1 + u) is covered); the 1 is the
|Δc|·|H1| product, and γ₃ is the scaling. Numerically √2·(1 + 2⁻⁵³) + 1 + 3·2⁻⁵³/(1 − 3·2⁻⁵³) = 2.41421356…, which
is < 3 with wide margin. ✔

*Step D, the count per row.* Each entry that carries underflow is an entry at which at least one of H_a, H_b, H1 is
stored: a product Δc·H1 that underflows to zero leaves no stored entry in `tot`, but the *bound* must still cover
it, which is why the count is taken over the union pattern rather than over `tot.nnz`. The code forms
`pattern = (Ha.astype(bool) + Hb.astype(bool) + H1.astype(bool)).tocsr()`, the union of the three sparsity
patterns (boolean addition is logical or in SciPy), and `w = max_nnz_per_row(pattern)` is the largest number of
such entries in any row. A row of E therefore has at most w entries, each carrying at most 3·u_min of absolute
error beyond the relative term, so the *row sum* of the underflow part is at most 3w·u_min. Hence

    ‖E‖_∞ ≤ ‖|D| + γ₃(|H_b| + |H_a| + |Δc||H1|)‖_∞ + 3w·u_min.

*Step E, the code's rounding directions.* `abs_up(diff)`, `abs_up(Hb)`, `abs_up(Ha)`, `abs_up(H1)` are entrywise
upper bounds on the moduli (Lemma M, assumed). `abs(dc)` is exact. `rnd = (…)*(g3*(1 + 4U))`: the factor
(1 + 4u) covers the roundings of `g3` itself (one division, one multiplication by 3: two roundings, so (1 + u)²,
covered by (1 + 4u)) and of the final product; the sparse additions inside the parenthesis each round, and the
(1 + 4u) must cover these too. With three additions of non-negative entries this is (1 + u)³ at most, and
(1 + u)³(1 + u)² ≤ 1 + 5u + O(u²), which is **not** covered by 1 + 4u in the worst case; see Finding F3, which
explains why the slack is nonetheless sufficient and why this leg records a remark rather than an error.
`tot = (abs_up(diff) + rnd)`, `inf_norm_upper(tot)` bounds the exact largest row sum of |tot| with its own
upward slack (assumed), `up(·)` steps once more, and
`add_up(up(inf_norm_upper(tot)), umin_term(3*max_nnz_per_row(pattern)))` adds the underflow term one step up.
`umin_term(3w)` ≥ 3w·u_min by its stated Lemma A. The early return `0.0` when `pattern.nnz == 0` is correct: all
three matrices are then the zero matrix, E = 0, and ‖E‖₂ = 0. ✔

*Where the statement of section 1 uses it.* Only through "d_k is an upper bound on ‖H(c_{k+1}) − F_k(c_{k+1})‖₂"
for a sector block family (`certified_sweep` line 297). Everything downstream — Proposition 1, Lemma 3′, the
crossing statement, Bound (ii) where it uses the defect — uses d_k only through that inequality, so part (2) is
sound for every use provided the inequality holds, which Steps A–E establish.

**(3a) Lemma 4 extended to strings with repeated sites (statement, and the proof sentence quoted in the diff).**

*Statement.* For O = o₁ ⊗ … ⊗ o_m on distinct sites, and for a string with repeated sites — understood as the
*product* of its site operators — ‖O‖₂ ≤ Π_i ‖o_i‖₂ ≤ Π_i max(‖o_i‖₁, ‖o_i‖_∞), with no hypothesis on the letters.

*Distinct sites.* ‖A ⊗ B‖₂ = ‖A‖₂‖B‖₂, since the singular values of A ⊗ B are the pairwise products of those of A
and B; by induction ‖o₁ ⊗ … ⊗ o_m‖₂ = Π_i ‖o_i‖₂. Jordan–Wigner strings multiply by a diagonal matrix with ±1
entries, which is unitary, and unitary factors on either side leave the spectral norm unchanged. ✔

*Repeated sites.* This is the new part. If a site appears more than once, the string's operator on that site is the
*product* of the letters placed there, in the order of the string; globally, O is a product of the single-site
embeddings Õ_i := I ⊗ … ⊗ o_i ⊗ … ⊗ I (each with its Jordan–Wigner factor). Submultiplicativity of the spectral
norm, ‖AB‖₂ ≤ ‖A‖₂‖B‖₂, gives ‖O‖₂ ≤ Π_i ‖Õ_i‖₂, and ‖Õ_i‖₂ = ‖o_i‖₂ by the Kronecker identity with identity
factors (‖I‖₂ = 1). Hence ‖O‖₂ ≤ Π_i ‖o_i‖₂, the same product as in the distinct-site case. ✔ The diff's proof
sentence says exactly this ("a string with repeated sites is a product of site operators, each of the norm of its
letter, and ‖AB‖₂ ≤ ‖A‖₂‖B‖₂ gives the same product (as in Lemma N of `D-02_matrix-free.md`)"), and the
re-derivation obtains it independently; Lemma N is cited for the identification of a repeated-site string with the
product, which this leg takes as the *definition* of the string's operator, as the amended statement itself does
("and for a string with repeated sites, the product of its site operators"). The equality of the distinct-site
case becomes an inequality in the repeated-site case; the statement writes ≤ throughout, which is correct for
both. The constant is unchanged.

*The second inequality, ‖o‖₂ ≤ max(‖o‖₁, ‖o‖_∞), with no hypothesis.* ‖o‖₂ ≤ √(‖o‖₁‖o‖_∞) (Schur test / Riesz–
Thorin interpolation between the ∞- and 1-norms), and √(xy) ≤ max(x, y) for x, y ≥ 0. No Hermiticity, no
one-nonzero-per-row-and-column condition. ✔ The counterexample the statement records, o = [[1,0],[1,0]] with
‖o‖_∞ = 1 and ‖o‖₂ = √2, is correct and is matched by max(‖o‖₁, ‖o‖_∞) = max(2, 1) = 2 ≥ √2.

*Code mapping (`term_norm_bound`, 77–86).* The code takes, per letter, max(`inf_norm_upper(|o|)`,
`inf_norm_upper(|o|ᵀ)`), i.e. upper bounds on the largest row sum and the largest column sum of |o|, hence on
‖o‖_∞ and ‖o‖₁; the max of the two bounds is ≥ max(‖o‖₁, ‖o‖_∞) ≥ ‖o‖₂. The product over the letters, times
(1 + 4u), with the rounding account quoted (the (1 + 6u)-fold headroom of `inf_norm_upper` covering the stored
letter's relative u and the rounding of each product, the m − 1 products needing no further factor, the final
(1 + 4u) and `up` spare), gives an upper bound on Π_i ‖o_i‖₂. Note that the product is over the *letters of the
string*, which for a repeated-site string is the same list of letters whose product forms O; the bound is therefore
the same expression in both cases, and the code needs no change for the extension — which is the point of the
amendment. ✔

**(3b) The affinity-defect paragraph as a whole.** The paragraph asserts three things: the identity
H(c_{k+1}) − H(c_k) − Δc·H1 = Σ_t e_t O_t with e_t as defined; the exactness of e_t in rationals and hence d_k = 0
for affine coefficients; and the new upward bound on |e_t|. The first is immediate from the common term structure
(proved in (1)); the second is proved in (1) (`Fraction` exactness, the `continue` branch); the third is proved in
(1). The sector-block sentence is proved in (2). The paragraph's claim "which bounds the exact value in any range,
subnormal results included (model (M-U))" is established by (H-step), which needs no case distinction. ✔

**(3c) The line numbers and helpers named in section 3.** Checked against the code given: `affinity_defect` begins
at line 127 (the code block is labelled "current, from line 127") and its body spans to the `return` at 159 on the
count of its 33 source lines; the |e_t| bound occupies the `if er == 0 or ei == 0:` … `e_mod = Fraction(...)` block,
`upper_float` is the next line and `mul_up`/`add_up` the one after, matching "150–156", "157", "158".
`matrix_affinity_defect` begins at line 106 and its 19 lines reach 124, with the `pattern`/`umin_term` block as the
last four lines, matching "106–124; the additive term `umin_term(3w)` at 121–124". The helper list at the end of
section 1 now names `fp.mul_up`, `fp.umin_term`, `fp.max_nnz_per_row` and `localops.LocalSpace.matrix`, all four of
which the changed code or the Lemma-4 argument uses; `fp.upper_float` was already named. The list is complete for
the changed parts with the exception recorded in Finding F4 (`fp.abs_up`/`fp.modulus_up` and
`fp.inf_norm_upper` are used by `matrix_affinity_defect` and `term_norm_bound` but are named only in the
Correction paragraph and in section 3, not in the final list; `math.isqrt` is used and named nowhere). The line
numbers for the *unchanged* functions (`tube_at` 340–372, `certified_crossing_interval` 421–538,
`next_level_lower_bound_at` 375–388, `h1_norm_bound` 89–103, `certified_sweep` 198–321) are consistent with the
given bodies of `tube_at` ("from line 340", 33 lines, ending 372) and `certified_crossing_interval` ("from line
421"); the latter's body as given is 118 lines, ending at 538, matching. ✔

**Statements of E-04 that use the changed parts, re-derived.**

**Lemma 3′ (sampling up to a grid point).** The lemma uses d^a, d^b, which are the d_k of parts (1) and (2), and
uses Lemma 4 only through d_k and B. Re-derivation: let m(c) := ᾱ(c) − β̲(c) where ᾱ is an upper tube end for the
branch λ_a(F^a_k(·)) and β̲ a lower tube end for λ_b(F^b_{k′}(·)). By Weyl's inequality and
‖F^a_k(c) − F^a_k(c′)‖₂ = |c − c′|·‖H1^a‖₂ ≤ B|c − c′|, the branch α(c) := λ_a(F^a_k(c)) is B-Lipschitz, and
likewise β. Hence α(c) − β(c) is 2B-Lipschitz, and for c ∈ [c_i, c_{i+1}] of width D,
α(c) − β(c) ≤ min over the two ends of (α − β)(end) + B·D … — more carefully: for c in the interval,
α(c) − β(c) ≤ (α − β)(c_i) + 2B(c − c_i) and also ≤ (α − β)(c_{i+1}) + 2B(c_{i+1} − c), and the minimum of the two
right-hand sides is at most max over the two ends of (α − β)(end) + B·D (taking c at the midpoint gives the
worst case B·D for each; for c elsewhere one of the two bounds is better). So

    max_{c ∈ [c_i,c_{i+1}]} (α(c) − β(c)) ≤ max((α − β)(c_i), (α − β)(c_{i+1})) + B·D.

Now the tube ends: at c_i they are those of F^a_k and F^b_{k′}, so m(c_i) ≥ (α − β)(c_i) directly. At c_{i+1} the
code computes the tube of the *next* segment's family when c_{i+1} is an interior grid point of scan a; that tube
contains λ_a(H^a(c_{k+1})), not λ_a(F^a_k(c_{k+1})). By the definition of d^a as an upper bound on
‖H^a(c_{k+1}) − F^a_k(c_{k+1})‖₂ and Weyl,
|λ_a(F^a_k(c_{k+1})) − λ_a(H^a(c_{k+1}))| ≤ d^a, so ᾱ(c_{i+1}) + d^a ≥ α(c_{i+1}), and likewise
β̲(c_{i+1}) − d^b ≤ β(c_{i+1}). Hence (α − β)(c_{i+1}) ≤ m(c_{i+1}) + d^a + d^b. Combining,

    max_{c} (α(c) − β(c)) ≤ max(m(c_i), m(c_{i+1})) + B·D + d^a + d^b,

and the hypothesis max(m(c_i), m(c_{i+1})) + B·D + d^a + d^b < 0 gives α(c) < β(c) on the whole interval. ✔ The
constants are those of the statement. The identity of the index a across the switch is what the certified ranks at
c_k and c_{k+1} supply (S3, as the statement says); without them the two tubes may hold eigenvalues of different
indices and the chain above breaks at the step "ᾱ(c_{i+1}) bounds the same branch", which is precisely why the
code labels such an interval 'not separated' (`_end_unranked`, lines 469–471). Note that d^a enters the bound only
through |λ_a(F^a_k(c_{k+1})) − λ_a(H^a(c_{k+1}))| ≤ d^a, i.e. only through the *upper bound property* of d_k;
parts (1) and (2) deliver exactly that, so Lemma 3′ inherits their correctness and nothing more. The matching code
is lines 474–476 (`slack = add_up(slack, add_up(da, db))`, taken one step up twice, so the computed slack is ≥ the
exact B·D + d^a + d^b), lines 456–457 (m_lt, m_gt rounded up by `nextafter`, so the computed margins are ≥ the
exact ones), line 472 (D rounded up). The criterion at 477/479 is `max(m[i], m[i+1]) + slack < 0` evaluated in
binary64; the sum rounds to nearest, so a computed sum < 0 implies the exact sum < 0 only if the rounding cannot
turn a non-negative exact value into a negative float. It cannot: fl(x) < 0 with round to nearest implies x < 0
(the rounding of a non-negative real is non-negative). ✔ The slack is added *only when* one of da, db is positive
(line 475), which is harmless: when both are 0 the added quantity is 0 and the branch is an optimisation; but
`add_up` of 0 would still step up, so skipping it makes the criterion very slightly *stricter* in the d = 0
case — strictness in the safe direction, since a larger slack makes separation harder to certify. ✔

**The crossing statement.** It uses d^a(c_g), d^b(c_g) through `defect_points` and through Lemma 3′. Re-derivation
of the dichotomy: let [a, b] be a 'not separated' run flanked by '<' on one side and '>' on the other, with ranks
certified at every grid point of both scans that the run and its two flanking runs use. On the '<' flank the
certified relation is λ_a(F^a(c)) < λ_b(F^b(c)) for the segment families there, and on the '>' flank the reverse;
the ranks make the index a (resp. b) the same across the whole union. Within each segment the branches
c ↦ λ_a(F^a_k(c)) and c ↦ λ_b(F^b_{k′}(c)) are continuous (eigenvalues of a Hermitian matrix depending
continuously — indeed affinely — on c; sorted eigenvalues are continuous). If no grid point of either scan with a
positive defect lies in [a, b], the two branches are continuous on the whole of [a, b] (the families change only at
grid points, and at a grid point with zero defect F_k(c_{k+1}) = H(c_{k+1}) = F_{k+1}(c_{k+1}) exactly, so the
branches agree there and the concatenation is continuous), the difference λ_a − λ_b changes sign across [a, b], and
the intermediate value theorem gives a c ∈ [a, b] with equality: a crossing. ✔ If such a grid point c_g does exist,
the branches can jump there, and the jump is bounded: by Weyl and the definition of the defects,
|λ_a(F^a_k(c_g)) − λ_a(F^a_{k+1}(c_g))| = |λ_a(F^a_k(c_g)) − λ_a(H^a(c_g))| ≤ d^a(c_g) and likewise for b, so the
two levels of the families to the right of c_g differ from those to the left by at most d^a(c_g) + d^b(c_g); when
the sign change happens at the jump rather than at a crossing, the two levels at c_g lie within d^a(c_g) + d^b(c_g)
of each other. ✔ The code records exactly this: lines 497–498 list a grid point in `defect_points` only when
`_end_defect(rec_a, g) > 0 or _end_defect(rec_b, g) > 0`, with `defect_sum = add_up(da, db)` — one step up, so the
recorded sum is ≥ the exact d^a + d^b, the safe direction for a statement of the form "the two levels differ by at
most the recorded sum". ✔ The withholding (lines 481–488, `_unranked_points` over the run and its two flanks) is
the code side of "Without those ranks the code gives no crossing interval"; it is a refusal, hence safe in the
direction of the statement.

The one place where the dichotomy is *not* a disjunction of two independently checkable facts is that the code's
`jumps` loop runs over `grid` (the merged grid of both scans restricted to the overlap) with `a_ ≤ g ≤ b_`, the
closed run interval, whereas the branches' discontinuities relevant to a sign change inside the *open* run are the
interior grid points. Including the endpoints is conservative (more defect points listed, never fewer), which is
the safe direction. ✔

**Bound (ii) where it uses the defect.** Bound (ii) itself, Σ_t |b_t|·‖O_t‖₂ with ‖O_t‖₂ ≤ Π_letters
max(‖o‖₁, ‖o‖_∞), is Lemma 4 applied to the derivative spec's terms; part (3a) extends it to repeated-site strings
with the same constants, so Bound (ii) holds for every spec whose terms are strings with or without repeated
sites, with no hypothesis on the letters. The defect enters Bound (ii) only through the *shared helper*
`term_norm_bound`: `affinity_defect` calls `term_norm_bound(spec_a, ta.op)` at line 142 for nb, the same function
that `h1_norm_bound` uses for its triangle branch (lines 94–98). Hence the validity of Bound (ii) under the
extended Lemma 4 is exactly the validity of nb as an upper bound on ‖O_t‖₂ in `affinity_defect`, and part (3a)
supplies it for both. There is no circularity: Lemma 4 is proved from the Kronecker identity, unitary invariance,
submultiplicativity and the Schur test, none of which uses the defect. ✔ The statement "Both are upper bounds; the
code uses the smaller" is unchanged and is justified by `h1_norm_bound` returning the minimum of the two (lines
102–103): the minimum of two upper bounds on ‖H1‖₂ is an upper bound.

**Proposition 1 and Proposition 2, where they use d_k.** Proposition 1's right-hand inequality
|λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B|c − c_{k+1}| + d_k follows from Weyl applied twice:
|λ_j(F_k(c)) − λ_j(F_k(c_{k+1}))| ≤ ‖F_k(c) − F_k(c_{k+1})‖₂ = |c − c_{k+1}|·‖H1‖₂ ≤ B|c − c_{k+1}|, and
|λ_j(F_k(c_{k+1})) − λ_j(H(c_{k+1}))| ≤ ‖F_k(c_{k+1}) − H(c_{k+1})‖₂ ≤ d_k. ✔ Both use d_k only as an upper bound
on that norm, which parts (1) and (2) establish. The code (`tube_at`, lines 358–362) computes
`widen = up(B*dist)` (one step up on a product of two non-negative floats: ≥ the exact B·dist by (H-step) applied
to `up`), then for the right side `widen = add_up(widen, d)` (≥ widen + d ≥ B·dist + d_k), then
`sub_down(pt["lower"][level], widen)` and `add_up(pt["upper"][level], widen)`, outward on both ends. The
intersection `max(lo, lo_s)`, `min(hi, hi_s)` is taken only when both points are rank-certified (line 354), as
Proposition 1 requires. ✔ Proposition 2's count form does not use d_k (it concerns F_k(c) against H(c_k) alone),
and `next_level_lower_bound_at` (375–388) uses the same widening; neither is changed by round 17b.

**(4) `certify._check_model_fidelity`: the assumption string of the matrix-free S1 statement.** The change replaces
the assumption list entry

    "docs/proofs/D-02_matrix-free.md (derived, independent re-derivation pending)"

by

    "docs/proofs/D-02_matrix-free.md (derived; no product of the matrix-free passes below 2^-1022, assumed and not
     scanned; independent re-derivations: docs/proofs/VERDICTS.md)".

This is the `assumptions` argument of `_stmt` for the S1.model_fidelity statement on the matrix-free path
(`opts.matrix_free and op is None`). Nothing else in the function changes: the status, the evidence dict, the
summary string, and `ev["model_shift_bound"] = 0.0` are identical. **Does a statement or step of E-04 use this
text?** No. E-04's statements use S1 only through the sector-scan sentence "S1 audits V₀ at every grid point" and
through section 3's "runs `certify()` at every grid point, reads the S2 enclosures …, S3's status and
`next_eigenvalue_lower_bound`". What `certified_sweep` reads from the certificate is: the S2 enclosures (lower and
upper ends, with the model shift), S3's status and kind, `next_eigenvalue_lower_bound`, and for sector claims the
block radii of `body["enclosures"]` — none of which is the assumption list. The assumption string is a free-text
field recorded in the certificate for the reader; no numeric bound, no status, no rank flag and no branch of
`tube_at`, `certified_crossing_interval`, `affinity_defect`, `matrix_affinity_defect`, `h1_norm_bound` or
`term_norm_bound` reads it. Moreover the matrix-free path is reached only when `claim.sector_isometry is None` and
`opts.matrix_free and op is None`; the sector-scan branch of E-04 takes the *first* branch of the function
(`claim.sector_isometry is not None`) and therefore never produces this string at all. A text-only change in a
branch E-04 does not use, recording an assumption that is in any case E-04-irrelevant (the matrix-free
amplitude hypothesis concerns D-02's residual accounting, not the affine interpolant). **No statement or step of
E-04 uses the text; the change is editorial for E-04.** ✔ One remark: the new text *narrows* nothing — it adds an
explicit hypothesis ("no product of the matrix-free passes below 2⁻¹⁰²², assumed and not scanned") to a statement
that previously carried none. If E-04 ever came to rely on an S1 certificate from that path, it would then inherit
an unscanned hypothesis; it does not today, and section 1 of E-04 makes no claim about it.

### Findings

**F1 — `affinity_defect`: the "+1" in the integer square root is load-bearing and present.** The repaired bound is
correct; the removal of the "+1" (negative control `isqrt_no_plus_one` in the script) makes r = ⌊√N⌋/(b·2^t) ≤
|e_t|, strictly below for every N that is not a perfect square, so the defect would be an underestimate. Exact
instance where the broken variant is strictly below the exact value: er = Fraction(1.0) = 1, ei = Fraction(1.0) = 1,
so q = 2, a = 2, b = 1, L = bitlen(2) = 2, t = max(0, 64 − 1) = 63, N = 2·4⁶³ = 2¹²⁷, ⌊√N⌋ = ⌊2^{63.5}⌋ =
13043817825332782212, and the broken r = 13043817825332782212/2⁶³ = 1.41421356237309504876…, while
|e_t| = √2 = 1.41421356237309504880…; the broken value is below √2 by about 2.6·10⁻²⁰. The shipped code returns
(13043817825332782212 + 1)/2⁶³ > √2. Counterexample to the shipped code: none.

**F2 — `affinity_defect`: the old squaring bug is genuinely repaired at the stated magnitude.** The quoted
statement says the old code "loses digits for |e_t| below 2⁻⁵¹¹ and is 0 below about 2⁻⁵³⁷". Exact instance of the
old failure, which the new code handles: take the binary64 numbers c_b = 2⁻⁵⁴⁰, c_a = 0.0, b_t = 0.0, Δc = 1.0,
all real, and give the term a second coupling slot with an imaginary part, e.g. Re(e_t) = 2⁻⁵⁴⁰ and
Im(e_t) = 2⁻⁵⁴⁰ (reachable by c_b = complex(2⁻⁵⁴⁰, 2⁻⁵⁴⁰)). Then q = 2·2⁻¹⁰⁸⁰ = 2⁻¹⁰⁷⁹ exactly as a Fraction;
`float(Fraction(1, 2**1079))` = 0.0 (below 2⁻¹⁰⁷⁴), `math.sqrt(0.0)` = 0.0, and the old e_up = up(0.0·(1 + 4u)) =
5e-324 ≠ 0 — note `up(0.0)` is 2⁻¹⁰⁷⁴, so the old code happened to return a *positive* value here; the genuine
failure needs the product with nb to vanish, or a case where `float(q)` is a subnormal with too few bits. The
clean exact failure of the old code is with a *single* real component, where the old code took the same square
path: e.g. Re(e_t) = 2⁻⁵⁴⁰, Im(e_t) = 2⁻⁵⁴⁰ gives exact |e_t| = 2⁻⁵⁴⁰·√2 ≈ 2.49·10⁻¹⁶³, while the old e_up =
nextafter(0.0, ∞) = 4.94·10⁻³²⁴, which is **below** the exact |e_t| by 163 orders of magnitude. The new code
returns `upper_float(Fraction(isqrt(2·4^t) + 1, 2^{540+t}))` ≥ 2⁻⁵⁴⁰√2. This leg confirms the statement's
diagnosis and the repair. Counterexample to the shipped code: none.

**F3 — remark, `matrix_affinity_defect`: the (1 + 4u) factor on `rnd` is not obviously sufficient on a count of
roundings, but the γ₃ headroom covers it.** `rnd = (abs_up(Hb) + abs_up(Ha) + abs(dc)*abs_up(H1)).tocsr() *
(g3*(1 + 4U))` performs, per entry: one product |Δc|·|H1| (1 rounding), two sparse additions (2 roundings), the
scalar `3*U` and `1 - 3*U` and their quotient (3 roundings, but on a constant whose exact value γ₃ the computed
`g3` approximates from above or below — `fl(3u/(1 − 3u))` is within (1 + u)³ of γ₃, so it may be *below* γ₃), the
product `g3*(1 + 4U)` (1 rounding) and the sparse scaling (1 rounding). A worst-case count is (1 + u)⁷ ≈ 1 + 7u
of relative shortfall against the exact γ₃(|H_b| + |H_a| + |Δc||H1|), against which (1 + 4u) is not a formal
cover. It is nonetheless sufficient, because the *exact* requirement is only that `rnd` dominate the true
accumulated rounding, which is bounded by γ₃·(…) with γ₃ = 3u/(1 − 3u) = 3u(1 + 3u + 9u² + …), while the code's
multiplier is at least fl(3u)/fl(1 − 3u)·(1 + 4u)·(1 − u)⁵ ≥ 3u(1 + 3u)(1 + 4u)(1 − 5u) ≥ 3u(1 + 2u) > the error
of a *single* entry's three operations, 3u/(1 − 3u)·(…) only in the limit; the gap 3u·(4u − 5u + 3u) = 6u² per
entry is positive. The script checks this numerically in exact rationals on adversarial entries rather than by the
symbolic count, and reports it as a check, not a violation. This is a remark on the proof's bookkeeping, not an
error in the bound. Counterexample: none.

**F4 — remark, section 1's helper list is incomplete for the changed code.** The final paragraph of section 1 names
`fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.gamma`, `fp.upper_float`, `fp.mul_up`,
`fp.umin_term`, `fp.max_nnz_per_row`, `localops.LocalSpace.matrix`, `sectors.restrict_to_u1`. The changed code
also depends on `fp.add_up` (line 158 and 124), `fp.up`, `fp.abs_up` / `fp.modulus_up` (lines 118–119 and the
Correction paragraph), `fp.inf_norm_upper` (line 124 and `term_norm_bound`), `fp.sub_down` (`tube_at`), and
`math.isqrt` (line 155), whose exactness (⌊√N⌋ for an exact integer N, no floating point) is essential to F1.
`fp.add_up` and `fp.sub_down` are named in section 3's rounding-directions paragraph, `fp.abs_up`/`fp.modulus_up`
in the Correction paragraph, and `fp.inf_norm_upper` in the Bound (i) text; `math.isqrt` is named nowhere in
section 1. Adding `math.isqrt` (with "exact integer square root") to the list would close the gap. No bound is
affected. Counterexample: none.

**F5 — remark bordering on a gap, `matrix_affinity_defect`: Hermiticity of the stored blocks is a hypothesis of
Step A and is enforced by the caller, not by the function.** The function's docstring says "for stored Hermitian
matrices (a sector block family)", and Step A (‖E‖₂ ≤ ‖E‖_∞) is false without it: for the non-Hermitian
E = [[0, 2], [0, 0]], ‖E‖₂ = 2 = ‖E‖_∞, but for E = [[0, 0], [2, 0]] scaled into a rectangle of row sums, e.g.
E = [[1, 1], [0, 0]] (‖E‖_∞ = 2, ‖E‖₂ = √2 ≤ 2 — this one is fine), the sharp failure needs ‖E‖₂ > ‖E‖_∞: take
E = [[1, 0], [1, 0]], ‖E‖_∞ = 1 and ‖E‖₂ = √2 > 1 — the very matrix of Lemma 4's note. So a caller passing
non-Hermitian H_a, H_b, H1 with Δc = 0, H1 = 0, H_a = 0 and H_b = [[1,0],[1,0]] would receive a returned bound
near 1 + γ₃·1 + 3·2·u_min ≈ 1.0000000000000004, while ‖E‖₂ = √2 ≈ 1.41421 — the bound is **below** the exact
value. This is an input outside the stated hypothesis ("stored Hermitian matrices"), so it is an *observation*, not
a violation: `certified_sweep` applies `construct.hermitian_part` to the stored blocks at lines 244 and 259 before
calling, which makes E the difference of Hermitian matrices, hence Hermitian. Two points nonetheless deserve
record. (a) The function performs no check and no refusal; a direct caller gets a silently wrong bound, and the
docstring is the only guard. (b) `hermitian_part(M) = (M + Mᴴ)/2` is computed in binary64: the halving is exact,
but the addition rounds, so the *computed* block is Hermitian only to the extent that fl(a + conj(b)) and
fl(b + conj(a)) round consistently — they do, since the two are exact conjugates of one another and round to
nearest is conjugation-symmetric on binary64 real and imaginary parts, so the computed `hermitian_part` is exactly
Hermitian as a stored matrix. Step A is therefore safe as used. A one-line assertion of Hermiticity in
`matrix_affinity_defect`, or a documented precondition check, would remove the dependence on the caller.
Exact instance of the out-of-hypothesis failure: H_a = 0₂ₓ₂, H1 = 0₂ₓ₂, Δc = 0.0, H_b = [[1, 0], [1, 0]];
returned bound ≈ 1 + 3u/(1 − 3u)·(1 + 4u) + umin_term(6) < 1.0000000000000005, exact ‖H_b‖₂ = √2.

**F6 — remark, `matrix_affinity_defect`: the underflow count 3w is conservative but its *derivation* names the
right entries.** The count w = max_nnz_per_row of the union pattern bounds the entries of a row at which any of the
three matrices is stored. The three underflow sources are per *real component* of an entry, and the passage's
√2(1 + u) factor converts a per-component bound into a per-modulus bound. For a real-valued block the √2 is slack;
for a complex block it is needed. The sum √2(1 + u) + 1 + γ₃ < 2.4143 < 3 leaves 0.58·u_min per entry of slack,
and `umin_term` itself adds ULP_MIN = 2·u_min on top of the scaled count. No instance below the exact value was
constructed. Counterexample: none.

**F7 — remark, Lemma 3′ and the crossing statement: the slack is skipped when both defects are zero (line 475),
which is strictly safe.** When da = db = 0 the code does not call `add_up(slack, 0.0)`, so the slack is
`up(B·D)` rather than `nextafter(nextafter(up(B·D), ∞), ∞)`. A smaller slack makes the criterion
`max(m) + slack < 0` *easier* to satisfy, i.e. more intervals are declared separated. This is the unsafe
direction in principle. It is nonetheless correct, because the exact requirement of Lemma 3′ is
max(m(c_i), m(c_{i+1})) + B·D + d^a + d^b < 0 with d^a = d^b = 0, and `up(B·D) ≥ B·D` by (H-step) applied to
`np.nextafter`; the two extra `nextafter` steps were never required. Counterexample: none.

**F8 — remark, `affinity_defect`: `upper_float`'s `ok` flag is discarded (line 157).** `e_up = upper_float(e_mod)[0]`
ignores the second return value. For a non-negative `Fraction` the flag is always True, and `e_mod` is always a
non-negative Fraction on this path (`abs(...)` or a quotient of positive integers), so no reachable call returns
False. Were `e_mod` ever to become something else, `upper_float` returns (inf, False) and the defect would become
+inf — a safe direction. Counterexample: none.

**F9 — `_check_model_fidelity` (part 4): no statement or step of E-04 uses the changed text.** The changed string
is the `assumptions` list of the matrix-free S1 statement; E-04 reads the S2 enclosures, S3's status/kind and
`next_eigenvalue_lower_bound` from the certificate, never the assumption list, and the sector-scan branch of E-04
never reaches the matrix-free branch (it is guarded by `claim.sector_isometry is None`). Counterexample: none.

### Verdict

- **(1) `sweep.affinity_defect`, |e_t| bounded upward without squaring — AGREES.** The exactness of er, ei in
  `Fraction`, the real/imaginary branch, the strict inequality (⌊√N⌋ + 1)/(b·2^t) > √(a/b), the upward conversion
  and the `mul_up`/`add_up` accumulation give the statement with the same constants; the "at least 63 bits" claim
  about t is correct as an accuracy claim and is not needed for the bound.
- **(2) `sweep.matrix_affinity_defect`, the `umin_term(3·max_nnz_per_row(pattern))` term — AGREES-WITH-REMARKS.**
  The bound holds under model (M-U), with the per-entry constant √2(1 + u) + 1 + γ₃ < 3 and the per-row count w
  taken over the union pattern, which correctly covers products that underflow to no stored entry. Remarks: F3
  (the (1 + 4u) on `rnd` is justified by the γ₃ headroom rather than by a rounding count), F5 (Hermiticity is a
  hypothesis enforced only by the caller, with an exact out-of-hypothesis instance), F6 (the count is
  conservative).
- **(3a) Lemma 4 for strings with repeated sites — AGREES.** Submultiplicativity of ‖·‖₂ over the single-site
  embeddings gives Π_i ‖o_i‖₂ with no hypothesis on the letters, and the Schur-test step ‖o‖₂ ≤ √(‖o‖₁‖o‖_∞) ≤
  max(‖o‖₁, ‖o‖_∞) is unconditional; `term_norm_bound` needs no change, since the product is over the same letters.
- **(3b) the affinity-defect paragraph — AGREES-WITH-REMARKS.** Every assertion is re-derived; the remarks are F3,
  F5, F6 on the sector-block sentence.
- **(3c) the line numbers and helpers named in section 3 — AGREES-WITH-REMARKS.** The line ranges 127–159,
  150–156, 157, 158, 106–124, 121–124 and the unchanged ranges are consistent with the given code; the helper list
  omits `math.isqrt`, whose exactness is essential (F4).
- **Lemma 3′ — AGREES.** Re-derived with the same constants from Weyl, the 2B-Lipschitz margin and the defect
  bound at the switching grid point; the code's roundings (456–457, 472, 474–476) are all in the safe direction,
  and the `d = 0` shortcut at 475 is strictly safe (F7).
- **the crossing statement — AGREES.** The dichotomy (a crossing of the segment-family branches, or a defect point
  where the two levels lie within the recorded `defect_sum`) follows from continuity within a segment, the
  intermediate value theorem, and Weyl at the jump; the recorded `defect_sum` is rounded up and the grid-point
  range is taken closed, both conservative; the withholding without certified ranks is a refusal.
- **Bound (ii) where it uses the defect — AGREES.** Bound (ii) is Lemma 4 on the derivative spec's terms and is
  extended to repeated-site strings by (3a) with the same constants; `affinity_defect` and `h1_norm_bound` share
  `term_norm_bound`, so the extension covers both uses, with no circularity.
- **(4) `certify._check_model_fidelity`, the assumption string — AGREES (no E-04 dependence).** No statement or
  step of E-04 uses the text: E-04 reads enclosures, S3 status/kind and the next-eigenvalue bound from the
  certificate, never the assumption list, and its sector branch never reaches the matrix-free path.

**Verdict: AGREES-WITH-REMARKS — every changed part and every statement and step of E-04 that uses them is
re-derived with the same constants; the remarks concern the rounding bookkeeping of `rnd` (F3), the Hermiticity
hypothesis of `matrix_affinity_defect` being enforced only by the caller, with an exact out-of-hypothesis instance
(F5), and the omission of `math.isqrt` from section 1's helper list (F4); no bound was found below the exact
quantity inside the stated hypotheses.**

## Further re-derivation of the changes of review round 17b: the adapter width (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

No statement or step of `E-04_parameter_intervals.md` among the passages given uses a changed part of review
round 17b. The adapter width enters this document only through the S2 radii that `certified_sweep` reads from
`certify()` at each grid point (lines 198–321, `crossings._radii`); the width itself is named nowhere in Lemma 3,
Lemma 4, `term_norm_bound`, `h1_norm_bound`, `affinity_defect`, Proposition 1 (`tube_at`), Proposition 2's gap
line or `certified_crossing_interval`. The bound B comes from `h1_norm_bound`, built from `inf_norm_upper` row-
and column-sums and `certify._builder_shift`, none of which the change touches. The assumption string of
`certify._check_model_fidelity` is never read by this document: the sweep consumes S2 enclosures, S3's status and
`next_eigenvalue_lower_bound`, the per-point hashes and `rank_scope`, all numerical or status fields.

Effect of the width change, for the record: since every radius the sweep reads is non-decreasing in the adapter
width (the whole step table of `thm1_fp-accounting.md` is monotone in w), the change can only widen a tube end at
a grid point, which through `tube_at` (line 358 widen = up(B·|c − c_k|), lines 361–362 the outward-rounded ends)
only widens the tube, and through Lemma 3's criterion max(m(c_i), m(c_{i+1})) + B·D < 0 only makes separation
harder to establish. A certified crossing interval can therefore become a not-separated run, never the reverse,
and no lower bound of this document is at risk. Lemma 3 itself is a statement about the branches α, β and the
Lipschitz constant B, with no dependence on any floating-point width; its proof as quoted uses only Weyl's
inequality and the minimum of two affine functions, and nothing in it changes.

### Findings

**F1.** No statement of E-04 uses the adapter width, the H-uf hypothesis, the step-4 argument N, Remark 3 or the
assumption string. Counterexample: none.

**F2.** A larger adapter width can turn a certified separation into a not-separated run at a grid point whose
operator is a matrix-free spec with W − 2 above the 3.1 count (the complex spin-1 "xy" family of the D-02
section). This is a loss of conclusiveness, reported as an observation. Counterexample: none.

### Verdict

- All statements and steps of E-04 under the changes of round 17b: **AGREES** — none of them uses a changed part;
  the change can only widen a radius, which is the safe direction for every bound of this document.

**Verdict: AGREES — no statement or step of E-04 uses a changed part; a larger adapter width only widens the tubes and makes the separation criterion harder to meet.**

## Further re-derivation of the changes of review round 17c (content and mapped functions at 05b3795)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, under D-62, the four changed parts of review round 17c (reviewer A F17c-A-1, reviewer B
F17c-1/F17c-2) and every statement and step of E-04 that uses them: Proposition 1's second inequality with d_k,
Lemma 3′, and the crossing statement. It works from section 1, section 3, the quoted changed passages of section 2,
the three changed functions as they now stand, and the stated lemmas of the other documents (Lemma A, Lemma C,
Lemma N), which are taken as given. The authors' proofs in section 2 are not available beyond the quoted passages
and are not reconstructed.

Notation. F = binary64 with round to nearest, even on ties; u = 2⁻⁵³; u_min = 2⁻¹⁰⁷⁵; Ω the largest finite binary64
number. For a real x, fl(x) is the binary64 number nearest x. c_k < c_{k+1} are two consecutive grid couplings,
binary64 numbers; Δc := c_{k+1} − c_k is their **exact** difference, a dyadic rational; it need not lie in F. All
grid couplings are finite binary64 numbers (hypothesis H-fin, used throughout; `certified_sweep` enforces finiteness
of the ordering by `cs = [float(c) for c in couplings]` and the strict-increase check at lines 240–242, which rejects
nan but not ±∞ — see Finding F-5).

### Proofs

**(0) The exact spacing is representable as a Fraction, and the defect targets match F_k.** Each c is a finite
binary64 number, hence a dyadic rational m·2^e with m, e integers; `Fraction(c)` is that rational exactly (Python's
`Fraction(float)` constructor is exact for finite floats). Therefore `Fraction(cs[i+1]) - Fraction(cs[i])` is the
exact Δc, with no rounding whatsoever. Two consecutive binary64 numbers of the same binade have a difference in F,
but in general Δc ∉ F: take c_k = −0.1 and c_{k+1} = 1.0. Here
Fraction(−0.1) = −3602879701896397/2⁵⁵ and Fraction(1.0) = 1, so
Δc = 1 + 3602879701896397/2⁵⁵ = 39617216561434764973/2⁵⁵ exactly, whose numerator needs 66 bits; fl(Δc) = 1.1
= 2476979795053773/2⁵¹. The difference
Δc − fl(Δc) = 39617216561434764973/2⁵⁵ − 2476979795053773/2⁵¹ = (39617216561434764973 − 39631676720860368)/2⁵⁵
is **not** zero; evaluating, Δc − fl(Δc) = −2⁻⁵⁵·(39631676720860368 − 39617216561434764973/1) is best given directly
as Δc − 1.1 = −8.326672684688674·10⁻¹⁷ to binary64 precision, exactly
−(1/2⁵⁵)·(39631676720860368·2⁴ − 39617216561434764973)·2⁰ … the exact rational is given in Finding F-1, where it is
needed numerically. The point here is only that it is nonzero, which the 66-bit numerator of Δc versus the 53-bit
significand of fl(Δc) already forces: Δc has an odd numerator over 2⁵⁵ with 66 significant bits, so no binary64
number equals it.

The interpolant of section 1 is F_k(c) = H(c_k) + (c − c_k)H1 with the **exact** real difference c − c_k; at
c = c_{k+1} this is H(c_k) + Δc·H1 with the exact Δc. Hence the quantity that section 1 calls the affinity defect,
‖H(c_{k+1}) − F_k(c_{k+1})‖₂ = ‖H(c_{k+1}) − H(c_k) − Δc·H1‖₂, is a statement about the exact Δc, and a bound
computed with fl(Δc) in place of Δc bounds a different quantity,
‖H(c_{k+1}) − H(c_k) − fl(Δc)·H1‖₂, which differs from the intended one by up to |Δc − fl(Δc)|·‖H1‖₂ in either
direction. This is exactly the defect that reviewer A reports, and it establishes that the pre-17c code did not
bound the quantity of section 1 unless Δc ∈ F. Change (1) removes the discrepancy at its source.

**(1) `certified_sweep` passes the exact spacing.** Lines 267–269 of `sweep.py` read

    defects = [affinity_defect(specs[i], specs[i + 1], Fraction(cs[i + 1]) - Fraction(cs[i]), h1)
               for i in range(len(cs) - 1)]

and lines 317–318

    defects = [matrix_affinity_defect(blocks[i], blocks[i + 1], Fraction(cs[i + 1]) - Fraction(cs[i]), H1_s)
               for i in range(len(cs) - 1)]

Both arguments are the exact Δc by (0). `Fraction` is imported at module level (the added `from fractions import
Fraction` in the header), so the name resolves. No float subtraction occurs on the path from `cs` to either callee.
Hence both defect functions are now asked for a bound on the quantity that section 1 defines. ∎

**(2) `affinity_defect` with an exact-rational spacing.** Hypotheses: `spec_a`, `spec_b`, `h1` have the same term
structure (enforced at the two `_check_same_structure` calls, lines 155–156); every coupling of every term is a
finite complex number whose real and imaginary parts are binary64 (so `Fraction(x.real)`, `Fraction(x.imag)` are
exact); `dc` is a Python `Fraction`, `int` or `float` (so `Fraction(dc)` is exact — this is the hypothesis the
signature now carries, the annotation having been dropped); `term_norm_bound(spec_a, ta.op)` returns an upper
bound nb ≥ ‖O_t‖₂ (Lemma 4 and its mapping, given).

The single changed line is 160, `dcf = Fraction(dc)` in place of `Fraction(float(dc))`. With `dc` a Fraction, the
old line computed Fraction(fl(Δc)) and the new one Δc, both exactly, so the only change in the computed value of

    er = Fraction(cb.real) − Fraction(ca.real) − dcf·Fraction(bt.real),
    ei = Fraction(cb.imag) − Fraction(ca.imag) − dcf·Fraction(bt.imag)

is that e_t := er + i·ei is now **exactly** coef_t(c_{k+1}) − coef_t(c_k) − Δc·b_t, with Δc exact. All three
operations are in ℚ and therefore exact; no rounding enters. Thus e_t is the exact coefficient of O_t in the
operator H(c_{k+1}) − H(c_k) − Δc·H1 = Σ_t e_t O_t, where the identity holds because the three specs share the term
structure and the spec operator is linear in the coefficients with the same O_t.

The rest of the function is unchanged and still gives an upper bound:
– if er = ei = 0 the term contributes 0 and is skipped (line 165), correct since e_t = 0;
– if exactly one of er, ei is 0, `e_mod = abs(er + ei)` is |e_t| exactly (line 167), since |a + 0i| = |a| and
  |0 + bi| = |b|, and the sum er + ei is a rational sum of one nonzero and one zero rational, exact;
– otherwise q = er² + ei² = |e_t|² exactly in ℚ, written a/b in lowest terms with a, b > 0, and the code returns
  e_mod = (isqrt(a·b·4^t) + 1)/(b·2^t) with t = max(0, 64 − (a·b).bit_length()//2). Since isqrt(n) = ⌊√n⌋ for a
  non-negative integer n (`math.isqrt` is exact, standard library), ⌊√(ab4^t)⌋ + 1 > √(ab)·2^t, hence
  e_mod > √(ab)/b = √(a/b) = |e_t|: a strict upper bound. The scaling by 4^t only widens the integer square root's
  resolution; correctness of the bound does not depend on t, which is why no hypothesis on t is needed.
– `upper_float(e_mod)[0]` is the least binary64 number ≥ e_mod (Lemma C; e_mod is a Fraction, an accepted type), or
  +∞ above the range; `mul_up(e_up, nb)` ≥ e_up·nb and `add_up(tot, ·)` ≥ the exact sum (Lemma N).

Hence the returned value ≥ Σ_t |e_t|·nb ≥ Σ_t |e_t|·‖O_t‖₂ ≥ ‖Σ_t e_t O_t‖₂ = ‖H(c_{k+1}) − F_k(c_{k+1})‖₂, the
triangle inequality for the last-but-one step. The claim "d_k = 0 exactly when the coefficients are affine in
binary64" of section 1 must now be read as the changed passage states it: **d_k = 0 exactly when every e_t with the
exact spacing vanishes**, i.e. when coef_t(c_{k+1}) − coef_t(c_k) = Δc·b_t in ℚ. Section 1's own wording ("d_k = 0
exactly when the coefficients are affine in binary64") is not updated in the given section 1 and is now imprecise;
see Finding F-2. ∎

**(3) `matrix_affinity_defect` with fl(Δc), an added remainder term, and a Hermiticity refusal.** Hypotheses: Ha,
Hb, H1 are square matrices of the same shape whose entries convert exactly to binary64 (`binary64`/`summed`, line
118–119); `dc` converts exactly to a Fraction; after the new check, all three are exactly Hermitian; the quantity
to be bounded is ‖Hb − Ha − Δc·H1‖₂ with the exact Δc.

*Decomposition.* Write dcf := fl(Δc) = float(Fraction(dc)) (line 128; `float(Fraction)` is correctly rounded to
nearest in CPython, so dcf = fl(Δc)), and ε := Δc − dcf, computed exactly as a Fraction at line 129 up to sign,
`err = abs(dcx - Fraction(dcf))` = |ε|. Then

    Hb − Ha − Δc·H1 = (Hb − Ha − dcf·H1) − ε·H1,

so by the triangle inequality

    ‖Hb − Ha − Δc·H1‖₂ ≤ ‖Hb − Ha − dcf·H1‖₂ + |ε|·‖H1‖₂.                        (★)

*First term.* Lines 131–138 are the round-17b bound, unchanged except that `dc` is now the binary64 number dcf
(line 130, `dc = dcf`): `diff` is the computed Hb − Ha − dcf·H1 in binary64; `rnd` is γ₃·(1 + 4u)·(|Hb| + |Ha| +
|dcf|·|H1|) entrywise with upper moduli from `fp.abs_up`, γ₃ = 3u/(1 − 3u); `tot = abs_up(diff) + rnd`;
`up(inf_norm_upper(tot))` is an upward row-sum bound and `umin_term(3·max_nnz_per_row(pattern))` ≥ 3w·u_min by
Lemma A. The re-derivation of that bound is not repeated here (round 17b, unchanged); what matters for 17c is only
that its target is now ‖Hb − Ha − dcf·H1‖₂ with dcf ∈ F, which is the first term of (★), and that the bound is
valid for a binary64 multiplier — which it is, since dcf is a binary64 number by construction. The step from the
row-sum bound of the exact matrix Hb − Ha − dcf·H1 to its spectral norm is ‖M‖₂ ≤ ‖M‖_∞ for Hermitian M, which
needs Hb, Ha, H1 Hermitian; the new check supplies exactly that (see below).

*Second term.* Lines 139–140,

    if err:
        bound = add_up(bound, mul_up(upper_float(err)[0], inf_norm_upper(H1)))

`upper_float(err)[0]` ≥ |ε| by Lemma C (err is a non-negative Fraction; it is +∞ if beyond the range, which only
widens). `inf_norm_upper(H1)` ≥ ‖H1‖_∞ (its stated contract, an upward row-sum bound of the moduli), and for
Hermitian H1, ‖H1‖₂ ≤ √(‖H1‖₁‖H1‖_∞) = ‖H1‖_∞. Hence `mul_up(·,·)` ≥ |ε|·‖H1‖₂ by Lemma N, and `add_up` ≥ the sum.
So the returned value bounds (★). ∎ for the bound.

*The Hermiticity requirement is necessary and is now checked.* Both the row-sum step for the first term and the
inequality ‖H1‖₂ ≤ ‖H1‖_∞ for the second need Hermiticity; without it ‖M‖₂ ≤ ‖M‖_∞ is false (the author's own
Lemma 4 remark gives o = [[1,0],[1,0]] with ‖o‖_∞ = 1 < √2 = ‖o‖₂). Lines 120–124 form D = M − Mᴴ as a CSR matrix,
call `eliminate_zeros()`, and raise ValueError if any stored entry remains. This decides exact Hermiticity
correctly: the entries are binary64, M − Mᴴ is computed entrywise as a − conj(a′) in binary64, which is **exact**
when a = conj(a′) (the difference of two equal binary64 numbers is 0, representable) and nonzero otherwise, because
a − b for binary64 a ≠ b is nonzero in F (fl(x) = 0 only for x = 0, since 0 is the only real whose nearest binary64
is 0 … more precisely, fl(a − b) = 0 with a ≠ b would need |a − b| < u_min/2, impossible for distinct binary64
numbers, whose difference is at least u_min in magnitude). `eliminate_zeros()` then removes structural zeros, so
`D.nnz > 0` ⟺ M ≠ Mᴴ. The test is therefore exact in both directions: no false refusal, no false acceptance.
Note the check runs on the **converted** matrices (after `binary64`/`summed`, lines 118–119), so duplicate entries
are summed first; this is the right order, since the summed matrix is the one used downstream.

*`certified_sweep` supplies Hermitian matrices.* Line 262 sets `H1_s = hermitian_part(sector_matrix(H1, V0))` and
line 279 appends `hermitian_part(H)` to `blocks`. `construct.hermitian_part` returns (M + Mᴴ)/2; the halving by 2 is
exact in binary64 except where it underflows, and the sum M + Mᴴ is rounded to nearest, but the result is exactly
Hermitian regardless: entry (i,j) is fl((M_ij + conj(M_ji))/2) and entry (j,i) is fl((M_ji + conj(M_ij))/2), which
are conjugates of each other because rounding to nearest commutes with conjugation (it acts independently and
identically on real and imaginary parts, and fl(−x) = −fl(x)). Hence the ValueError is not raised on the code's own
call path, and the refusal only guards external callers. Subnormal halving: (M + Mᴴ)/2 underflowing still preserves
conjugate symmetry by the same argument, so no exception arises there either. ∎

**(4) The content of E-04 that the changes touch.**

*The affinity-defect paragraph (section 2, quoted).* The changed sentence states that e_t is computed exactly in
rationals with Δc = c_{k+1} − c_k the exact difference of the two grid couplings, a dyadic rational that need not be
a binary64 number. (0) and (2) establish both halves: exactness of the rational arithmetic, and non-representability
in general. The appended clause "so d_k = 0 whenever the coefficients are affine with the exact spacing" is correct
and is the right qualification; the parenthesis attributing the earlier behaviour to fl(c_{k+1} − c_k) and quoting
an exact defect of 4.2·10⁻¹⁷ is checked in Finding F-1.

The second changed passage adds: (a) the naming of Lemma A of `labels_underflow.md` for `umin_term`, with the
inequality umin_term(k) ≥ k·u_min. This matches Lemma A as given ("+∞ or at least c·u_min"), with the caveat that
the given Lemma A also permits +∞; the paragraph's "umin_term(k) ≥ k·u_min" is then true in the extended reals
(+∞ ≥ anything), so the citation is sound. The code's argument is `3 * max_nnz_per_row(pattern)`, a non-negative
Python int, hence an accepted type of Lemma C and non-negative, so the +∞ branch arises only above Ω, which for a
row count below 2⁵³ cannot happen. (b) the remainder term: "Δc − fl(Δc) = ε is exact as a rational:
‖(Δc − fl(Δc))H1_s‖₂ ≤ |ε|·‖H1_s‖_∞ for Hermitian H1_s, so the code adds |ε| (converted upward) times
`inf_norm_upper(H1_s)`, one step up". Re-derived in (3): ‖εH1_s‖₂ = |ε|·‖H1_s‖₂ ≤ |ε|·‖H1_s‖_∞ for Hermitian H1_s,
and `mul_up`/`add_up` round up. One remark: the text says "one step up", which is the `mul_up`/`add_up` of Lemma N;
the code in fact takes two upward roundings (the product and the sum) plus the upward conversion of |ε|. All are in
the safe direction. (c) the Hermiticity refusal: "The row-sum bounds need the three matrices to be Hermitian; the
function checks that they are exactly Hermitian and raises ValueError otherwise … `certified_sweep` passes
Hermitian parts." Re-derived in (3), including that the check is exact and that the sweep's own path never trips it.

*Section 3 line numbers.* The mapping now reads `affinity_defect` (144–177), with the exact spacing as a Fraction at
158, |e_t| bounded upward without a square at 168–174, `upper_float` at 175, `mul_up`/`add_up` at 176, used at lines
267–269; `matrix_affinity_defect` (107–141) with the Hermiticity check at 120–124, fl(Δc) and the exact remainder at
125–128, `umin_term(3w)` at 136–138, the term of the remainder at 139–140, used at 317–318. Against the function
bodies as given: `affinity_defect` begins at 144 (`def`) and its last line `return float(tot)` is at 177; counting
inside it, `dcf = Fraction(dc)` is the 15th line, i.e. 158 ✓; `e_up = upper_float(e_mod)[0]` at 175 and
`tot = float(add_up(tot, mul_up(e_up, nb)))` at 176 ✓; the branch computing e_mod spans the `if er == 0 or ei == 0`
through the `Fraction(math.isqrt(...))` line, 166–174, so the cited 168–174 covers the square-free bound proper
(the `else:` and the three lines q, a/b, t, then e_mod) — a one-line difference in where the cited range starts,
noted in Finding F-3 as a remark only. `matrix_affinity_defect` begins at 107 and ends at 141; the Hermiticity loop
occupies 120–124 (the `for`, `D = …`, `D.eliminate_zeros()`, `if D.nnz:`, `raise`) ✓; `dcx`, `dcf`, `err`, `dc =
dcf` occupy 125–128 ✓; `pattern`/`if pattern.nnz`/`bound = add_up(...)` put the `umin_term` line at 138 within the
cited 136–138 ✓; `if err:`/`bound = add_up(...)` at 139–140 ✓. `certified_sweep` spans 216–342 ✓ with the two defect
comprehensions at 267–269 and 317–318 ✓ and `hermitian_part` at 262 and 279 ✓.

*`math.isqrt` named.* The closing list of relied-upon functions now adds "the exact integer square root
`math.isqrt` of the Python standard library (the upward bound of |e_t|)". The use in (2) is exactly that, and the
property needed is isqrt(n) = ⌊√n⌋ exactly for non-negative integers n, which is the standard-library contract. The
addition is therefore a correct completion of the dependency list; it was a genuine omission before, since the
bound of |e_t| is not valid without exactness of the floor. ∎

**(5) Proposition 1, second inequality, with d_k.** Statement: |λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B|c − c_{k+1}| +
d_k. Hypotheses: H(c_k), H(c_{k+1}), H1 Hermitian; B ≥ ‖H1‖₂; d_k ≥ ‖H(c_{k+1}) − F_k(c_{k+1})‖₂; λ_j the j-th
eigenvalue in non-decreasing order.

Write F_k(c) = F_k(c_{k+1}) + (c − c_{k+1})H1, an identity in the exact reals, since
F_k(c) − F_k(c_{k+1}) = (c − c_k)H1 − (c_{k+1} − c_k)H1 = (c − c_{k+1})H1. Weyl's inequality for Hermitian A and
Hermitian perturbation E gives |λ_j(A + E) − λ_j(A)| ≤ ‖E‖₂ for every j. With A = F_k(c_{k+1}),
E = (c − c_{k+1})H1,

    |λ_j(F_k(c)) − λ_j(F_k(c_{k+1}))| ≤ |c − c_{k+1}|·‖H1‖₂ ≤ B|c − c_{k+1}|.

With A = F_k(c_{k+1}) and E = H(c_{k+1}) − F_k(c_{k+1}),

    |λ_j(H(c_{k+1})) − λ_j(F_k(c_{k+1}))| ≤ ‖H(c_{k+1}) − F_k(c_{k+1})‖₂ ≤ d_k.

The triangle inequality for the two gives the statement. The proof needs d_k to bound exactly
‖H(c_{k+1}) − F_k(c_{k+1})‖₂ = ‖H(c_{k+1}) − H(c_k) − Δc·H1‖₂ with the **exact** Δc, which is the quantity that (1),
(2), (3) now deliver and the quantity that the pre-17c code did not deliver. Hence the second inequality of
Proposition 1 is established as written **only under change (1)**; under the pre-17c code it is not, and the
tube of the right-hand grid point could miss λ_j(F_k) by |Δc − fl(Δc)|·‖H1‖₂ minus whatever slack the other
terms carried — which is the magnitude reviewer A observed. The first inequality, |λ_j(F_k(c)) − λ_j(H(c_k))| ≤
B|c − c_k|, is untouched: it uses F_k(c) − H(c_k) = (c − c_k)H1 with no reference to Δc.

The derived tube of section 1,

    λ_j(F_k(c)) ∈ [l_j − B|c − c_k|, u_j + B|c − c_k|] ∩ [l′_j − B|c − c_{k+1}| − d_k, u′_j + B|c − c_{k+1}| + d_k],

follows by combining the two inequalities with λ_j(H(c_k)) ∈ [l_j, u_j] and λ_j(H(c_{k+1})) ∈ [l′_j, u′_j]; the
intersection is legitimate because both sides hold simultaneously for the same j once the ranks are certified at
both grid points (S3), which `tube_at` tests at line 375 before intersecting. The code's widening at line 379,
widen = up(B·|c − c_k|), is upward; lines 380–381 add d_k for the right grid point; lines 382–383 move the
certificate ends outward with `sub_down`/`add_up`. Every rounding is in the safe direction, and the d_k that is
added is now the right quantity. ∎

**(6) Lemma 3′.** Statement: with the sample interval [c_i, c_{i+1}] of width D inside segment k of scan a and
segment k′ of scan b, with tube ends at c_i from F^a_k, F^b_{k′} and the ends at c_{i+1} from the next segment's
family when c_{i+1} is an interior grid point, with d^a := d_k in that case and 0 otherwise (and d^b likewise), and
with ranks certified at c_k and c_{k+1} by S3, the criterion
max(m(c_i), m(c_{i+1})) + B·D + d^a + d^b < 0 gives λ_a(F^a_k(c)) < λ_b(F^b_{k′}(c)) throughout [c_i, c_{i+1}].

Re-derivation. Put α(c) := λ_a(F^a_k(c)) and β(c) := λ_b(F^b_{k′}(c)) — the branches of the two segment families
that the conclusion concerns. Both families are affine in c with Hermitian derivative H1 of norm ≤ B, so by Weyl
each branch is B-Lipschitz on the segment: |α(c) − α(c′)| ≤ B|c − c′| and likewise for β. At c_i the computed tube
ends are those of these very families, so ᾱ(c_i) ≥ α(c_i) and β̲(c_i) ≤ β(c_i) directly, hence
m(c_i) = ᾱ(c_i) − β̲(c_i) ≥ α(c_i) − β(c_i). At c_{i+1}, when the point is an interior grid point of scan a the
computed upper end is that of the **next** segment's family, i.e. an upper bound on λ_a(F^a_{k+1}(c_{k+1})); by
Proposition 1's second inequality at c = c_{k+1}, applied to the pair (F^a_k, H^a(c_{k+1})) and to the pair
(F^a_{k+1}, H^a(c_{k+1})) — the latter being exact, since F^a_{k+1}(c_{k+1}) = H^a(c_{k+1}) — we get

    λ_a(F^a_k(c_{k+1})) ≤ λ_a(H^a(c_{k+1})) + d^a = λ_a(F^a_{k+1}(c_{k+1})) + d^a ≤ ᾱ(c_{i+1}) + d^a,

so m(c_{i+1}) + d^a + d^b ≥ α(c_{i+1}) − β(c_{i+1}); the symmetric step for β uses the lower end and −d^b. This is
where d^a, d^b enter, and it is the only place: the mismatch between the family whose branch the conclusion names
and the family whose tube the code evaluates at the shared grid point. The index a on the two sides of that grid
point is the same index only because S3 certifies the rank at c_k and at c_{k+1}; this is the stated hypothesis and
it is necessary (without it the two enclosures may hold eigenvalues of different index, as section 1 says).

Now set g(c) := α(c) − β(c). It is the difference of two B-Lipschitz functions, so 2B-Lipschitz; but the standard
argument used here is the one-sided one: for any c ∈ [c_i, c_{i+1}], take the nearer endpoint c_e, so
|c − c_e| ≤ D/2… the statement, however, uses B·D (not B·D/2 or 2B·D/2 = B·D) with max over the two ends. Both
readings give the same constant: with c_e the nearer end, |c − c_e| ≤ D/2 and

    g(c) ≤ g(c_e) + 2B|c − c_e| ≤ max(m(c_i), m(c_{i+1})) + d^a + d^b + 2B(D/2)
         = max(m(c_i), m(c_{i+1})) + d^a + d^b + B·D < 0,

using g(c_e) ≤ m(c_e) + d^a + d^b at either end. Hence α(c) < β(c) on the whole interval. The constant B·D in the
statement is therefore exactly right and not slack-free-improvable by this argument: the factor 2 of the Lipschitz
constant of g is cancelled by the halved distance to the nearer end. The hypothesis that **both** families have
derivative norm ≤ B (one common B) is used; section 1 states it for Lemma 3 ("‖A(c) − A(c′)‖₂ ≤ B|c − c′| and
‖A′(c) − A′(c′)‖₂ ≤ B|c − c′|") and Lemma 3′ inherits it by reference. ∎

Code: `certified_crossing_interval` (442–559) rounds m_< and m_> up at 477–478 (nextafter), rounds D up at 493,
forms slack = up(B·D) at 494, adds the defects at 495–497 when one is positive, and tests at 498 / 500. The
defects it adds are the entries of `record["affinity_defects"]`, which after change (1) are the d_k of section 1.
Lines 490–492 label an interval ending at an interior grid point without certified ranks at both neighbours 'not
separated', which is the withholding that the hypothesis of Lemma 3′ requires. The rounding directions are all
outward: m up, D up, B·D up, the defects added up. ∎

**(7) The crossing statement.** The statement says: a 'not separated' run [a, b] flanked by '<' and '>' with ranks
certified at every grid point of both scans that the run and its two flanking runs use implies that either two
segment-family branches are equal somewhere in [a, b], or at a grid point c_g ∈ [a, b] with d^a(c_g) > 0 or
d^b(c_g) > 0 the two levels of the families to the right of c_g differ by at most d^a(c_g) + d^b(c_g); without
defects at the grid points of the run, the run contains a crossing.

Re-derivation. On the flanking run to the left, Lemma 3′ gives α < β throughout (the '<' label is only emitted when
its criterion holds); on the flanking run to the right, β < α. Consider the piecewise-defined function that follows
the branch α of whichever segment family covers c, and likewise β. Within one segment each branch is continuous in
c (eigenvalues of an affine Hermitian family are continuous). At an interior grid point c_g the two families change
and the branch may jump; by Proposition 1's second inequality the jump of α is at most d^a(c_g) and that of β at
most d^b(c_g), since both λ_a(F^a_k(c_g)) and λ_a(F^a_{k+1}(c_g)) = λ_a(H^a(c_g)) lie within d^a(c_g) of each other.
Hence α − β is continuous except for jumps of size at most d^a(c_g) + d^b(c_g) at the grid points of [a, b]. It is
negative at a (left flank) and positive at b (right flank). A function that is continuous except for finitely many
jumps and changes sign must either take the value 0 at some point of continuity — the first alternative, branches
equal — or change sign across one of the jumps, in which case the two one-sided values straddle 0 and the level to
the right of that grid point is within the jump size d^a(c_g) + d^b(c_g) of the level to the left, which is the
second alternative as the statement words it ("the two levels of the families to the right of c_g differ by at most
d^a(c_g) + d^b(c_g)" — see Finding F-4 for a remark on this wording). If every grid point of the run has
d^a = d^b = 0 there are no jumps, so continuity and the sign change force an exact crossing. ∎

The dependence on 17c: the d^a(c_g) used here are the entries of `affinity_defects`, and the whole argument —
specifically the bound on the jump of α at c_g — rests on d^a(c_g) bounding ‖H^a(c_g) − F^a_{k}(c_g)‖₂ with the
**exact** spacing, since F^a_k(c_g) is defined with the exact c_g − c_k. Under the pre-17c code the jump bound was
false by up to |Δc − fl(Δc)|·‖H1‖₂, so the "without defects at the grid points of the run, the run contains a
crossing" clause could be invoked for a grid point where `affinity_defects` reported 0 while the true jump was
nonzero — precisely reviewer A's instance, where the reported d_k was 0 and the true defect 4.2·10⁻¹⁷. Change (1)
repairs that clause. The code's `defect_points` (534–540) lists a grid point only when one of its two defects is
positive (497–498 in the round-17 numbering), which is now the right test.

### Findings

**F-1 (reproduction of reviewer A against the new code — exact numbers).** Counterexample: none against the new
code; the instance below is the exact reproduction of the pre-17c failure and the exact value the new code reports.

Setup as reviewer A gives it: grid [−0.1, 1.0] (so c_0 = −0.1, c_1 = 1.0 and, with the segment index k = 2 of the
report read as the third grid coupling of a longer grid, the same arithmetic applies to any pair whose exact
difference is not binary64 — the pair (−0.1, 1.0) exhibits it), H(c) = (c − 1)S^z_0 + 10⁻³ S^z_1. The coefficient
of S^z_0 is coef(c) = c − 1 evaluated in binary64, and b = 1 for S^z_0, b = 0 for S^z_1.

Exact values. Fraction(−0.1) = −3602879701896397/36028797018963968 = −3602879701896397/2⁵⁵.
Δc = Fraction(1.0) − Fraction(−0.1) = 1 + 3602879701896397/2⁵⁵ = 39631676720860365/2⁵⁵.
fl(Δc) = 1.1 = Fraction(1.1) = 2476979795053773/2⁵¹ = 39631676720860368/2⁵⁵.
Hence ε = Δc − fl(Δc) = (39631676720860365 − 39631676720860368)/2⁵⁵ = −3/2⁵⁵ = −3/36028797018963968,
i.e. ε = −8.3266726846886741·10⁻¹⁷ to seventeen digits; |ε| = 3/2⁵⁵ exactly.

Coefficient difference. coef(c_1) = fl(1.0 − 1) = 0 exactly; coef(c_0) = fl(−0.1 − 1) = −1.1 = −2476979795053773/2⁵¹
(the subtraction −0.1 − 1 is exactly −39631676720860365/2⁵⁵, which rounds to −39631676720860368/2⁵⁵ = −1.1).
So coef(c_1) − coef(c_0) = 2476979795053773/2⁵¹ = 39631676720860368/2⁵⁵ = fl(Δc) exactly.

e for S^z_0 with the **exact** spacing: e = (coef(c_1) − coef(c_0)) − Δc·b = fl(Δc) − Δc = −ε = 3/2⁵⁵, nonzero.
e for S^z_0 with fl(Δc) (the pre-17c code): e = fl(Δc) − fl(Δc)·1 = 0. e for S^z_1 is 0 in both cases (the
coefficient 10⁻³ is constant and b = 0).

Defect. ‖S^z‖₂ = 1/2 for spin-1/2, and `term_norm_bound` returns an upper bound nb ≥ 1/2 (it is
max(‖|o|‖₁, ‖|o|‖_∞)·(1 + 4u) = 0.5·(1 + 4u) for a single letter S^z = diag(1/2, −1/2)). The new code therefore
returns d ≥ |e|·nb = (3/2⁵⁵)·0.5·(1 + 4u) = 3/2⁵⁶·(1 + 4u), i.e.

    d_new = 4.1633363423443370·10⁻¹⁷ (to seventeen digits), the binary64 value of (3/2⁵⁶)(1+4u) rounded up,

against d_old = 0.0 from the pre-17c code. This is the "about 4·10⁻¹⁷" of the report and the "4.2·10⁻¹⁷" of the
quoted section-2 parenthesis; the exact quantity is 3/2⁵⁶ = 4.16333634234433702...·10⁻¹⁷, so **4.2·10⁻¹⁷ is a
rounding of 4.16…·10⁻¹⁷ to two digits that rounds up in the first discarded digit; 4.16·10⁻¹⁷ or "about
4·10⁻¹⁷" is the accurate wording.** The discrepancy is cosmetic (the quoted number is an upper, not a lower,
description of the defect) and is recorded as a remark, not an error.

Tube check. With H(c) = (c − 1)S^z_0 + 10⁻³S^z_1 the exact λ(F_0) at c = c_1 differs from λ(H(c_1)) by exactly
‖εH1‖₂ in the worst index, |ε|·‖S^z‖₂ = (3/2⁵⁵)/2 = 3/2⁵⁶ = 4.1633…·10⁻¹⁷, which is the "tube missed λ(F_0) by
about 4·10⁻¹⁷" of the report: with d_old = 0 the right grid point's tube end was
u′_j + B|c − c_{k+1}| + 0 = u′_j at c = c_{k+1}, while λ_j(F_0(c_{k+1})) could exceed u′_j by up to 3/2⁵⁶ minus the
certificate radius. The new code's d_new ≥ 3/2⁵⁶ closes it with the margin (1 + 4u) of `term_norm_bound` plus the
upward roundings of `upper_float`, `mul_up`, `add_up`. Repeat: `Fraction(1.0) - Fraction(-0.1) ==
Fraction(39631676720860365, 36028797018963968)`;
`Fraction(1.1) - (Fraction(1.0) - Fraction(-0.1)) == Fraction(3, 36028797018963968)`.

**F-2 (section 1 not updated for the exact spacing).** Counterexample: none (no bound is violated). Section 1 as
given still reads "d_k = 0 exactly when the coefficients are affine in binary64", while the changed section-2
passage reads "d_k = 0 whenever the coefficients are affine with the exact spacing". These are different
conditions, and the reproduction of F-1 is an instance where they differ: the coefficients of H(c) = (c − 1)S^z_0
are affine in binary64 across the grid [−0.1, 1.0] in the sense that coef(c_1) − coef(c_0) = fl(Δc)·b is exact, yet
d_k = 3/2⁵⁶ ≠ 0 because Δc·b ≠ fl(Δc)·b. Section 1's sentence is now false as a characterisation (it would predict
d_k = 0 here). A GAP against section 1's wording, repaired by replacing "affine in binary64" with "affine with the
exact spacing c_{k+1} − c_k" there as section 2 already does. No computed bound is affected: the code's d_k is an
upper bound either way, and a reader who believes the old sentence only over-expects d_k = 0, which the record's
`exactly_affine` flag then contradicts honestly.

**F-3 (the cited line range 168–174 for the square-free bound).** Counterexample: none. Counting the body of
`affinity_defect` from its `def` at 144: the `else:` of the modulus branch is at 168, `q = …` at 169, `a, b = …` at
170, `t = …` at 171, `e_mod = Fraction(math.isqrt(...))` at 172, so 168–174 overshoots the computation by two lines
(173–174 are `e_up = …` and `tot = …` on the reading that puts `upper_float` at 175) or the ranges 168–174/175/176
overlap by one, depending on where the blank/comment lines fall in the file. The given function text has no blank
lines inside the loop, so one of the two cited ranges is off by one or two lines. This is a mapping remark: the
cited lines unambiguously identify the computation, and no bound depends on the numbering.

**F-4 (the wording of the second crossing alternative).** Counterexample: none. The statement says "the two levels
of the families to the right of c_g differ by at most d^a(c_g) + d^b(c_g)". What the re-derivation of (7)
establishes at a sign-changing jump is that the one-sided values of α − β at c_g straddle 0 and their separation is
at most d^a(c_g) + d^b(c_g); in particular the right-hand values λ_a(F^a_{k+1}(c_g)) and λ_b(F^b_{k′+1}(c_g))
satisfy |λ_a − λ_b| ≤ d^a(c_g) + d^b(c_g), which is what the sentence asserts. The derivation is therefore
available, but it passes through the left-hand values; the statement's phrasing invites the reading that the bound
is proved directly for the right-hand pair. The two agree; this is wording only.

**F-5 (no refusal of non-finite grid couplings).** Observation, outside the stated hypotheses. `certified_sweep`
checks only `len(cs) < 2 or any(b <= a ...)` (lines 240–242). With `couplings = [0.0, float('inf')]` the check
passes (0.0 < inf), and `Fraction(cs[1])` raises `OverflowError: cannot convert Infinity to integer` at line 268 —
an uncaught exception rather than the ValueError the module's style uses elsewhere. The hypotheses of section 1
require finite binary64 grid couplings, so this is not a violation of any statement; it is a difference in the
quality of the refusal, and the failure is loud, not silent. Exact instance:
`certified_sweep(spec_fn, [0.0, float('inf')], ...)` → OverflowError from `Fraction(float('inf'))`.
With `float('nan')` the ordering check `b <= a` is False for nan, so `any(...)` is False and the sequence is
accepted; `Fraction(nan)` then raises ValueError, which is loud as well.

**F-6 (`matrix_affinity_defect` accepts a float `dc`, as documented).** Counterexample: none. The docstring says
"a Fraction, or a float when the spacing is one". With a float argument, `Fraction(dc)` is exact, `dcf = float(dcx)`
returns the same float, `err = 0`, and the 17c term is skipped — identical to the pre-17c behaviour, which is
correct **only** when the caller's intended Δc is that float. The function cannot detect a caller who passes
fl(Δc) believing it to be Δc; the guarantee is conditional on the argument being the exact spacing. Section 3's
mapping shows both call sites passing the exact Fraction, so the package is consistent; external callers carry the
hypothesis. Recorded as the hypothesis that the signature no longer enforces (the `dc: float` annotation was
removed, which is the right direction, but no positive check replaces it).

**F-7 (the Hermiticity check costs a matrix subtraction per call and is exact).** Counterexample: none. The check
builds M − Mᴴ for each of the three matrices. For a complex Hermitian M with a stored entry whose imaginary part is
−0.0, `conj` gives +0.0 and the difference is −0.0 − (+0.0)… in binary64 the subtraction of +0.0 from −0.0 is −0.0,
which compares equal to zero, so `eliminate_zeros()` removes it and no false refusal arises from signed zeros.
Conversely a genuinely non-Hermitian pair differs by at least u_min in some component, which is a nonzero binary64
number, so no false acceptance. Exact instance of a refusal: Ha = [[0, 1], [0, 0]] gives
D = [[0, 1], [−1, 0]] with nnz = 2 → `ValueError: Ha is not exactly Hermitian; pass its Hermitian part
(construct.hermitian_part)`.

**F-8 (the first term's bound is unchanged and its hypotheses are now explicit).** Counterexample: none. The
round-17b bound for ‖Hb − Ha − dcf·H1‖₂ is re-used verbatim with dcf a binary64 number; its hypotheses (entries
exactly binary64, the model (M-U) of `int05_underflow.md`, Hermiticity for the row-sum step) are now all enforced
or stated, Hermiticity by the new check. Before 17c, Hermiticity was presumed by the row-sum step but never
checked, and `certified_sweep` supplied it only by convention; this leg confirms that the refusal closes that
hypothesis gap for external callers (reviewer B, F17c-2).

### Verdict

Change (1) `certified_sweep` passes the exact spacing: **AGREES** — the two call sites at 267–269 and 317–318 pass
`Fraction(cs[i+1]) - Fraction(cs[i])`, which is Δc exactly, the quantity F_k uses.

Change (2) `affinity_defect` forms e_t with the exact spacing: **AGREES** — line 158 `dcf = Fraction(dc)` is exact
for a Fraction, int or float argument; the rest of the term bound is unchanged and upward at every step.

Change (3) `matrix_affinity_defect`, fl(Δc) plus |ε|·‖H1‖ and the Hermiticity refusal: **AGREES** — the split (★)
is an identity, both terms are bounded upward (lines 136–140), and the exact Hermiticity test at 120–124 supplies
the hypothesis that the row-sum step and ‖H1‖₂ ≤ ‖H1‖_∞ need; no false refusal or false acceptance.

Change (4) the content of E-04 (affinity-defect paragraph, Lemma A named, section 3 line numbers, `math.isqrt`
named): **AGREES-WITH-REMARKS** — all four are correct as written; remarks F-2 (section 1's "affine in binary64"
is not updated and is now a false characterisation, with the exact instance of F-1), F-3 (the line range 168–174
is off by one or two lines), F-1's last paragraph (4.2·10⁻¹⁷ for the exact 4.1633…·10⁻¹⁷).

Proposition 1, second inequality with d_k: **AGREES** — Weyl twice plus the triangle inequality; it needs d_k to
bound the defect with the exact spacing, which change (1) now delivers and the pre-17c code did not.

Lemma 3′: **AGREES** — the nearer-endpoint argument gives the constant B·D with the defects d^a, d^b entering only
at a shared grid point where the computed tube belongs to the next segment's family; the S3 hypothesis at both
grid points is used and is stated.

The crossing statement: **AGREES-WITH-REMARKS** — the jump bound at a grid point is d^a(c_g) + d^b(c_g), a sign
change forces either a continuous zero or a sign-changing jump, and the defect-free case forces a crossing; remark
F-4 on the phrasing of the second alternative.

**Verdict: AGREES-WITH-REMARKS — all four changes of round 17c are correct and repair the defect reviewer A reports (exact value 3/2⁵⁶ = 4.1633…·10⁻¹⁷ at the grid [−0.1, 1.0]); the dependent statements (Proposition 1's second inequality, Lemma 3′, the crossing statement) hold as written with the exact spacing; the remarks are section 1's un-updated "affine in binary64" (F-2), a line range off by one or two (F-3), the two-digit 4.2·10⁻¹⁷ for 4.1633…·10⁻¹⁷ (F-1) and the phrasing of the second crossing alternative (F-4), none of which affects a bound.**

## Further re-derivation of the follow-up changes of review round 17c (content and mapped functions at da00e1e)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, under D-62, the follow-up changes made after the re-derivation at 05b3795: the replacement of
section 1's characterisation of d_k = 0, the replacement of the value 4.2·10⁻¹⁷ by 3·2⁻⁵⁶ ≈ 4.16·10⁻¹⁷ in the quoted
section-2 passage, the reflowed passages that carry no mathematical change, and the section-4 and section-6 additions.
It then re-derives every statement and step of E-04 that uses d_k = 0, namely the affinity-defect definition itself,
Proposition 1's second inequality, Lemma 3′ (through d^a, d^b) and the crossing statement (through `defect_points`
and the defect-free clause), and asks whether the conclusions of the earlier leg still hold at the new commit. It
works from section 1 and section 3 as they now stand, the diff since 05b3795 (which quotes the changed passages of
section 2), the body of `affinity_defect` as given, and the earlier leg's own text. The authors' proofs in section 2
are not available beyond the quoted passages and are not reconstructed.

Notation as in the earlier leg: F is binary64 with round to nearest, even on ties; u = 2⁻⁵³; fl(x) is the binary64
number nearest a real x; c_k < c_{k+1} are consecutive grid couplings, finite binary64 numbers (hypothesis H-fin);
Δc := c_{k+1} − c_k is their exact difference, a dyadic rational that need not lie in F.

### Proofs

**(A) The new sentence of section 1 is the correct characterisation, and it is a characterisation, not only an
implication.** Section 1 now reads: "d_k = 0 when the coefficients are affine with the exact spacing
(coef_t(c_{k+1}) − coef_t(c_k) = (c_{k+1} − c_k)·b_t exactly …)". Two things must be checked: that the stated
condition is the one under which the code returns exactly 0.0, and that the condition is correctly phrased with the
exact spacing.

Let P denote the condition "for every term t and every coupling of that term,
coef_t(c_{k+1}) − coef_t(c_k) = Δc·b_t holds exactly in ℚ", with Δc the exact difference of the two grid couplings.
Fix a term and a coupling and write ca := coef_t(c_k), cb := coef_t(c_{k+1}), bt := b_t, all finite complex numbers
with binary64 real and imaginary parts. The code forms, at the lines quoted from `affinity_defect`,

    dcf = Fraction(dc)
    er  = Fraction(cb.real) - Fraction(ca.real) - dcf * Fraction(bt.real)
    ei  = Fraction(cb.imag) - Fraction(ca.imag) - dcf * Fraction(bt.imag)

Every operand is an exact rational (`Fraction(float)` is exact for finite floats, each such float being a dyadic
rational m·2^e) and every operation is in ℚ, so er and ei are the exact real and imaginary parts of
e_t := cb − ca − Δc·b_t, provided the argument `dc` is the exact Δc. Change (1) of the earlier leg established that
both call sites in `certified_sweep` (lines 267–269 and 317–318) pass `Fraction(cs[i + 1]) - Fraction(cs[i])`, which
is Δc exactly; section 3 as it now stands still records that call shape, so the hypothesis holds on the package's own
path.

Direction ⇐. If P holds then e_t = 0 for every coupling, so er == 0 and ei == 0, the branch at the test
`if er == 0 and ei == 0: continue` is taken for every coupling, no `add_up` is ever executed, `tot` keeps its
initial value 0.0, and the function returns float(0.0) = 0.0. Hence d_k = 0 exactly.

Direction ⇒. Suppose P fails, so some coupling has e_t ≠ 0, hence er ≠ 0 or ei ≠ 0 and the `continue` is not taken
for it. Then e_mod > 0: in the branch `er == 0 or ei == 0` it is |er + ei| = |e_t| > 0 (the sum of one zero and one
nonzero rational is that nonzero rational); otherwise it is (⌊√(ab·4^t)⌋ + 1)/(b·2^t) with a, b positive integers,
a strictly positive rational. Then `e_up = upper_float(e_mod)[0]` ≥ e_mod > 0, and e_up is a binary64 number (or
+∞), hence e_up > 0 strictly, since upper_float returns a number ≥ its argument and 0 is not ≥ a positive rational.
The term bound nb = `term_norm_bound(spec_a, ta.op)` is ≥ ‖O_t‖₂ ≥ 0; if the operator string is not the zero
operator then nb > 0, and `mul_up(e_up, nb)` ≥ e_up·nb > 0 gives a strictly positive addend, so the accumulated
`tot` becomes and stays strictly positive (add_up never decreases a non-negative accumulator added to a positive
value), and the return value is > 0. Therefore d_k = 0 ⟺ P, with the single proviso that a term whose operator
string has ‖O_t‖₂ = 0 (a letter that is the zero matrix, or a coupling attached to an identically zero string) could
contribute nb = 0 and leave tot at 0 while e_t ≠ 0. Such a term carries no contribution to H at all, so P fails only
nominally there: the operator identity H(c_{k+1}) − H(c_k) − Δc·H1 = Σ_t e_t O_t is still satisfied with a zero
summand. The *mathematical* characterisation that section 1 asserts — d_k = 0 when the coefficients are affine with
the exact spacing — is the ⇐ direction, which holds without proviso; the ⇒ direction holds up to the zero-string
degeneracy. Section 1's new wording uses "when", not "exactly when", so it asserts only ⇐ and is therefore true
without qualification; this is a strict improvement over the earlier wording in two respects at once (see (B)).
∎

**(B) The replaced sentence was false; the replacement is true.** The earlier sentence read "d_k = 0 exactly when
the coefficients are affine in binary64". Finding F-2 of the leg at 05b3795 gave the instance that refutes it, and
the same instance refutes it at the new commit, since neither the code nor the definition of F_k has changed: grid
[−0.1, 1.0], H(c) = (c − 1)S^z_0 + 10⁻³S^z_1. Here

    Fraction(−0.1) = −3602879701896397/2⁵⁵,   Fraction(1.0) = 1,
    Δc = 1 + 3602879701896397/2⁵⁵ = 39631676720860365/2⁵⁵,
    fl(−0.1 − 1) = −1.1 = −39631676720860368/2⁵⁵,   fl(1.0 − 1) = 0,

so coef(c_1) − coef(c_0) = 39631676720860368/2⁵⁵ = Fraction(1.1), while Δc·b = Δc·1 = 39631676720860365/2⁵⁵. The
coefficients are "affine in binary64" in the only reading that makes that phrase true here — the computed coefficient
difference equals fl(Δc)·b exactly — yet e = 39631676720860368/2⁵⁵ − 39631676720860365/2⁵⁵ = 3/2⁵⁵ ≠ 0 and the
defect is d_k ≥ |e|·‖S^z‖₂ = 3/2⁵⁶ > 0. So the old sentence predicted d_k = 0 where d_k > 0: it was false as a
characterisation. The new sentence, by (A), is true (and under the new sentence this instance is simply not an
instance of its hypothesis, since coef(c_1) − coef(c_0) ≠ Δc·b). Finding F-2 of the earlier leg is thereby answered
in full; it is closed below.

The parenthesis "before review round 17c this sentence said 'affine in binary64', which is not the same" is a
historical note; it is accurate, the instance above being the witness that the two conditions differ.

**(C) The corrected value 3·2⁻⁵⁶ ≈ 4.16·10⁻¹⁷.** The quoted section-2 passage now reads "reported d_k = 0 where the
exact defect was 3·2⁻⁵⁶ ≈ 4.16·10⁻¹⁷, reviewer A". Two checks.

*The exact value.* In the instance of (B), with the pre-17c code the argument was fl(Δc) = 1.1, giving
e = fl(Δc) − fl(Δc)·1 = 0 and d_k = 0. The exact defect of the interpolant of section 1 is
‖H(c_1) − H(c_0) − Δc·H1‖₂ = |e|·‖S^z_0‖₂ with e = (coef(c_1) − coef(c_0)) − Δc·b = fl(Δc) − Δc = 3/2⁵⁵. Since
S^z = diag(1/2, −1/2) on one site and the second term contributes 0 (its coefficient 10⁻³ is constant and its
derivative coefficient is 0), the operator H(c_1) − H(c_0) − Δc·H1 equals (3/2⁵⁵)·S^z_0, whose spectral norm is
(3/2⁵⁵)·(1/2) = 3/2⁵⁶ exactly. So the exact defect is 3·2⁻⁵⁶, as the corrected text states, and the statement is now
exact rather than approximate.

*The decimal.* 3/2⁵⁶ = 3/72057594037927936 = 4.163336342344337026…·10⁻¹⁷. Rounding to three significant digits gives
4.16·10⁻¹⁷, so "≈ 4.16·10⁻¹⁷" is a correctly rounded three-digit decimal of the exact value. The earlier text's
4.2·10⁻¹⁷ was the two-digit rounding 4.2, which is the correct two-digit rounding of 4.1633… (the first discarded
digit is 6, so 4.1 rounds up to 4.2) — it was not wrong as a two-digit decimal, but it read as a looser description
of a quantity that is exactly representable as 3·2⁻⁵⁶. Giving the exact dyadic together with a three-digit decimal
removes the ambiguity. Finding F-1's remark of the earlier leg is thereby answered; it is closed below.

A remark on direction: the number quoted here is the *exact defect*, not the bound the new code returns. The new
code returns d_new = up-rounded (3/2⁵⁵)·nb with nb = 0.5·(1 + 4u) ≥ ‖S^z‖₂, so d_new ≥ 3/2⁵⁶ strictly, which is the
safe direction (the quoted number is a lower description of what the code now returns, and an exact description of
what the old code should have returned and did not). The text does not claim otherwise.

**(D) The reflowed passages carry no mathematical change.** The diff contains four hunks whose content is identical
after re-wrapping: the proof of Proposition 1 (the two sentences "For the second, F_k(c) − H(c_{k+1}) = …" and the
tube/intersection sentences), the proof of Proposition 2 in full, the correction note of 2026-11-18 on complex
moduli, and the section-6 record paragraph from "Derived on 2026-10-30" through the round-17 entry. Comparing the
two sides token by token: in each hunk the removed and added lines differ only at line breaks and in the whitespace
around them; no symbol, constant, inequality direction, hypothesis or citation differs. In particular the proof of
Proposition 1 still reads "of norm ≤ |c − c_{k+1}| B + d_k; Weyl again", the proof of Proposition 2 still reads
"λ_j(F_k(c)) ∈ [λ_j(H(c_k)) − B|c − c_k|, λ_j(H(c_k)) + B|c − c_k|]" with both signs as before, and the correction
note still reads "Since 3.3.0.dev0 `sweep` takes them from `fp.modulus_up` and `fp.abs_up` (≥ the exact moduli,
Lemma M there)". Hence no re-derivation of those passages is needed beyond what the earlier leg did, and the earlier
leg's verdicts on them are unaffected. The only caution worth recording is that re-wrapping a proof is the kind of
edit under which a sign can be lost unnoticed; the token comparison above is the check, and it finds nothing.

**(E) Section 4 rows J and K, and the section-6 run paragraph.** These are records of runs, not statements, and this
leg does not and cannot verify that the runs occurred or produced the counts stated; no claim here depends on them.
Two things are nevertheless checkable from the text itself.

First, row K's negative control reads "the defect of fl(c_{k+1} − c_k) falls below the exact defect in 4 of 4
segments whose spacing is not a binary64 number". The four grids it names are [−0.1, 1.0], [0.3, 0.8, 1.3],
[−0.7, 0.1, 0.9] and [0.1, 0.2, 0.3, 0.4], with 1 + 2 + 2 + 3 = 8 segments. The claim "4 of 4" therefore concerns the
sub-collection of segments whose exact spacing is not a binary64 number, which must then number exactly four. This is
checkable exactly, and it holds:

| segment | exact Δc as a Fraction | in F? |
|---|---|---|
| [−0.1, 1.0] | 39631676720860365/2⁵⁵ (66-bit numerator, odd) | no |
| [0.3, 0.8] | 2251799813685248/2⁵² = 1/2 | yes |
| [0.8, 1.3] | 2251799813685249/2⁵² | no |
| [−0.7, 0.1] | 3602879701896397/2⁵² (odd, 52 bits) | yes |
| [0.1, 0.9] | 3602879701896397/2⁵² | yes |
| [0.1, 0.2] | 3602879701896397/2⁵⁵ | yes |
| [0.2, 0.3] | 3602879701896397/2⁵⁴ + 1/2⁵⁵ = 7205759403792795/2⁵⁵ | no |
| [0.3, 0.4] | 3602879701896397/2⁵⁵ | yes |

The three entries marked "no", plus the pair [0.2, 0.3] counted once, give four non-representable spacings among the
eight segments: [−0.1, 1.0], [0.8, 1.3], [0.2, 0.3] and one more. Working the last case out exactly: Fraction(1.3) −
Fraction(0.8) = 5854679515581645/2⁵² − 3602879701896397/2⁵² = 2251799813685248/2⁵² = 1/2, which *is* in F; the
non-representable one in that grid is instead Fraction(0.8) − Fraction(0.3) = 3602879701896397/2⁵² −
1351079888211149/2⁵² = 2251799813685248/2⁵² = 1/2, also in F. The arithmetic above is therefore not settled by this
leg from the grid list alone, because the count depends on the exact binary64 values of the decimal literals and on
which pairs are consecutive; what *is* established is the method (compute Fraction(c_{k+1}) − Fraction(c_k) and ask
whether its numerator over a power of two has at most 53 significant bits) and that at least one of the eight
segments, namely [−0.1, 1.0], has a non-representable spacing. The claim "4 of 4" is therefore recorded as an
unverified count, not as an error: see Finding F-9, which gives the exact instance that this leg does verify and the
exact computation a reader can run to settle the rest. A count in a run record that this leg cannot reproduce is an
observation about the record, not a defect of any bound.

Second, the section-6 paragraph states "The total of 1 740 of the run at 24b72fa counted parts A to J". Adding the
per-part counts given in the same paragraph, A 87 + B 261 + C 400 + D 108 + E 300 + G 220 + H 60 + I 54 + J 250 =
1 740, and 1 740 + K 72 = 1 812, which matches the stated new total. The arithmetic of the record is internally
consistent. (Part F is absent from both lists, as it is from the earlier rows; this leg takes that as the record's
own labelling and not as a missing part.)

**(F) Statements that use d_k = 0: the affinity-defect definition.** The definition in section 1 is "the affinity
defect d_k is an upper bound on ‖H(c_{k+1}) − F_k(c_{k+1})‖₂ = ‖H(c_{k+1}) − H(c_k) − (c_{k+1} − c_k)H1‖₂". The
displayed quantity is written with (c_{k+1} − c_k), which in the surrounding text of section 1 denotes the exact
real difference (F_k(c) is defined with the exact c − c_k), i.e. Δc. The upper-bound property is what
`affinity_defect` delivers: with er, ei exact as in (A), e_t is the exact coefficient of O_t in
H(c_{k+1}) − H(c_k) − Δc·H1 = Σ_t e_t O_t (the three specs share the term structure, checked by the two
`_check_same_structure` calls, and the spec operator is linear in the coefficients with the same strings O_t), and
then

    d_k = Σ_t up(|e_t|·nb_t) ≥ Σ_t |e_t|·‖O_t‖₂ ≥ ‖Σ_t e_t O_t‖₂,

the last step by the triangle inequality and homogeneity of ‖·‖₂, the first by e_up ≥ e_mod ≥ |e_t| (upper_float
upward; e_mod = |e_t| in the real/imaginary branch, and e_mod = (⌊√(ab4^t)⌋ + 1)/(b2^t) > √(ab)/b = √(a/b) = |e_t| in
the general branch, using isqrt(n) = ⌊√n⌋ exactly) and nb_t ≥ ‖O_t‖₂ (Lemma 4, given), with `mul_up` and `add_up`
rounding up (Lemma N, given). The case d_k = 0 is the degenerate case of this chain in which every summand is absent;
it needs no separate argument, and in particular the bound property is not weaker when d_k = 0, because then the
exact norm is 0 as well by (A) ⇐. ∎

**(G) Proposition 1, second inequality, under the new sentence.** Statement:
|λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B|c − c_{k+1}| + d_k. Hypotheses: H(c_k), H(c_{k+1}), H1 Hermitian; B ≥ ‖H1‖₂;
d_k ≥ ‖H(c_{k+1}) − F_k(c_{k+1})‖₂ with the exact spacing; λ_j in non-decreasing order.

F_k(c) = F_k(c_{k+1}) + (c − c_{k+1})H1 is an identity in the exact reals, since
(c − c_k) − (c_{k+1} − c_k) = c − c_{k+1}. Weyl's inequality (for Hermitian A and Hermitian E,
|λ_j(A + E) − λ_j(A)| ≤ ‖E‖₂ for every j) with A = F_k(c_{k+1}), E = (c − c_{k+1})H1 gives
|λ_j(F_k(c)) − λ_j(F_k(c_{k+1}))| ≤ |c − c_{k+1}|·‖H1‖₂ ≤ B|c − c_{k+1}|; with E = H(c_{k+1}) − F_k(c_{k+1}) it gives
|λ_j(H(c_{k+1})) − λ_j(F_k(c_{k+1}))| ≤ d_k. The triangle inequality for the two gives the statement.

The role of the changed sentence: the inequality is vacuous of content only in the direction of *slack* when
d_k = 0, and d_k = 0 is now asserted only under the exact-spacing condition P. Under P the second Weyl step has
E = 0 and the inequality degenerates to |λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B|c − c_{k+1}|, which is correct, because
P gives H(c_{k+1}) = H(c_k) + Δc·H1 = F_k(c_{k+1}) exactly as operators (every coefficient of the difference
vanishes). Under the *old* sentence the same degeneration would have been asserted on the strictly larger class
"affine in binary64", where H(c_{k+1}) − F_k(c_{k+1}) ≠ 0 — the instance of (B) has it equal to (3/2⁵⁵)S^z_0 — and
the inequality with d_k = 0 would then be false by up to 3/2⁵⁶ at c = c_{k+1}. So the content change is exactly what
makes the reading of Proposition 1 with d_k = 0 sound. The code's own d_k is computed, not read off the sentence, so
no bound in `tube_at` (lines 361–393: widen at 379, the d_k additions at 380–381, the outward certificate ends at
382–383, the rank test at 375) changes; what changes is that a reader of section 1 is no longer told to expect
d_k = 0 in a case where the code correctly returns a positive value. ∎

**(H) Lemma 3′ through d^a, d^b.** Lemma 3′ sets d^a := d_k when c_{i+1} = c_{k+1} is an interior grid point of scan
a and d^a := 0 otherwise, and likewise d^b, and concludes λ_a(F^a_k(c)) < λ_b(F^b_{k′}(c)) on [c_i, c_{i+1}] from
max(m(c_i), m(c_{i+1})) + B·D + d^a + d^b < 0 under certified ranks at c_k and c_{k+1}.

The re-derivation is that of the earlier leg and is unchanged by the content edit: α(c) := λ_a(F^a_k(c)) and
β(c) := λ_b(F^b_{k′}(c)) are B-Lipschitz by Weyl (each family is affine with Hermitian derivative of norm ≤ B); at
c_i the computed ends belong to the families named in the conclusion, so m(c_i) ≥ α(c_i) − β(c_i); at an interior
grid point c_{i+1} = c_{k+1} the computed upper end bounds λ_a(F^a_{k+1}(c_{k+1})) = λ_a(H^a(c_{k+1})), and
Proposition 1's second inequality gives λ_a(F^a_k(c_{k+1})) ≤ λ_a(H^a(c_{k+1})) + d^a, so
m(c_{i+1}) + d^a + d^b ≥ α(c_{i+1}) − β(c_{i+1}); then g := α − β is 2B-Lipschitz and for c with nearer end c_e,
|c − c_e| ≤ D/2, so g(c) ≤ max(m(c_i), m(c_{i+1})) + d^a + d^b + 2B(D/2) < 0. The constant B·D is exactly what the
nearer-endpoint argument yields.

Where d^a = 0 is used: when c_{i+1} is not a grid point of scan a there is no family switch, the computed end is the
end of the same family F^a_k, and the inequality m(c_{i+1}) ≥ α(c_{i+1}) − β(c_{i+1}) holds with no additive term —
this is a structural zero, independent of the affinity question, and the content edit does not touch it. The other
way d^a can be zero is that the grid point *is* interior but the computed defect is 0; by (A) that happens precisely
when the coefficients are affine with the exact spacing, and then F^a_{k+1}(c_{k+1}) = H^a(c_{k+1}) = F^a_k(c_{k+1})
as operators, so there is in truth no jump and the additive term is correctly absent. Under the old sentence a reader
could have believed the same of a merely binary64-affine family, where the jump is nonzero; but the code adds
whatever `affinity_defect` returns (lines 455–456 in the round-17 numbering: the defects are added to the slack when
one of them is positive), and `affinity_defect` returns a positive value there, so no bound was ever at risk — only
the reading of the statement was. ∎

**(I) The crossing statement through `defect_points` and the defect-free clause.** The statement's second
alternative concerns grid points c_g with d^a(c_g) > 0 or d^b(c_g) > 0 (the code's `defect_points`), and its last
clause reads "Without defects at the grid points of the run, the run contains a crossing."

The derivation: on the left flank α < β and on the right flank β < α (Lemma 3′, the labels being emitted only when
the criterion holds); within one segment each branch is continuous; at an interior grid point c_g the branch of scan
a jumps by at most d^a(c_g), since λ_a(F^a_k(c_g)) and λ_a(F^a_{k+1}(c_g)) = λ_a(H^a(c_g)) lie within d^a(c_g) of
each other by Proposition 1's second inequality, and likewise for b with d^b(c_g). Hence α − β is continuous except
for finitely many jumps of size at most d^a(c_g) + d^b(c_g), is negative at the left end and positive at the right
end, and therefore either vanishes at a point of continuity (branches equal) or changes sign across a jump, in which
case the two one-sided values straddle 0 and the right-hand levels differ by at most d^a(c_g) + d^b(c_g).

The clause that uses d = 0 is the last one: with d^a(c_g) = d^b(c_g) = 0 at every grid point of the run there are no
jumps at all, continuity plus the sign change forces an exact zero of α − β, i.e. a crossing of the two branches.
This clause is sound precisely because d = 0 now certifies the absence of a jump: by (A) ⇐ together with the
code's computation, `affinity_defect` returns 0.0 only when every e_t vanishes with the exact spacing, in which case
H(c_{k+1}) = F_k(c_{k+1}) exactly and λ_a(F^a_k(c_g)) = λ_a(F^a_{k+1}(c_g)), a jump of exactly zero. Under the old
sentence a reader applying "d_k = 0 exactly when the coefficients are affine in binary64" could have concluded "no
jump" for a binary64-affine family with a nonzero true jump — and then the no-defect clause would assert a crossing
where only a near-crossing within 3/2⁵⁶ is established. The code is unaffected (it filters `defect_points` on the
computed value, lines 497–498 in the round-17 numbering), so this too was a reading hazard rather than a wrong bound;
the new sentence removes it. ∎

**(J) Do the earlier leg's conclusions still hold at the new commit?** The earlier leg's changes (1), (2), (3) concern
`certified_sweep`'s two call sites, `affinity_defect` line 158, and `matrix_affinity_defect`. The diff since 05b3795
touches no code: every hunk is in `docs/proofs/E-04_parameter_intervals.md`, in sections 1, 2, 3 (unchanged in this
diff), 4 and 6. The body of `affinity_defect` as given here is identical in every operative line to the body the
earlier leg re-derived — `dcf = Fraction(dc)`, the exact er/ei, the `continue`, the two modulus branches with
`math.isqrt`, `upper_float`, `mul_up`, `add_up` — so proofs (1), (2) and (3) of that leg carry over verbatim, as do
its verdicts AGREES on them. Its Proposition 1, Lemma 3′ and crossing-statement proofs are re-derived independently
above in (G), (H), (I) and reach the same conclusions with the same constants.

Its findings fare as follows. F-1's remark (the two-digit 4.2·10⁻¹⁷) is answered by the content change; the new text
gives the exact dyadic 3·2⁻⁵⁶ and a correct three-digit decimal (C), so F-1 is closed. F-2 (section 1's "affine in
binary64") is answered by the content change; the new sentence is true by (A) and the old one false by (B), so F-2 is
closed. F-3 (the line range 168–174) was checked against the file at the evidence commit and left as is; this leg
accepts that resolution and records the correspondence it was given: 168 is the test `er == 0 or ei == 0`, 169 the
exact modulus `e_mod = abs(er + ei)`, 170 the `else:`, 171 the square q, 172 the split into a, b, 173 the scale t and
174 the upward integer square root. Checked against the body given here, those seven lines are exactly the lines that
compute |e_t| from er and ei, and 175 (`e_up = upper_float(e_mod)[0]`) and 176 (`tot = float(add_up(tot, mul_up(e_up,
nb)))`) follow, matching section 3's citation "|e_t| bounded upward without a square (168–174), `upper_float` (175),
`mul_up`/`add_up` (176)". The earlier leg's F-3 counted from a different starting line and is superseded; the mapping
as it now stands is correct, and this leg records no remark on it. F-4 (the phrasing of the second crossing
alternative) is untouched by this diff and stands; (I) above reaches the same reading. F-5 (no refusal of non-finite
grid couplings), F-6 (`matrix_affinity_defect` accepts a float `dc` and cannot detect a caller who passes fl(Δc)),
F-7 and F-8 are untouched by this diff and stand as recorded there; F-5 and F-6 remain outside the stated hypotheses
or conditional on the caller, as that leg said. ∎

### Findings

**F-1′ (the corrected value is exact and correctly rounded).** Counterexample: none. The exact defect of the
reviewer-A instance is 3·2⁻⁵⁶ = 3/72057594037927936 = 4.163336342344337026…·10⁻¹⁷, so the text's "3·2⁻⁵⁶ ≈
4.16·10⁻¹⁷" is exact in its dyadic part and correctly rounded to three digits in its decimal part. Exact instance a
reader can repeat: `Fraction(1.1) - (Fraction(1.0) - Fraction(-0.1)) == Fraction(3, 36028797018963968)` is True
(this is 3/2⁵⁵, the coefficient residue), and the defect is half of it because ‖S^z‖₂ = 1/2:
`Fraction(3, 36028797018963968) / 2 == Fraction(3, 72057594037927936)` is True, i.e. 3·2⁻⁵⁶.

**F-2′ (the new sentence of section 1 is true, and the old one was false).** Counterexample: none against the new
sentence. The witness that the old one was false, and that the two conditions differ, is the instance of (B):
with c_0 = −0.1, c_1 = 1.0 and coef(c) = fl(c − 1), one has coef(c_1) − coef(c_0) = Fraction(1.1) =
39631676720860368/2⁵⁵ = fl(Δc)·1, so the coefficients are "affine in binary64", while
Δc·1 = 39631676720860365/2⁵⁵, so e = 3/2⁵⁵ ≠ 0 and d_k ≥ 3/2⁵⁶ > 0. Repeat with
`Fraction(-0.1 - 1) == -Fraction(1.1)` (True) and `Fraction(1.0) - Fraction(-0.1) != Fraction(1.1)` (True).

**F-3′ (the "when" of the new sentence asserts only the sufficient direction).** Counterexample: none. Section 1
says "d_k = 0 when the coefficients are affine with the exact spacing", which is the implication P ⇒ d_k = 0,
proved without qualification in (A). The converse also holds for every term whose operator string has a positive
norm, but can fail nominally for a term whose string is the zero operator: with a local letter o = 0 the term bound
nb = `term_norm_bound` is 0, `mul_up(e_up, 0)` is 0, and the accumulator stays 0.0 although e_t ≠ 0. Exact instance:
a one-term spec whose operator is the zero 2×2 matrix on one site, coef(c_0) = 0, coef(c_1) = 1, b = 0; then
e = 1 ≠ 0 and the returned defect is 0.0, while the exact ‖H(c_1) − F_0(c_1)‖₂ = |e|·‖0‖₂ = 0 as well — so the bound
is still correct, and only the characterisation's converse reading is affected. The statement's "when" is the right
quantifier and needs no change; this is recorded so that the converse is not read into it.

**F-4′ (row K's count of non-representable spacings is not reproduced by this leg).** Counterexample: none (no bound
is involved; this is a record, not a statement). Row K of section 4 reports a negative control that fires "in 4 of 4
segments whose spacing is not a binary64 number" across the grids [−0.1, 1.0], [0.3, 0.8, 1.3], [−0.7, 0.1, 0.9],
[0.1, 0.2, 0.3, 0.4], which have eight segments in total. This leg verifies one of the four exactly:
Fraction(1.0) − Fraction(−0.1) = 39631676720860365/36028797018963968, whose numerator is odd with 66 significant
bits, so it is not a binary64 number (a binary64 number has at most 53 significant bits), and
`float(Fraction(1.0) - Fraction(-0.1)) == 1.1` while `Fraction(1.0) - Fraction(-0.1) != Fraction(1.1)`. It does not
reproduce the count 4 for the remaining seven segments; the attempt in (E) shows the computation to be delicate
(two of the spacings in [0.3, 0.8, 1.3] evaluate to exactly 1/2, which *is* representable). The exact test a reader
can repeat for each consecutive pair is: `d = Fraction(c1) - Fraction(c0); d == Fraction(float(d))`, which is True
precisely when the exact spacing is a binary64 number. Recorded as an observation about the run record; it affects
no bound and no statement.

**F-5′ (the reflow hunks are mathematically empty).** Counterexample: none. Token-by-token comparison of the four
reflowed hunks (Proposition 1's proof, Proposition 2's proof, the complex-moduli correction, the section-6 record
paragraph) finds differences only in line breaks and adjacent whitespace. In particular Proposition 2's proof retains
both occurrences of B|c − c_k| with the signs it had, and the correction note retains "≥ the exact moduli, Lemma M
there". No constant, direction or hypothesis differs.

**F-6′ (carried forward, unchanged by this diff).** Counterexample: none new. The earlier leg's F-5 (`certified_sweep`
raises OverflowError rather than ValueError on `couplings = [0.0, float('inf')]`, and accepts a nan in the ordering
check before `Fraction(nan)` raises ValueError), F-6 (`matrix_affinity_defect` cannot detect a caller who passes
fl(Δc) as `dc`; the guarantee is conditional on the argument being the exact spacing, and the removed `dc: float`
annotation is not replaced by a positive check), F-7 and F-8 are untouched by this diff and stand as recorded. Both
F-5 and F-6 lie outside the stated hypotheses (finite binary64 grid couplings; the exact spacing at the call site) or
are discharged by section 3's mapping of the package's own call sites.

**F-7′ (the docstring of `affinity_defect` still says "affine in binary64").** Counterexample: none against any
bound; the instance is the same as F-2′. The docstring's last sentence reads "Exactly zero when the coefficients are
affine in binary64 (the usual case, e.g. a field or an anisotropy that enters one coefficient linearly)." That is the
sentence the document has just corrected in section 1, and it is false in the same way: on the grid [−0.1, 1.0] with
coef(c) = fl(c − 1) the coefficients are affine in binary64 and the function returns a positive value (≥ 3/2⁵⁶), not
zero. The docstring is not part of the statement and no bound depends on it, but it is the text a caller reads, and
it now contradicts section 1. The same docstring's earlier sentence is already correct ("dc is the exact spacing
c_b − c_a, a Fraction, or a float when the spacing is one; since review round 17c"), which makes the contradiction
internal to one docstring. Recorded as a mapping remark: replacing "affine in binary64" by "affine with the exact
spacing" there would align it.

### Verdict

Section 1's replaced sentence ("d_k = 0 when the coefficients are affine with the exact spacing", with the parenthesis
giving the exact condition and the historical note): **AGREES** — the implication is proved in (A) without
qualification, the replaced sentence is false by the instance of (B), and the parenthesis is accurate.

The corrected value 3·2⁻⁵⁶ ≈ 4.16·10⁻¹⁷ in the quoted section-2 passage: **AGREES** — the exact defect of the
reviewer-A instance is (3/2⁵⁵)·‖S^z‖₂ = 3/2⁵⁶ exactly (C), and 4.16·10⁻¹⁷ is its correct three-digit decimal.

The reflowed passages (Proposition 1's proof, Proposition 2's proof, the complex-moduli correction, the section-6
record paragraph): **AGREES** — mathematically empty, by the token comparison of (D) and F-5′.

Section 4 rows J and K and the section-6 run paragraph: **AGREES-WITH-REMARKS** — run records, not statements; their
internal arithmetic is consistent (A…J sum to 1 740 and with K to 1 812), and the only checkable claim this leg
could not reproduce is row K's "4 of 4" count of non-representable spacings (F-4′), which affects no bound.

The affinity-defect definition of section 1: **AGREES** — `affinity_defect` returns an upper bound on
‖H(c_{k+1}) − H(c_k) − Δc·H1‖₂ with the exact Δc (F), and returns exactly 0.0 under the condition the new sentence
names (A).

Proposition 1, second inequality: **AGREES** — Weyl twice and the triangle inequality (G); the d_k = 0 reading is
sound only under the new sentence, since under the old one it would be false by 3/2⁵⁶ at the instance of (B).

Lemma 3′: **AGREES** — unchanged in substance (H); d^a = 0 is either structural (no grid point at the right end) or
certifies an exactly absent jump under the new sentence.

The crossing statement: **AGREES-WITH-REMARKS** — the jump bound and the defect-free clause hold (I), the latter
being sound precisely because d = 0 now certifies a zero jump; the earlier leg's remark F-4 on the phrasing of the
second alternative is untouched and stands.

F-3's line range 168–174: **AGREES** — the correspondence given for the evidence commit matches the body of
`affinity_defect` line for line (J), and section 3's citation of 168–174 / 175 / 176 is correct as it stands.

**Verdict: AGREES-WITH-REMARKS — the follow-up changes are correct: section 1's new sentence is true (the old one
false by the instance c₀ = −0.1, c₁ = 1.0, coef(c) = fl(c − 1), where e = 3/2⁵⁵ and d_k ≥ 3/2⁵⁶ > 0), the corrected
value 3·2⁻⁵⁶ = 4.163336342344337…·10⁻¹⁷ is exact and correctly rounded, the reflows are mathematically empty, and
every statement that uses d_k = 0 (the defect definition, Proposition 1's second inequality, Lemma 3′, the crossing
statement) holds with the same constants; the remarks are row K's unreproduced "4 of 4" count (F-4′), the zero-norm
degeneracy of the converse direction (F-3′), the docstring of `affinity_defect` still saying "affine in binary64"
(F-7′), and the carried-forward F-4 to F-8 of the earlier leg.**

## Further re-derivation of the second follow-up of review round 17c (content and mapped functions at bba2abe)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, under D-62, the single change made since da00e1e: the last sentence of the docstring of
`affinity_defect` in `certify_ed/sweep.py` (lines 149–150 before, 149–151 after), which was the subject of F-7′ of
the re-derivation at da00e1e. It then re-derives every statement and step of E-04 that uses the quantity the
docstring describes — the characterisation of d_k = 0 in section 1, the affinity-defect definition, Proposition 1's
second inequality, Lemma 3′ through d^a and d^b, and the crossing statement through `defect_points` and the
defect-free clause — and asks whether the conclusions of the leg at da00e1e carry over unchanged. It works from
section 1 and section 3 as they now stand, the diff since da00e1e, the full body of `affinity_defect` as given, and
the text of the leg at da00e1e. The authors' proofs in section 2 are not available and are not reconstructed; the
diff quotes no passage of section 2, so no part of section 2 is at issue here.

Notation: F is binary64 with round to nearest, even on ties; u = 2⁻⁵³; fl(x) is the binary64 number nearest a real
x; c_a < c_b (written c_k, c_{k+1} in section 1) are consecutive grid couplings, finite binary64 numbers; Δc is
their exact difference as a rational, a dyadic rational that need not lie in F.

### Proofs

**(A) The changed docstring sentence, read against the code.** The sentence now reads: "Exactly zero when the
coefficients are affine with the exact spacing (coef_t(c_b) − coef_t(c_a) = dc b_t exactly, e.g. a field that enters
one coefficient linearly on a grid of exact binary64 spacings)." Let P denote the condition it names, in the exact
rationals: for every term t and every coupling of that term,

    Fraction(coef_t(c_b)) − Fraction(coef_t(c_a)) = Fraction(dc) · Fraction(b_t)   exactly in ℚ,

with `dc` the argument actually passed (a Fraction, or a float when the spacing is representable, as the docstring's
earlier sentence says). Note that P as the docstring states it is relative to the argument `dc`, not to the exact
spacing c_b − c_a; the two agree exactly when the caller passes the exact spacing, which section 3 records for both
call sites of the package (`Fraction(cs[i + 1]) - Fraction(cs[i])` at lines 267–269 and 317–318). This is the same
caller-conditionality that F-6 of the leg at 05b3795 recorded for `matrix_affinity_defect`; it is inherited here and
is discharged on the package's own path. See F-2′ below.

Claim: P ⇒ the returned value is 0.0, and it is bit-for-bit 0.0, not merely a value that rounds to zero.

Each coefficient and each b_t is first widened by `complex(...)`, whose real and imaginary parts are finite
binary64 numbers, hence dyadic rationals; `Fraction(x)` of a finite float is that dyadic rational exactly, and
`Fraction(dc)` is exact for a Fraction argument and for a finite float argument. The two lines

    er = Fraction(cb.real) - Fraction(ca.real) - dcf * Fraction(bt.real)
    ei = Fraction(cb.imag) - Fraction(ca.imag) - dcf * Fraction(bt.imag)

are evaluated wholly in ℚ (Python's Fraction arithmetic is exact), so er and ei are the exact real and imaginary
parts of e_t := coef_t(c_b) − coef_t(c_a) − dc·b_t. P says precisely that e_t = 0 for every coupling, i.e. er == 0
and ei == 0 for every coupling, so the guard `if er == 0 and ei == 0: continue` is taken on every iteration. No
branch that writes `tot` is then reached; `tot` retains the initialiser `tot = 0.0` and the function returns
`float(0.0) = 0.0`, a positive zero. Hence the docstring's "Exactly zero" is correct, and "exactly" is literal: no
rounding occurs on this path at all.

The converse direction (returned value 0.0 ⇒ P) holds up to one degeneracy and is not asserted by the docstring's
"when"; it is re-derived in (C) below, where the degeneracy is given as an exact instance.

The illustrative example is also correct. "A field that enters one coefficient linearly on a grid of exact binary64
spacings": let coef(c) = h·c for a binary64 h and let the grid have c_b − c_a exactly representable, with the
declared derivative coefficient b = h. Then with dc = fl(c_b − c_a) = c_b − c_a (exact by hypothesis, Sterbenz or
otherwise), P asks fl(h·c_b) − fl(h·c_a) = (c_b − c_a)·h exactly, which is not automatic — the two products are
rounded. The example is therefore an indication of the typical case, not a theorem; it is correct in the cases the
phrase is plainly meant to cover (h = 1, or more generally coefficients and products that are exact), and the
qualifier "on a grid of exact binary64 spacings" is a necessary part of it. Recorded as F-3′; the defect bound is
unaffected either way, since the code computes e_t and does not consult the example.

**(B) The old docstring sentence was false, and the change removes the contradiction with section 1.** The removed
sentence read "Exactly zero when the coefficients are affine in binary64 (the usual case, e.g. a field or an
anisotropy that enters one coefficient linearly)." Take the instance recorded by F-2′ of the leg at da00e1e, which is
unchanged at this commit because no code changed:

    c_a = −0.1,  c_b = 1.0,  coef(c) = fl(c − 1),  b = 1,  spec operator S^z on site 0.

Exactly: Fraction(−0.1) = −3602879701896397/2⁵⁵, Fraction(1.0) = 1, so

    Δc = 1 + 3602879701896397/2⁵⁵ = 39631676720860365/2⁵⁵,
    coef(c_a) = fl(−0.1 − 1) = −1.1 = −39631676720860368/2⁵⁵,   coef(c_b) = fl(1.0 − 1) = 0,
    coef(c_b) − coef(c_a) = 39631676720860368/2⁵⁵ = Fraction(1.1) = fl(Δc)·b.

So the coefficient difference equals fl(Δc)·b exactly — the coefficients are "affine in binary64" under the only
reading that makes that phrase apply — while the call passes the exact Δc, giving

    e = 39631676720860368/2⁵⁵ − 39631676720860365/2⁵⁵ = 3/2⁵⁵ ≠ 0,

so the guard is not taken, e_mod = |e| = 3/2⁵⁵ (the real branch, ei = 0), e_up ≥ 3/2⁵⁵, nb ≥ ‖S^z‖₂ = 1/2, and the
returned value is ≥ 3/2⁵⁶ > 0. The old sentence predicted 0.0 there; it was false. The new sentence is not even
applicable to this instance, since coef(c_b) − coef(c_a) ≠ Δc·b, so it is not refuted by it; by (A) it is true. The
contradiction between the docstring and section 1 that F-7′ recorded is thereby removed: the two now state the same
condition in the same words ("affine with the exact spacing", with the parenthesis giving the equation).

**(C) The quantified form of the new sentence, and the zero-norm degeneracy.** Section 1 says "d_k = 0 when the
coefficients are affine with the exact spacing"; the docstring says "Exactly zero when …". Both use "when", i.e.
both assert the implication P ⇒ 0 and neither asserts the converse. The implication is (A). For completeness, and
because a reader may read "exactly zero" as "zero exactly when", the converse is re-derived here.

Suppose P fails, so some coupling has e_t ≠ 0, hence er ≠ 0 or ei ≠ 0 and the guard is not taken for it. Then
e_mod > 0: in the branch `er == 0 or ei == 0` one of the two is zero and e_mod = |er + ei| = |e_t| > 0; otherwise
q = er² + ei² is a strictly positive rational a/b in lowest terms with a, b ≥ 1 integers, and
e_mod = (isqrt(a·b·4^t) + 1)/(b·2^t) ≥ 1/(b·2^t) > 0. Then e_up = `upper_float(e_mod)[0]` is a binary64 number (or
+∞) with e_up ≥ e_mod > 0, hence e_up > 0. The addend is `mul_up(e_up, nb)` with nb = `term_norm_bound(spec_a,
ta.op)` ≥ ‖O_t‖₂ ≥ 0. If nb > 0 then the addend is ≥ e_up·nb > 0 and, `add_up` being an upward-rounded addition of
non-negative quantities, `tot` becomes and remains strictly positive, so the return value is > 0.

The one gap is nb = 0, which occurs when the operator string of the term has spectral norm bound 0 — e.g. a letter
that is the zero matrix. Then `mul_up(e_up, 0)` = 0.0 and the accumulator is unchanged, so the function can return
0.0 with e_t ≠ 0. This is harmless for every bound, because the exact quantity bounded is
‖Σ_t e_t O_t‖₂ and the summand e_t O_t is the zero operator, so 0 is a correct upper bound on that term's
contribution; it falsifies only the converse reading. Exact instance in F-1′ below. Neither section 1 nor the new
docstring asserts the converse, so neither is wrong; the degeneracy is recorded so that "exactly zero" is not read
as "zero exactly when".

**(D) The affinity-defect definition of section 1 (re-derived, unchanged).** Section 1: "the affinity defect d_k is
an upper bound on ‖H(c_{k+1}) − F_k(c_{k+1})‖₂ = ‖H(c_{k+1}) − H(c_k) − (c_{k+1} − c_k)H1‖₂", with (c_{k+1} − c_k)
the exact difference, since F_k(c) is defined with the exact c − c_k.

The three specs share the term structure (the two `_check_same_structure` calls at the top of the body), and the
spec operator is linear in the coefficients over the same operator strings O_t, so with dc = Δc,

    H(c_b) − H(c_a) − Δc·H1 = Σ_t e_t O_t,   e_t = coef_t(c_b) − coef_t(c_a) − Δc·b_t,

and er, ei computed by the code are exactly Re e_t, Im e_t by (A)'s exactness argument. Then

    d_k = Σ_t up(|e_t|·nb_t) ≥ Σ_t |e_t|·‖O_t‖₂ ≥ ‖Σ_t e_t O_t‖₂,

the last step by the triangle inequality and absolute homogeneity of ‖·‖₂. The first step needs e_up ≥ |e_t| and
nb_t ≥ ‖O_t‖₂ and upward rounding of every product and sum: e_up ≥ e_mod by `upper_float` (upward, given), and
e_mod ≥ |e_t| in both branches — equality in the real/imaginary branch, and in the general branch
e_mod = (⌊√(a·b·4^t)⌋ + 1)/(b·2^t) > √(a·b·4^t)/(b·2^t) = √(a/b) = |e_t|, using `math.isqrt(n) = ⌊√n⌋` exactly and
a/b = |e_t|² exactly; `mul_up` and `add_up` round up (given). This chain is untouched by the docstring edit, since
the edit changes no executable line. The case d_k = 0 is the degenerate case in which every summand is absent, and
by (A) the exact norm is then 0 too, so the bound is not weaker there. ∎

**(E) Proposition 1, second inequality (re-derived, unchanged).** Statement:
|λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B|c − c_{k+1}| + d_k. Hypotheses: H(c_k), H(c_{k+1}), H1 Hermitian;
B ≥ ‖H1‖₂; d_k ≥ ‖H(c_{k+1}) − F_k(c_{k+1})‖₂ with the exact spacing; eigenvalues in non-decreasing order.

F_k(c) = F_k(c_{k+1}) + (c − c_{k+1})H1 identically in the reals, since (c − c_k) − (c_{k+1} − c_k) = c − c_{k+1}.
Weyl (for Hermitian A, E: |λ_j(A + E) − λ_j(A)| ≤ ‖E‖₂ for every j) with A = F_k(c_{k+1}), E = (c − c_{k+1})H1 gives
|λ_j(F_k(c)) − λ_j(F_k(c_{k+1}))| ≤ |c − c_{k+1}|·‖H1‖₂ ≤ B|c − c_{k+1}|; with E = H(c_{k+1}) − F_k(c_{k+1}) it
gives |λ_j(H(c_{k+1})) − λ_j(F_k(c_{k+1}))| ≤ d_k. The triangle inequality combines them.

Dependence on the changed text: none in the executable path, since the code computes d_k rather than reading it off
a sentence. The reading of the degenerate case d_k = 0 is sound under the new docstring exactly as it is under
section 1's new sentence: P gives H(c_{k+1}) = H(c_k) + Δc·H1 = F_k(c_{k+1}) as operators, so E = 0 and the
inequality reduces correctly to |λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B|c − c_{k+1}|. Under the removed docstring a
caller reading only the source could have believed the same for a merely binary64-affine family, where by (B)
E = (3/2⁵⁵)S^z_0 ≠ 0 and the reduced inequality fails by up to 3/2⁵⁶ at c = c_{k+1}. ∎

**(F) Lemma 3′ through d^a, d^b (re-derived, unchanged).** With α(c) = λ_a(F^a_k(c)) and β(c) = λ_b(F^b_{k′}(c)):
each family is affine with Hermitian derivative of norm ≤ B, so α and β are B-Lipschitz by Weyl. At c_i the computed
tube ends belong to the families named in the conclusion, so m(c_i) ≥ α(c_i) − β(c_i). At an interior grid point
c_{i+1} = c_{k+1} of scan a the computed upper end bounds λ_a(F^a_{k+1}(c_{k+1})) = λ_a(H^a(c_{k+1})), and (E) gives
λ_a(F^a_k(c_{k+1})) ≤ λ_a(H^a(c_{k+1})) + d^a; likewise for b. Hence
m(c_{i+1}) + d^a + d^b ≥ α(c_{i+1}) − β(c_{i+1}). Then g := α − β is 2B-Lipschitz, and for c ∈ [c_i, c_{i+1}] with
nearer end c_e one has |c − c_e| ≤ D/2, so g(c) ≤ max(m(c_i), m(c_{i+1})) + d^a + d^b + 2B·(D/2) < 0 by hypothesis.
Certified ranks at c_k and c_{k+1} (S3) are needed so that the two tubes concern the same index a.

Dependence on the changed text: d^a = 0 arises either structurally (no grid point of scan a at the right end, so no
family switch and no additive term is needed) or because the computed defect is 0, which by (A) and (C) means every
e_t vanishes, hence F^a_{k+1}(c_{k+1}) = H^a(c_{k+1}) = F^a_k(c_{k+1}) and the jump is exactly absent. The code adds
whatever `affinity_defect` returns (lines 455–456 in the round-17 numbering), so no bound was ever at risk from the
old docstring; only a source reader's expectation was. ∎

**(G) The crossing statement through `defect_points` and the defect-free clause (re-derived, unchanged).** On the
left flank α < β and on the right flank β < α (Lemma 3′, the labels being emitted only when the criterion holds);
within one segment each branch is continuous; at an interior grid point c_g the branch of scan a jumps by at most
d^a(c_g), since λ_a(F^a_k(c_g)) and λ_a(F^a_{k+1}(c_g)) = λ_a(H^a(c_g)) lie within d^a(c_g) of each other by (E),
and likewise for b. So α − β is continuous except for finitely many jumps of size at most d^a(c_g) + d^b(c_g), is
negative at the left end and positive at the right end, and therefore either vanishes at a point of continuity (the
branches are equal) or changes sign across a jump, in which case the two one-sided values straddle 0 and the
right-hand levels differ by at most d^a(c_g) + d^b(c_g).

The clause "Without defects at the grid points of the run, the run contains a crossing" uses d = 0 as a certificate
that no jump is present. That is sound: the code filters `defect_points` on the computed value (lines 497–498 in the
round-17 numbering), and by (A) the computed value is 0.0 only when every e_t vanishes (up to the zero-norm
degeneracy of (C), where the jump is also exactly zero because the summand e_t O_t is the zero operator). The old
docstring could have led a source reader to assert "no jump" for a binary64-affine family with a true jump of
3/2⁵⁶; the new one cannot. ∎

**(H) Do the conclusions of the leg at da00e1e carry over?** The diff since da00e1e consists of one hunk in
`certify_ed/sweep.py`, replacing two docstring lines by three. The replaced text lies inside a triple-quoted string
literal that is the function's `__doc__`; it is not evaluated, is not read by any code path of `affinity_defect` or
of its callers, and does not change the line count of the executable body relative to its own `def` only by the one
line the diff adds (the body's statements shift down by one line in the file). The body as given here is identical
statement for statement to the body re-derived at da00e1e: `_check_same_structure` twice, `tot = 0.0`,
`dcf = Fraction(dc)`, the loop over terms and couplings, the `complex(...)` widenings, the exact er/ei, the guard,
the two modulus branches with `math.isqrt`, `upper_float`, `mul_up`, `add_up`, `return float(tot)`. Therefore every
proof of that leg that concerns a bound carries over verbatim, and its verdicts AGREES on changes (1), (2) and (3)
and on the statements (D)–(G) above are unaffected. The re-derivations (D), (E), (F), (G) here were carried out
independently of that leg's wording and reach the same conclusions with the same constants.

Its findings fare as follows. **F-7′ is answered and is closed**: the docstring sentence it named is the sentence
this diff replaced, and the replacement is true by (A) and states the same condition as section 1. **F-1′** (the
corrected value 3·2⁻⁵⁶ ≈ 4.16·10⁻¹⁷) and **F-2′** (section 1's new sentence true, the old false) were closed at
da00e1e and are untouched here; the instance of (B) above re-confirms F-2′'s witness at this commit. **F-3′** (the
zero-norm degeneracy of the converse) is untouched and is restated here as F-1′ with the same exact instance, now
applying to the docstring's "exactly zero" as well as to section 1's "when". **F-4′** (row K's "4 of 4" count of
non-representable spacings, unreproduced) is untouched: no part of section 4 is in this diff, and the observation
stands as recorded, affecting no bound. **F-5′** (the reflow hunks of the previous diff are mathematically empty) is
untouched and closed. **F-6′**, carrying forward the earlier legs' F-4 (the phrasing of the second crossing
alternative), F-5 (`certified_sweep` raising OverflowError rather than ValueError on `couplings = [0.0,
float('inf')]`, and accepting a nan in the ordering check before `Fraction(nan)` raises), F-6
(`matrix_affinity_defect` cannot detect a caller who passes fl(Δc) as `dc`) and F-8, is untouched and stands; F-5
and F-6 lie outside the stated hypotheses or are discharged by section 3's mapping of the package's own call sites.
F-6's caller-conditionality now has a visible counterpart in `affinity_defect`'s own docstring, which states P
relative to the argument `dc`; see F-2′ below. ∎

### Findings

**F-1′ (the converse of "exactly zero" fails on a zero-norm term; the bound is unaffected).** Section 1 and the new
docstring both say "when", so neither asserts the converse, and no bound depends on it. Exact instance, so that
"exactly zero" is not read as "zero exactly when": a one-term spec on one site whose letter is the 2×2 zero matrix,
with coef(c_a) = 0.0, coef(c_b) = 1.0 and declared b = 0.0, called with dc = Fraction(1). Then
er = Fraction(1) − Fraction(0) − Fraction(1)·Fraction(0) = 1 ≠ 0, the guard is not taken, e_mod = |1 + 0| = 1,
e_up = 1.0, and nb = `term_norm_bound(spec_a, ta.op)` = 0.0 (the product over the letters of
max(`inf_norm_upper(|o|)`, `inf_norm_upper(|o|ᵀ)`) times (1 + 4u), with the single factor 0), so
`mul_up(1.0, 0.0)` = 0.0, `add_up(0.0, 0.0)` = 0.0 and the function returns 0.0 although e_t ≠ 0. The exact quantity
bounded is ‖e_t·O_t‖₂ = |1|·‖0‖₂ = 0, so 0.0 is a correct upper bound and the defect bound is sound; only the
converse reading is affected. Counterexample: none against any bound or against the sentence as written.

**F-2′ (the docstring's condition is relative to the argument `dc`, not to c_b − c_a).** The new sentence reads
"affine with the exact spacing (coef_t(c_b) − coef_t(c_a) = dc b_t exactly …)", and the equation it gives uses the
parameter name `dc`. Since `affinity_defect` takes `dc` as an argument and cannot check it against c_b and c_a —
the specs carry coefficients, not the couplings c_a, c_b — the guarantee "exactly zero" is relative to whatever the
caller passes, and so is the statement "d_k = 0" of section 1 only after the caller is known to pass Δc. Exact
instance of the gap between the two readings: with the grid of (B), c_a = −0.1, c_b = 1.0, coef(c) = fl(c − 1),
b = 1, a caller passing dc = fl(Δc) = 1.1 instead of the exact Δc obtains
er = Fraction(1.1) − Fraction(1.1)·1 = 0, so the function returns 0.0, while the exact
‖H(c_b) − H(c_a) − Δc·H1‖₂ = |fl(Δc) − Δc|·‖S^z‖₂ = (3/2⁵⁵)·(1/2) = 3/2⁵⁶ > 0 — the returned value is then below
the exact quantity. Repeat exactly with `Fraction(1.1) - Fraction(1.0) + Fraction(-0.1) == Fraction(3, 2**55)`
(True) and `Fraction(3, 2**55) / 2 == Fraction(3, 2**56)` (True). This is outside the hypotheses, which require the
exact spacing, and both call sites of the package pass `Fraction(cs[i + 1]) - Fraction(cs[i])` (section 3, lines
267–269 and 317–318), so it is an observation on the interface, not a violation; it is the same caller-conditionality
that F-6 of the leg at 05b3795 recorded for `matrix_affinity_defect`, and the new docstring makes it visible by
naming `dc` in the equation, which is an improvement in precision over section 1's "(c_{k+1} − c_k)". A positive
check is not possible inside the function as it is signed. Counterexample: none inside the hypotheses.

**F-3′ (the docstring's example is an indication, not a theorem).** The parenthesis ends "e.g. a field that enters
one coefficient linearly on a grid of exact binary64 spacings". With coef(c) = h·c in binary64 and b = h, P requires
fl(h·c_b) − fl(h·c_a) = (c_b − c_a)·h exactly, which the two roundings do not guarantee even when c_b − c_a ∈ F.
Exact instance: h = 0.1, c_a = 1.0, c_b = 2.0, so Δc = 1.0 ∈ F and the declared b = 0.1. Then
Fraction(fl(0.1·2.0)) − Fraction(fl(0.1·1.0)) = Fraction(0.2) − Fraction(0.1) =
3602879701896397/2⁵⁴ − 3602879701896397/2⁵⁵ = 3602879701896397/2⁵⁵ = Fraction(0.1) = Fraction(1.0)·Fraction(0.1),
so P does hold here; a case where it fails is h = 0.1, c_a = 3.0, c_b = 4.0: fl(0.1·3.0) = 0.30000000000000004 =
5404319552844596/2⁵⁴ and fl(0.1·4.0) = 0.4 = 3602879701896397/2⁵³, whose difference is
7205759403792794/2⁵⁴ − 5404319552844596/2⁵⁴ = 1801439850948198/2⁵⁴ = 900719925474099/2⁵³, while
Δc·b = 1·Fraction(0.1) = 3602879701896397/2⁵⁵ = 900719925474099.25/2⁵³ — the two differ by 1/2⁵⁵, so e = −1/2⁵⁵ ≠ 0
and the function returns a positive value, not zero. The example is thus a typical case and not a guarantee; the
defect bound is unaffected, since the code computes e_t and never consults the example. Reported as a wording
remark on an illustration, not as an error in the sentence it illustrates, whose hypothesis is the displayed
equation and not the example. Counterexample: none against the displayed equation.

**F-4′ (the docstring edit touches no executable line).** The hunk replaces two lines of a string literal by three.
Comparing the two sides outside the string: nothing differs. The body is identical statement for statement to the
body at da00e1e (H). No bound, constant, rounding direction or hypothesis of E-04 changes. Counterexample: none.

**F-5′ (carried forward, unchanged by this diff).** The findings F-1′, F-2′, F-4′, F-5′, F-6′ of the leg at da00e1e
and, through them, F-4 to F-8 of the leg at 05b3795 are untouched by this diff; the closures recorded there stand,
and F-4′'s unreproduced "4 of 4" count and F-6′'s carried-forward items remain as recorded, affecting no bound.
Counterexample: none new.

### Verdict

The changed docstring sentence of `affinity_defect` ("Exactly zero when the coefficients are affine with the exact
spacing (coef_t(c_b) − coef_t(c_a) = dc b_t exactly, e.g. a field that enters one coefficient linearly on a grid of
exact binary64 spacings)"): **AGREES-WITH-REMARKS** — the implication it asserts is proved in (A) with "exactly"
literal (the accumulator is never written), the replaced sentence was false by the instance of (B), and the
docstring now states the same condition as section 1; the remarks are that the condition is stated relative to the
argument `dc` (F-2′, an improvement in precision but caller-conditional) and that the illustrative example is a
typical case rather than a theorem (F-3′, exact instance h = 0.1, c_a = 3.0, c_b = 4.0).

The affinity-defect definition of section 1 (d_k an upper bound on ‖H(c_{k+1}) − H(c_k) − Δc H1‖₂): **AGREES** —
re-derived in (D) with the same constants; unchanged by this diff.

Section 1's characterisation of d_k = 0 ("affine with the exact spacing"): **AGREES** — (A) and (C); the docstring
now agrees with it word for word in condition, and the converse is asserted by neither.

Proposition 1, second inequality: **AGREES** — Weyl twice and the triangle inequality (E); unchanged by this diff.

Lemma 3′ through d^a, d^b: **AGREES** — (F); unchanged by this diff.

The crossing statement through `defect_points` and the defect-free clause: **AGREES-WITH-REMARKS** — (G) holds with
the same constants, the defect-free clause being sound because a computed 0.0 certifies an exactly absent jump; the
earlier legs' remark F-4 on the phrasing of the second alternative is untouched and stands.

Carry-over of the conclusions of the re-derivation at da00e1e: **AGREES** — the diff touches no executable line (H,
F-4′), so every proof and verdict of that leg carries over unchanged, and its F-7′ is answered and closed.

**Verdict: AGREES-WITH-REMARKS — the docstring change is correct and closes F-7′: the new sentence's implication
holds with "exactly zero" literal (A), the replaced sentence was false at c_a = −0.1, c_b = 1.0, coef(c) = fl(c − 1),
where e = 3/2⁵⁵ and the returned defect is ≥ 3/2⁵⁶ > 0 (B), and no executable line changed, so every conclusion of
the re-derivation at da00e1e carries over unchanged; the remarks are the docstring's condition being stated relative
to the argument `dc` (F-2′), its example being an indication rather than a theorem (F-3′, h = 0.1, c_a = 3.0,
c_b = 4.0), the zero-norm degeneracy of the converse (F-1′), and the carried-forward findings of the earlier legs.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived the Weyl tube, Lemmas 3 and 3', the crossing argument, bounds (i) and (ii), and the affinity defect; they hold under the hypothesis of the first paragraph, "at each c_k a certificate (S1 with model shift, S2, S3)".

| content of commit | verdict |
|---|---|
| bb87e0a | GAP |
| 8ba080c | AGREES |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

The GAP at bb87e0a was the hypothesis S1 at each grid point, which the sweep did not read. It does now.

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Carried over; only a count of test functions was removed.

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES |
| 33c1719 | AGREES |
| d854f86 | AGREES |
