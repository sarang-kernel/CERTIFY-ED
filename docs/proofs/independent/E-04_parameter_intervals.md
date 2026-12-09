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
