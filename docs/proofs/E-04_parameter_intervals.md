# E-04 Certified parameter intervals (eigenvalue tubes over a coupling interval)

Notation as in `docs/theory.md`. A family of Hermitian n × n operators depends on one real coupling c. Grid
couplings c₀ < c₁ < … < c_m; at each c_k a certificate (S1 with model shift, S2, S3) of the k lowest eigenpairs of
H(c_k), the spec's operator at that coupling. λ_j(A) denotes the j-th smallest eigenvalue of a Hermitian A
(j = 1 … n, counted with multiplicity). A ModelSpec stores its Hamiltonian as a list of terms (operator string,
list of (coefficient, sites)); "the coefficients are affine in c" means coef_t(c) = a_t + c b_t for every
coupling entry t.

## 1 Statement

**Definitions.** H1 is the *derivative spec*: the ModelSpec with the same term structure and coefficients b_t
(declared by the user, or inferred as b_t = fl((coef_t(c₁) − coef_t(c₀))/(c₁ − c₀)) from the first two grid
couplings). On the segment [c_k, c_{k+1}] the certified object is the affine interpolant

    F_k(c) := H(c_k) + (c − c_k) H1,

where H(c_k) is the exact spec operator at c_k (the operator the certificate at c_k refers to) and H1 the exact spec
operator of the derivative spec, which must be Hermitian (tested exactly from its terms, Lemma H1 of
`appA_model-shift.md`; `certified_sweep` refuses it otherwise). The *affinity defect* d_k is an upper bound on ‖H(c_{k+1}) − F_k(c_{k+1})‖₂ =
‖H(c_{k+1}) − H(c_k) − (c_{k+1} − c_k)H1‖₂; d_k = 0 when the coefficients are affine with the exact spacing
(coef_t(c_{k+1}) − coef_t(c_k) = (c_{k+1} − c_k)·b_t exactly; before review round 17c this sentence said 'affine in
binary64', which is not the same). B is an upper bound on ‖H1‖₂. For a sector scan H(c_k) and H1 are the Hermitian
parts of the stored blocks V₀ᴴHV₀ and V₀ᴴH1V₀ (`construct.hermitian_part`; the matrices that the certificates at the
grid points concern, section 3).

**Proposition 1 (Weyl tube).** For every c and every index j,

    |λ_j(F_k(c)) − λ_j(H(c_k))| ≤ B |c − c_k|,      |λ_j(F_k(c)) − λ_j(H(c_{k+1}))| ≤ B |c − c_{k+1}| + d_k.

Hence if the certificate at c_k gives λ_j(H(c_k)) ∈ [l_j, u_j] (S2 enclosure with the model shift, rank j
certified by S3 for a 'lowest' claim, Corollary 5), then for c ∈ [c_k, c_{k+1}]

    λ_j(F_k(c)) ∈ [l_j − B|c − c_k|, u_j + B|c − c_k|] ∩ [l′_j − B|c − c_{k+1}| − d_k, u′_j + B|c − c_{k+1}| + d_k],

with [l′_j, u′_j] the enclosure at c_{k+1}. Without S3 the enclosure [l_j, u_j] contains an eigenvalue of
H(c_k) of some index i (Theorem 1), and the tube then contains λ_i(F_k(c)) for the same i. The intersection with the
tube from c_{k+1} needs certified ranks at both grid points: without them the two enclosures may hold eigenvalues of
different indices, and one grid point's tube is used alone (the left one when it has one).

**Proposition 2 (index preservation, count form).** For every threshold σ and c,

    #{λ(F_k(c)) < σ − B|c − c_k|} ≤ #{λ(H(c_k)) < σ} ≤ #{λ(F_k(c)) ≤ σ + B|c − c_k|}.

In particular S3's bound λ_{k+1}(H(c_k)) ≥ L gives λ_{k+1}(F_k(c)) ≥ L − B|c − c_k|, and the k claimed tubes
stay the k lowest eigenvalues of F_k(c) as long as they lie below that line.

**Lemma 3 (sampling criterion for separation).** Let α(c) = λ_a(A(c)) and β(c) = λ_b(A′(c)) be two eigenvalue
branches of Hermitian families with ‖A(c) − A(c′)‖₂ ≤ B|c − c′| and ‖A′(c) − A′(c′)‖₂ ≤ B|c − c′| on a sample interval
[c_i, c_{i+1}] of width D, and let ᾱ ≥ α and β̲ ≤ β hold at its two ends (tube ends). Put m = ᾱ − β̲ at the ends. If
max(m(c_i), m(c_{i+1})) + B D < 0, then α(c) < β(c) for every c ∈ [c_i, c_{i+1}]. (Before 2026-12-08 this lemma was
stated for tubes whose ends are B-Lipschitz; the tubes that the code samples are not, across a grid point, which is
the ERROR of the independent re-derivation; the statement is now about the branches.)

**Lemma 3′ (sampling up to a grid point).** Let [c_i, c_{i+1}] lie in segment k of scan a and in segment k′ of scan
b, and let the tube ends at c_i be those of F^a_k and F^b_{k′} and the tube ends at c_{i+1} those that the code
computes there: when c_{i+1} = c_{k+1} is an interior grid point of scan a, the tube of the next segment's family,
which contains λ_a(H^a(c_{k+1})). Put d^a := d_k in that case and d^a := 0 otherwise, and d^b likewise. If the ranks
are certified at c_k and c_{k+1} (S3, so that the two tubes concern the same index a), and
max(m(c_i), m(c_{i+1})) + B D + d^a + d^b < 0, then λ_a(F^a_k(c)) < λ_b(F^b_{k′}(c)) for every c ∈ [c_i, c_{i+1}].
Without certified ranks at both grid points around such a switch the conclusion is not available; the code then
labels the interval 'not separated'. On a sample interval whose two tube ends come from one grid point without
certified ranks (no switch in between), Lemma 3 applies to the branch of the index that the grid point's enclosure
holds (Proposition 1 without ranks): the relation then concerns that eigenvalue, of uncertified index, and the code
records the run's rank flags and words its statement so (since review round 17).

**Crossings.** Let a 'not separated' run [a, b] of the code be flanked by '<' on one side and '>' on the other, with
ranks certified by S3 at every grid point of both scans that the run and its two flanking runs use (the grid points of
every segment that meets the union of the three runs). Then either the branches of one pair of segment families are
equal at some c ∈ [a, b], or at a grid point c_g ∈ [a, b] of either scan with d^a(c_g) > 0 or d^b(c_g) > 0 (the code's
`defect_points`) the two levels of the families to the right of c_g differ by at most d^a(c_g) + d^b(c_g). Without
defects at the grid points of the run, the run contains a crossing. Without those ranks the code gives no crossing
interval and lists the run in `crossings_withheld` with the grid points whose ranks are missing; the statement says
so (since review round 17: before, a crossing interval was also given for scans without ranks, and its relations were
written for λ_a and λ_b, which can be false, section 5, example 7).

**Bounds used for B.** (i) Norm bound of the built H1: ‖H1‖₂ ≤ max(‖H1_built‖₁, ‖H1_built‖_∞) + ‖H1 − H1_built‖₂,
the second term being the builder shift of `certify._builder_shift`; the build need not be exactly Hermitian (before
2026-12-08 the bound used ‖H1_built‖_∞ alone, which presumes it). For a sector scan, H1 is the Hermitian part of the
stored block and ‖H1‖₂ ≤ ‖H1‖_∞. (ii) Triangle bound Σ_t |b_t| ‖O_t‖₂ with ‖O_t‖₂ ≤ Π_letters max(‖o‖₁, ‖o‖_∞)
(Lemma 4). Both are upper bounds; the code uses the smaller.

**Lemma 4 (term norm).** For an operator string O = o₁ ⊗ … ⊗ o_m on distinct sites (with Jordan–Wigner signs where the
local space is fermionic), and for a string with repeated sites, the product of its site operators, ‖O‖₂ ≤ Π_i ‖o_i‖₂ ≤
Π_i max(‖o_i‖₁, ‖o_i‖_∞), with no hypothesis on the letters. (Before 2026-12-08 the bound was Π_i ‖o_i‖_∞, which can
fail: o = [[1, 0], [1, 0]] has ‖o‖_∞ = 1 and ‖o‖₂ = √2; from 2026-12-08 to review round 17 the lemma kept that bound
under the hypothesis that each letter is Hermitian or has at most one nonzero entry in each row and column, which every
letter of the spin, fermion and boson local spaces satisfies.)

## 2 Proof

**Proposition 1.** F_k(c) − H(c_k) = (c − c_k)H1 is Hermitian with ‖(c − c_k)H1‖₂ ≤ |c − c_k| B. Weyl's inequality
(Horn & Johnson, *Matrix Analysis*, Theorem 4.3.1; for Hermitian A, E: |λ_j(A + E) − λ_j(A)| ≤ ‖E‖₂ for every j) gives
the first inequality. For the second, F_k(c) − H(c_{k+1}) = (F_k(c) − F_k(c_{k+1})) + (F_k(c_{k+1}) − H(c_{k+1})), of
norm ≤ |c − c_{k+1}| B + d_k; Weyl again. The tube statement follows by substituting the enclosures; the intersection
of two sets both containing λ_j(F_k(c)) contains it. Without S3, Theorem 1 at c_k gives an index i with λ_i(H(c_k)) ∈
[l_j, u_j], and the first inequality with j := i gives the tube for λ_i(F_k(c)). The enclosure at c_{k+1} gives in the
same way a tube for λ_{i′}(F_k(c)) with an index i′ that need not equal i, so the two tubes are intersected only when
S3 fixes i = i′ = j at both points. ∎

**Proposition 2.** By Proposition 1 with E := F_k(c) − H(c_k), λ_j(F_k(c)) ∈ [λ_j(H(c_k)) − B|c − c_k|, λ_j(H(c_k)) +
B|c − c_k|] for every j. If λ_j(F_k(c)) < σ − B|c − c_k| then λ_j(H(c_k)) ≤ λ_j(F_k(c)) + B|c − c_k| < σ, so every
index counted on the left is counted in the middle; if λ_j(H(c_k)) < σ then λ_j(F_k(c)) ≤ σ + B|c − c_k|, so every
index counted in the middle is counted on the right. For the gap statement: λ_{k+1}(H(c_k)) ≥ L and Weyl give
λ_{k+1}(F_k(c)) ≥ L − B|c − c_k|. ∎

**Lemma 3.** μ := α − β is 2B-Lipschitz on [c_i, c_{i+1}]: by Weyl's inequality |α(c) − α(c′)| ≤ ‖A(c) − A(c′)‖₂ ≤
B|c − c′|, and likewise for β. With μ ≤ m at the two ends, μ(c) ≤ m(c_i) + 2B(c − c_i) and μ(c) ≤ m(c_{i+1}) +
2B(c_{i+1} − c), so μ(c) ≤ min(m(c_i) + 2B(c − c_i), m(c_{i+1}) + 2B(c_{i+1} − c)). The minimum of two affine functions
with slopes +2B and −2B on an interval of width D is at most the average of their values at the two ends plus B D
(the two lines cross where the minimum is largest; there both equal (m(c_i) + m(c_{i+1}))/2 + B D), so
μ(c) ≤ (m(c_i) + m(c_{i+1}))/2 + B D ≤ max(m(c_i), m(c_{i+1})) + B D < 0. ∎ No property of the tube ends between the
samples is used; the earlier proof used that the tube ends are B-Lipschitz, which holds within one segment family
and fails at a grid point where the sampled tube changes family.

**Lemma 3′.** On [c_i, c_{i+1}] the families F^a_k and F^b_{k′} are affine with derivatives H1 of norm ≤ B, so Lemma 3
applies to α(c) = λ_a(F^a_k(c)) and β(c) = λ_b(F^b_{k′}(c)) once ᾱ and β̲ are given at the ends. At c_i the computed
tubes are those of F^a_k and F^b_{k′} (Proposition 1). At c_{i+1} = c_{k+1}, an interior grid point of scan a, the
computed tube contains λ_a(H^a(c_{k+1})) (same index a: ranks certified at c_{k+1}), and
|λ_a(F^a_k(c_{k+1})) − λ_a(H^a(c_{k+1}))| ≤ ‖F^a_k(c_{k+1}) − H^a(c_{k+1})‖₂ ≤ d_k (Weyl and the definition of d_k), so
ᾱ(c_{i+1}) := upper + d^a bounds α(c_{i+1}); likewise β̲(c_{i+1}) := lower − d^b. Then m at c_{i+1} grows by
d^a + d^b and Lemma 3 gives the claim. The code evaluates the criterion as fl(max(m̂_i, m̂_{i+1}) + ŝ) < 0 with
m̂ ≥ m (upper ends minus lower ends, one step up) and ŝ ≥ B D + d^a + d^b (`up`, `add_up`, D rounded up);
rounding to nearest is monotone and maps 0 to 0, so the computed sum is negative only when the exact sum is. Without
certified ranks at c_k and c_{k+1} the tube at c_{k+1} may concern λ_{i′} with i′ ≠ a, and nothing bounds α(c_{i+1});
the code then labels the interval 'not separated'. ∎

**Crossings.** Under Lemma 3′ a '<' run certifies μ < 0 for the families on its closed sample intervals, so at its
right end for the families of the segments that end there; a '>' run likewise at its left end for the families that
start there. Between, [a, b] is cut by the grid points of the two scans into pieces on each of which μ is the margin
of one pair of affine families, a continuous function of c (the sorted eigenvalues of F_k(c) are B-Lipschitz). At a
grid point c_g the margin of the families to the left, μ⁻, and to the right, μ⁺, satisfy
|μ⁺ − μ⁻| ≤ d^a(c_g) + d^b(c_g) (Weyl, as in Lemma 3′). The sign changes between the two flanks; if it changes inside a
piece, μ vanishes there (intermediate value theorem), a crossing; otherwise it changes at a grid point where
μ⁻ < 0 < μ⁺ or μ⁻ > 0 > μ⁺, so |μ⁺| ≤ |μ⁺ − μ⁻| ≤ d^a(c_g) + d^b(c_g), which is then positive, so one of the two
defects is positive and c_g is in `defect_points` (the code tests the two defects before adding them; their rounded
sum is positive even when both are 0). When no grid point of [a, b] has a defect, μ is continuous on [a, b] and a
crossing lies in the run. For two levels of one scan with certified ranks, λ_a(c) ≤ λ_b(c) for a < b at every c, and
the procedure returns no crossing. The argument uses the ranks twice: the flanks certify the relation of λ_a and λ_b
only when the tubes they rest on concern those indices (Lemma 3′), and μ⁻, μ⁺ at a grid point are margins of the same
two indices on both sides. Without S3 at a grid point that the run or a flank uses, the tubes on the two sides may
hold eigenvalues of other indices, and a change of the relation need not be a crossing of λ_a and λ_b (section 5,
example 7); the hypothesis of the statement excludes that case. ∎

**Bound (i) for B.** For every matrix A, ‖A‖₂ ≤ (‖A‖₁‖A‖_∞)^{1/2} ≤ max(‖A‖₁, ‖A‖_∞) (Horn & Johnson, Corollary 5.6.35
/ the Schur test), and ‖A‖₁ = ‖Aᵀ‖_∞; `fp.inf_norm_upper` of A and of Aᵀ bounds the row and the column sums with their
rounding. The built H1 need not be exactly Hermitian (the builder forms the (i, j) and (j, i) entries from different
monomials, `construct.hermitian_part`), so the Hermitian identity ‖A‖₁ = ‖A‖_∞ is not used. ‖H1‖₂ ≤ ‖H1_built‖₂ + ‖H1 −
H1_built‖₂ is the triangle inequality; the second term is the bound `_builder_shift` already used by S1 for the model
shift (it assumes no symmetry, `docs/proofs/appA_model-shift.md`). For a sector scan H1 is the Hermitian part of the
stored block, so ‖H1‖₂ ≤ ‖H1‖_∞, and no builder shift enters: the family is defined by the stored blocks. **Bound (ii)
and Lemma 4.** ‖Σ_t b_t O_t‖₂ ≤ Σ_t |b_t|‖O_t‖₂ (triangle inequality). ‖A ⊗ B‖₂ = ‖A‖₂‖B‖₂ (singular values of a
Kronecker product are the products); Jordan–Wigner strings multiply by diagonal ±1 matrices, which are unitary and do
not change the spectral norm; a string with repeated sites is a product of site operators, each of the norm of its
letter, and ‖AB‖₂ ≤ ‖A‖₂‖B‖₂ gives the same product (as in Lemma N of `D-02_matrix-free.md`); ‖o‖₂ ≤ max(‖o‖₁, ‖o‖_∞)
for every letter (Bound (i)). The code evaluates `inf_norm_upper` of the upper moduli of the letter and of their
transpose, the largest row and column sums, and takes the larger (since review round 17; before, the row sums alone,
which needed the hypothesis named above). The float letter matrices differ from the exact ones by a relative u per
entry (one rounding of a square root), so |o| ≤ |M|/(1 − u) entrywise for the stored letter M. For a letter of
dimension d ≤ 2²⁶, `inf_norm_upper` returns at least (1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u) ≥ 1 + 6u times the
exact largest row sum of its argument (d − 1 additions, the roundings of 1 + γ and of its two final products, and
`_GUARD`), and 1 + 6u ≥ (1 − u)⁻³ covers the u of the stored letter and the rounding of its product into the running
bound; the m − 1 products need no further factor, and the final (1 + 4u) and `up` are spare. ∎

**Affinity defect.** For the spec family, H(c_{k+1}) − H(c_k) − Δc H1 = Σ_t e_t O_t with e_t = coef_t(c_{k+1}) −
coef_t(c_k) − Δc b_t, so by the triangle inequality and Lemma 4 the norm is ≤ Σ_t |e_t| ‖O_t‖₂; e_t is computed
*exactly* in rationals: the coefficients are binary64 numbers and Δc = c_{k+1} − c_k is the exact difference of the
two grid couplings, a dyadic rational that need not be a binary64 number (since review round 17c; before, the code
took fl(c_{k+1} − c_k), the spacing of another interpolant, and reported d_k = 0 where the exact defect was 3·2⁻⁵⁶ ≈
4.16·10⁻¹⁷, reviewer A), so d_k = 0 whenever the coefficients are affine with the exact spacing.
|e_t| is bounded from above without a square in binary64 (since review round 17b; before, e_t² was converted to
binary64, which loses digits for |e_t| below 2⁻⁵¹¹ and is 0 below about 2⁻⁵³⁷, so d_k was not an upper bound there,
reviewers A and C): |e_t| itself when e_t is real or imaginary, otherwise r = (⌊√(ab·4^t)⌋ + 1)/(b·2^t) ≥ √(ab)/b =
|e_t| for |e_t|² = a/b in lowest terms (t ≥ 0 chosen so that the integer square root has at least 63 bits); r is
converted upward (`fp.upper_float`), and the product with the term bound and the sum over the terms are each taken one
step up (`fp.mul_up`, `fp.add_up`), which bounds the exact value in any range, subnormal results included (model (M-U)
of `int05_underflow.md`). For a sector block family (the Hermitian parts of the stored blocks) the defect is
‖H_s(c_{k+1}) − H_s(c_k) − Δc H1_s‖₂ ≤ ‖·‖_∞ of the exact difference, a Hermitian matrix, which is at most the row sums
of the computed difference plus the rounding of its three operations per entry, ≤ γ₃(|H_b| + |H_a| + |Δc||H1|) + 3u_min
entrywise in model (M-U): the products Δc·H1 and |Δc|·|H1| and the scaling by γ₃ each lose at most u_min per real
component where they underflow and the sums lose nothing, so an entry carries at most (√2(1 + u) + 1 + γ₃)u_min <
3u_min beyond its relative term, and a row with at most w stored entries of H_a, H_b and H1 together at most 3w·u_min,
which `fp.umin_term(3w)` bounds (Lemma A of `labels_underflow.md`: umin_term(k) ≥ k·u_min; since review round 17b;
before, the standard model was assumed for these blocks too). The difference is formed with fl(Δc), and Δc − fl(Δc) =
ε is exact as a rational: ‖(Δc − fl(Δc))H1_s‖₂ ≤ |ε|·‖H1_s‖_∞ for Hermitian H1_s, so the code adds |ε| (converted
upward) times `inf_norm_upper(H1_s)`, one step up (since review round 17c, reviewer A). The row-sum bounds need the
three matrices to be Hermitian; the function checks that they are exactly Hermitian and raises ValueError otherwise
(since review round 17c, reviewer B; `certified_sweep` passes Hermitian parts).
Before 2026-12-08 the stored blocks themselves were used, which are Hermitian only up to rounding; the certificates
concern their Hermitian parts (`certify` symmetrises a stored operator that is not exactly Hermitian), so the family is
now built from the same matrices. ∎

## 3 Where the code implements it

`certify_ed/sweep.py` (branch `track/new-statements`):

* `derivative_spec` (59–75): H1 from the coefficients at c₀, c₁ (declaration; the defect checks it).
* Lemma 4: `term_norm_bound` (78–87), the product over the letters of max(`inf_norm_upper(|o|)`,
  `inf_norm_upper(|o|ᵀ)`) times (1 + 4u) (since review round 17; before, the row sums alone).
* B: `h1_norm_bound` (90–104): triangle bound (95–99, `add_up`/`up`), row- and column-sum bound plus builder shift
  (102), the smaller returned (103–104); in `certified_sweep` line 265 (full or U(1)-block family, with
  `certify._builder_shift(h1, states)`), line 263 for a sector block family (row-sum bound of the stored H1_s).
* Affinity defect: `affinity_defect` (144–177; the exact spacing as a Fraction (158), exact rational e_t, |e_t|
  bounded upward without a square (168–174), `upper_float` (175), `mul_up`/`add_up` (176)), used at lines 267–269
  with the exact spacing `Fraction(cs[i + 1]) - Fraction(cs[i])`; `matrix_affinity_defect` (107–141; the Hermiticity
  check 120–124, fl(Δc) and the exact remainder 125–128, the additive term `umin_term(3w)` at 136–138, the term of the
  remainder 139–140) for sector blocks, used at lines 317–318.
* Proposition 1: `tube_at` (361–393): line 379 widen = up(B·|c − c_k|); lines 380–381 add d_k for the right grid
  point; lines 382–383 `sub_down`/`add_up` of the certificate's outward-rounded ends; the intersection is max/min of
  the two sides. `rank_certified` is the conjunction of the grid points' flags (S3 CERTIFIED and kind 'lowest'/'all',
  for the operator scope recorded in `rank_scope`). Proposition 2's gap line: `next_level_lower_bound_at`
  (396–409), same widening.
* Lemma 3: `certified_crossing_interval` (442–559): m_< and m_> at the sample points rounded up (nextafter, 477–478),
  the sample width D rounded up (493), slack = up(B·D) (494), the criterion at 498 / 500; runs and crossing intervals
  (504–540: a not-separated run flanked by '<' and '>').
* `certified_sweep` (216–342) builds H(c_k) and H1 from the specs (zero-leak check for a U(1) block), runs
  `certify()` at every grid point, reads the S2 enclosures (radii including the model shift, `crossings._radii`;
  for sector claims the block radii of `body["enclosures"]`), S3's status and `next_eigenvalue_lower_bound`, and
  records the family, B with its source, the defects, `exactly_affine`, the per-point hashes and `rank_scope`.
* CLI: `certify-ed sweep --model … --param … --values …` (`cli.cmd_sweep`).

Rounding directions: every widening is rounded up, every tube end outward, every margin up; the sample width
up. The certificate ends l_j, u_j are already outward (`fp.sub_down`/`add_up` in `certify.py`).

*Since 2026-12-08 (branch `docs/d62-proofs`, line numbers at its head after review round 17c).* Bound (i):
`h1_norm_bound` (90–104) takes max(`inf_norm_upper(H1)`, `inf_norm_upper(H1ᵀ)`) plus the builder shift (102). Sector
scans: `certified_sweep` (216–342) forms H1_s and the blocks of the defects as `construct.hermitian_part` of the stored
blocks (262, 279); the claim keeps the stored block, whose Hermitian part `certify` certifies. Proposition 1 with
ranks: `tube_at` (361–393) intersects the two grid points' tubes only when both are rank-certified (375). Lemma 3′:
`certified_crossing_interval` (442–559) adds the defects of the scans with a grid point at the right end of a sample
interval to the slack (495–497) and labels an interval that ends at an interior grid point without certified ranks at
both neighbouring points 'not separated' (490–492). Crossings: every crossing interval carries `defect_points`
(534–540), named in the statement by `_crossing_statement` (562–582). Tests: `tests/test_sweep_e04.py` (five tests, one
per change, each failing under a single-line mutant of its change, section 4).

*Since review round 17 (line numbers at the commit of the run record, section 4).* The helpers of the crossing
function are at module level: `_end_defect` (373–379), `_end_unranked` (382–388) and `_unranked_points` (391–398), the
grid points without certified ranks of the segments that meet an interval. `certified_crossing_interval` (401–518)
records the rank flags of the two tubes at every sample point and of every '<' or '>' run (471), adds the defects to
the slack only when one of them is positive (455–456), gives a crossing interval only when `_unranked_points` finds
none for the run and its two flanks and otherwise lists the run in `crossings_withheld` with the reason (481–488),
and lists a grid point in `defect_points` only when one of its two defects is positive (497–498). `_crossing_statement`
(521–541) writes a relation from a tube without certified ranks as one about the eigenvalue in that tube and names
every withheld crossing. The basis text of the crossing record names both conditions. Bound (i): `h1_norm_bound`
(88–102, builder shift at 100); sector scans: `certified_sweep` (178–301, `hermitian_part` at 224 and 239);
`tube_at` (320–352, the rank test at 334). Tests: `tests/test_sweep_e04.py`, eleven test functions (section 4).

*Sector scans.* With `sector_fn` the scan concerns the stored block family F_k(c) = H_s(c_k) + (c − c_k) H1_s
(H_s and H1_s the Hermitian parts of V₀ᴴHV₀ and V₀ᴴH1V₀ in floating point): the ranks are ranks within the block,
S1 audits V₀ at every grid point, and the lift to the full operator (sector lift shift) is certified at the grid
points only and recorded per point; between grid points the tube is a statement about the block family. The caveat
is in the record.

**Correction (2026-11-18), complex moduli; UNVERIFIED (D-12).** Bound (ii) evaluates `inf_norm_upper(np.abs(M))` on
the letters and |b_t| on the couplings, and the affinity defect uses |Hb| + |Ha| + |dc||H1| and |diff|, all with the
moduli taken as exact. For complex data these came from `numpy.abs`, whose error is not bounded
(`docs/proofs/fp_modulus-up.md`). Since 3.3.0.dev0 `sweep` takes them from `fp.modulus_up` and `fp.abs_up` (≥ the
exact moduli, Lemma M there), so the bounds hold as written. For the letters of the three local spaces the complex
entries are purely imaginary, whose modulus is exact either way. No constant changes.

The statements and the proof also rely on these functions and module-level constants of the package: `fp.U`,
`fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.gamma`, `fp.upper_float`, `fp.mul_up`, `fp.umin_term`,
`fp.max_nnz_per_row`, `localops.LocalSpace.matrix` (the letter matrices of Lemma 4: exact products of half-integers,
one square root per irrational entry, exact halving and doubling), `sectors.restrict_to_u1`, and the exact integer
square root `math.isqrt` of the Python standard library (the upward bound of |e_t|).

## 4 Computational verification

`docs/proofs/verify_E-04.py` (seed 20261030; mpmath at 50 digits for eigenvalues and spectral norms; exact
rationals for the row-sum bound; the end-to-end parts compare with binary64 LAPACK eigenvalues within 10⁻¹²).
Run of 2026-10-30:

| part | what is compared | cases | violations |
|---|---|---:|---:|
| A | Weyl per sorted index on random Hermitian H0, H1 (n ≤ 8, real and complex, ‖H1‖ over 10⁻³…10³, c ∈ [−5, 5]), with B the exact ‖H1‖₂ and the exact-rational row-sum bound | 80 random + 7 adversarial (H1 = I: equality; rank-one H1; degenerate H0; c = 0.4, 0.5, 0.6 across a crossing of H0 + cH1; c = 50) | 0 |
| B | Proposition 2, three random thresholds per case of A | 261 | 0 |
| C | Lemma 3 on exact two-grid-point tubes (intersections with a kink inside the segment): when the criterion holds (318 of the 400 cases), m(c) < 0 at 1001 points of the sample interval | 300 random + 100 adversarial (kink at the midpoint; the criterion holds by a relative 10⁻⁹ in 50 cases and fails by the same margin in the other 50, as expected) | 0 |
| D | Lemma 4 against the exact spectral norm of the Kronecker product, all six local spaces, strings of 1–3 letters | 108 | 0 |
| E | end to end: TFIM N = 4 (k = 2, grid 0.3/0.8/1.3) and XXZ N = 6 in the S^z = 0 block (k = 1, Δ grid 0.5/1/2): tube ∋ dense eigenvalue at 100 random couplings each | 300 tube evaluations | 0 |
| F | negative controls: B/20 → violation or inconsistent (empty) intersection at 50/50 random couplings; declared H1 = 0 → `exactly_affine` False, defect 2 = ‖H(0.8) − H(0.3)‖₂ | — | detected |
| G (2026-12-08) | Lemma 3′ and the crossing statement on scans of diagonal families with exact rational eigenvalues, random grids for two scans, affinity defects at the grid points (jumps up to 0.3) and points without certified ranks (subset claims that omit the lowest eigenvalue); since review round 17 rank flags drawn per grid point (all, some or no points ranked): every certified relation holds for the eigenvalue that the tube holds on its closed intervals, every tube contains the branch of the point it was taken from, a crossing interval is given only when every grid point used by the run and its flanks is ranked and then has a sign change inside one pair of segment families or at a recorded defect point, every not-separated run between opposite relations is a crossing or withheld; adversarial: a branch that rises to a grid point where the next grid Hamiltonian jumps down, an unranked point whose enclosure holds a lower eigenvalue, the inputs of review round 17 (ranks at some points only, x1 adapted and x2; diag(0, 0.3) without ranks against 0.15), a crossing made by a jump alone, an exactly affine crossing at a grid point (10 scales each); **negative controls**: the criterion without the defects (10 detected), without the rule for unranked grid points (10), that rule at the grid point only (10) or at the point before only (10), crossings without the rank condition (23), tubes intersected without ranks (388) | 150 random + 70 adversarial | 0 |
| H (2026-12-08) | Bound (i) for a built H1 that is not Hermitian (random with asymmetry 10⁻¹³ and column-heavy matrices, n ≤ 12, real and complex): B ≥ ‖A‖₂ at 50 digits; **negative control**: the row sums alone are below ‖A‖₂ in 19 cases | 60 | 0 |
| I (2026-12-08; review round 17) | Lemma 4 without a hypothesis on the letters: `term_norm_bound` of a one-letter string against the exact ‖o‖₂ (50 digits) for every letter of six local spaces, [[1, 0], [1, 0]] and 20 random complex letters; **negative control**: the row sums alone fall below ‖o‖₂ on [[1, 0], [1, 0]] | 54 | 0 |
| J (2026-12-09; review round 17b) | affinity defects of any magnitude: `affinity_defect` against the exact ‖H(c_{k+1}) − F_k(c_{k+1})‖ for random spec families with coefficient residues down to the subnormal range, and `matrix_affinity_defect` for blocks whose products underflow; **negative controls**: the square of the residue converted to binary64 (the code before round 17b) falls below |e_t|·‖O_t‖ in 19 of 19 cases with |e_t|·‖O_t‖ < 2⁻⁵³⁷, the block bound without its additive term below the exact norm in 7 of 50 | 200 spec + 50 block | 0 |
| K (2026-12-12; review round 17c) | the spacing at the call site of `certified_sweep`: grids [−0.1, 1.0], [0.3, 0.8, 1.3], [−0.7, 0.1, 0.9] and [0.1, 0.2, 0.3, 0.4] (spacings that are not binary64 numbers), the defects against the exact defect with the exact spacing and the tubes against the exact eigenvalues of F_k(c) at the grid points and their binary64 neighbours (reviewer A's family H(c) = (c − 1)S^z_0 + 10⁻³S^z_1, k = 2, among them); **negative control**: the defect of fl(c_{k+1} − c_k) falls below the exact defect in 4 of 4 segments whose spacing is not a binary64 number | 72 | 0 |

Total: 1 156 cases, 0 violations. Tests `tests/test_sweep.py` (7): TFIM N = 6 (k = 2) and XXZ (S^z = 0) tubes
contain the dense eigenvalues at 60 + 30 random couplings (100 %) with the gap line below λ₃; grid-point tubes
equal the certificate intervals (one ulp); linear growth of the width; wrong B (negative control: every one of 40
random points violated or detected as inconsistent); wrong declared H1 flagged by the defect while the tubes of
the declared (constant) family stay correct; the leak refusal for a non-conserving H1; two sector scans of the
8-site J1–J2 chain (k = 0 and k = π, S^z = 0) whose crossing interval [0.424, 0.585] brackets the Majumdar–Ghosh
point J2 = 1/2 (where the two ground states are exactly degenerate), with every certified run checked against
dense block diagonalisation; the CLI.

Run of 2026-12-08 after the completion (seed 20261208, `docs/proofs/runs/verify_E-04_2026-12-08.txt`, 110 s): A 87,
B 261, C 400, D 108, E 300, G 180, H 60, I 33 cases, total 1 429, 0 violations; every negative control detected.
Tests `tests/test_sweep_e04.py` (5): Bound (i) for a column-heavy H1 (‖A‖_∞ = 1 < ‖A‖₂ = √15); a sector scan whose
stored blocks carry an added anti-Hermitian part gives the same B and defects as without it; an unranked tube is not
intersected; a crossing made by a jump at a grid point names that point; an unranked interval ending at a grid point
is not separated. Single-line mutants (the column sums dropped; `hermitian_part` dropped for H1_s, for the blocks;
the defect points dropped; the unranked tubes intersected; the unranked rule switched off) each fail exactly their
test (six mutants, six detected).

Run after review round 17 (seed 20261208, record named in section 6): A 87, B 261, C 400, D 108, E 300, G 220, H 60, I
54 cases, total 1 490, 0 violations; every negative control detected; in part G 28 crossings were withheld for want of
ranks and 11 sign changes were explained by a recorded defect point. `tests/test_sweep_e04.py` has eleven test
functions (twelve cases, one function runs with two parameter values) since that round: the five above and the inputs
of the review (no crossing interval and relations about the eigenvalue in the tube for diag(0, 0.3) without ranks; an
exactly affine crossing at a grid point with no defect point; the defect of the second scan in the defect sum; ranks at
some points only, x1 and x2, with either scan partly ranked; `tube_at` with one ranked and one unranked point; Lemma 4
for [[1, 0], [1, 0]]). Single-line mutants, each detected by these tests: the rule for unranked grid points at the grid
point only, at the point before only, for the first scan only; the defect of the second scan dropped from the defect
sum; tubes intersected when one point is ranked; the defect filter with ≥ in place of >; crossings given without the
rank condition; relations from unranked tubes written for λ_a (eight mutants, eight detected).

Run after review rounds 17b and 17c (seed 20261208, record named in section 6): A 87, B 261, C 400, D 108, E 300, G
220, H 60, I 54, J 250, K 72 cases, total 1 812, 0 violations; every negative control detected. The total of 1 740 of
the run at 24b72fa counted parts A to J (reviewers A and C, round 17c: section 4 did not describe part J then).
`tests/test_sweep_e04.py` adds three tests in round 17c: the affinity defect uses the exact spacing (reviewer A's grid
and family: the defect is now positive and at least the exact residue times ‖S^z‖₂ = 1/2), the block defect covers the
rounding of the spacing, and a block that is not exactly Hermitian is refused.

## 5 Analytic cross-check

1. *TFIM field sweep.* H(h) = −J Σ σ^z_iσ^z_{i+1} − h Σ σ^x_i: H1 = −Σ σ^x_i with ‖H1‖₂ = N exactly (the eigenvalues
   of Σσ^x are −N … N), and the triangle bound Σ_i |−1|·‖σ^x‖_∞ = N is tight: the record shows B = N (= 6 for the test,
   4 for the N = 4 runs). The coefficients −h are affine in h with b = −1 exactly, so with the exact spacing e_t = 0 and
   d_k = 0 for every grid. The defects of order 10⁻¹⁶·N that the runs before review round 17c showed for grids such
   as 0.3, 0.8, 1.3 were the rounding of fl(c_{k+1} − c_k), which the code used then in place of the spacing
   (reviewer A, round 17c).
2. *Equality in Weyl.* H1 = I shifts every eigenvalue by exactly c: |λ_j(H0 + cI) − λ_j(H0)| = |c| = |c|‖I‖₂ (part A,
   adversarial). The tube widths B|c − c_k| cannot be reduced in general.
3. *Crossing at the Majumdar–Ghosh point.* For the periodic J1–J2 chain at J2 = J1/2 the two dimer coverings are
   exact degenerate ground states with momenta 0 and π (Majumdar & Ghosh 1969), energy −3NJ1/8 = −3 for N = 8; the
   k = 0 and k = π block ground states computed at J2 = 0.5 are both −3.000000000000 and the certified crossing
   interval contains 0.5.
4. *Limiting case B → 0.* With H1 = 0 (declared) the family is constant on each segment, B = 0 (up to one ulp),
   the left tube is the certificate's interval for all c, and the right tube is that of the next grid point widened
   by d_k = ‖H(c_{k+1}) − H(c_k)‖₂: their intersection contains λ_j(H(c_k)) (test), as Proposition 1 states for
   F_k ≡ H(c_k).
5. *A jump without a crossing.* Scan a: F_0(c) ≡ 0 on [0, 1], H(1) = 0.3 (d_0 = 0.35), constant after; scan b ≡ 0.15.
   The order is '<' on [0, 1) and '>' after 1, and no pair of continuous branches is ever equal: the run before 1
   cannot contain a crossing, and the record names c = 1 with the defect sum 0.35 ≥ |0.3 − 0.15| (test and part G).
   Before 2026-12-08 the interval was reported as a crossing interval without this qualification.
6. *Index switch without ranks.* Scan a: a subset claim at c = 0 that omits the lowest eigenvalue, so that its
   position 0 holds λ_1 = 0 (slope 0.1 on [0, 1]), and a claim at c = 1 that includes it, so that position 0 holds
   λ_0(H(1)) = −1; scan b: 0.15 − 0.1c. With B = 0.1 and one sample interval [0, 1] the computed margins are −0.15
   and −1.05, and −0.15 + 0.1 < 0, yet λ_1(F_0(1)) = 0.1 > 0.05 = β(1): the relation '<' would be false. The interval
   is now 'not separated' (test and part G).
7. *A change of relation without ranks (review round 17).* Scan a models diag(0, 0.3) for every c without ranks; its
   enclosures hold 0 at c = 0 and 0.3 at c = 1 and 2 (B = 10⁻⁹, no defects); scan b holds 0.15 with ranks. The
   relation of the tubes is '<' on [0, 0.95], 'not separated' on [0.95, 1] and '>' on [1, 2]. No eigenvalue of scan a
   crosses 0.15, and λ_0 of scan a is 0 < 0.15 on [1, 2]: a crossing interval [0.95, 1], and '>' written for λ_0, would
   both be false. The record now gives no crossing interval (`crossings_withheld`, the grid points without ranks named)
   and writes the relations for the eigenvalue in the tube of scan a (test and part G).
8. *An exactly affine crossing at a grid point.* Ranked scans without defects: 0, 0.15, 0.3 at c = 0, 1, 2 (B = 0.15)
   against 0.15. The crossing interval contains c = 1 and has no defect point (before review round 17 the rounded sum
   of two zero defects, 2⁻¹⁰⁷⁴, listed c = 1 and qualified the statement).

## 6 Status

Status: Verified under D-62 on 2026-12-12; content and mapped functions identical to bba2abe (machine check:
docs/proofs/runs/verify_E-04_bba2abe.txt; independent re-derivation: VERDICTS.md row E-04_parameter_intervals, ERROR at
e4948e7; further re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at 036e388;
further re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at 83b6907; further
re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at 92e94b3; further
re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at 3cd2d34; further
re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at 24b72fa; further
re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at 05b3795; further
re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at da00e1e; further
re-derivation: docs/proofs/independent/E-04_parameter_intervals.md, AGREES-WITH-REMARKS at bba2abe; machine-check
exceptions: Proposition 2 in count form and the sector family of Hermitian parts have no negative control (parts B and E
check true instances); the defect of scan B has no control of its own beyond the control that removes the defect slack
of both scans; the remainder term of the block defect for a spacing that is not a binary64 number and the Hermiticity
refusal of `matrix_affinity_defect` are exercised by tests/test_sweep_e04.py (two tests), not by the script; review:
round 17d; rests on: the builder shift (Lemmas A1′ to A3′) of appA_model-shift.md at bba2abe, Corollary 5 of
cor5_pairing.md at bba2abe, Lemma A of labels_underflow.md at bba2abe, for `fp.umin_term`, and Lemmas C and N of
s4_quantum-numbers.md at bba2abe, for `fp.upper_float` and `fp.mul_up`; remarks: all resolved except the open
conditions; open conditions: none). Not a human check. None of these is a re-derivation by an author. The record below
keeps the status labels of D-12 that held when each entry was written.

Derived on 2026-10-30; machine-checked (1 049 random + 107 adversarial cases, 0 violations; negative
controls detected); independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict ERROR, docs/proofs/VERDICTS.md); Sarang's check (D-12): pending.
Correction for complex moduli on 2026-11-18 (end of section 3; UNVERIFIED, D-12).
Completion on 2026-12-08: Lemma 3 for branches, Lemma 3′ with the defects, the crossing statement, Proposition 1
without ranks, Bound (i) without symmetry, Lemma 4's hypothesis and the sector family of Hermitian parts (the ERROR
and the remarks of the independent re-derivation; sections 1 to 5; code in `certify_ed/sweep.py` with
`tests/test_sweep_e04.py`; UNVERIFIED, D-12); re-derivation of the completion: done 2026-12-08 (written before the
completed proof was read, not a human check; Proposition 1 without ranks, Lemma 3, the crossing statement and Bound (i)
AGREES, Lemma 3′ AGREES-WITH-REMARKS, the ERROR resolved; observations on the input contract (letters outside Lemma 4,
negative defects); docs/proofs/independent/E-04_parameter_intervals.md, last section; run
docs/proofs/runs/adversarial_completions_e04_e05_e07.txt).
Review round 17 (2026-12-08; UNVERIFIED, D-12): a crossing interval is given only where the ranks of both eigenvalues
are certified at every grid point of the two runs and between them (otherwise an entry of `crossings_withheld` with the
reason), the defect of scan B enters the defect point, Lemma 4 holds without its hypothesis (`term_norm_bound` with the
row and the column sums), and Bound (ii) is restated; eleven test functions in `tests/test_sweep_e04.py`, eight
single-line mutants detected; parts G and I of the verify script rewritten (section 4). These changes have no
independent re-derivation of their own; on review request the author replaced the control e04_unranked_right of the
completions script, which could not fire, by e04_unranked_rule_point_only (detected in 5 of 5 cases).

Review round 17, further re-derivation (2026-12-08): the proof of Lemma 4 charges the m − 1 product roundings and the
letters' u to the slack of `inf_norm_upper` (6d86436; remark F1 of the re-derivation at 83b6907), re-derived at 92e94b3
(AGREES-WITH-REMARKS, F1 resolved).
