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

where H(c_k) is the exact spec operator at c_k (the operator the certificate at c_k refers to) and H1 the exact
spec operator of the derivative spec. The *affinity defect* d_k is an upper bound on ‖H(c_{k+1}) − F_k(c_{k+1})‖₂
= ‖H(c_{k+1}) − H(c_k) − (c_{k+1} − c_k)H1‖₂; d_k = 0 exactly when the coefficients are affine in binary64. B is an
upper bound on ‖H1‖₂. For a sector scan H(c_k) and H1 are the Hermitian parts of the stored blocks V₀ᴴHV₀ and V₀ᴴH1V₀
(`construct.hermitian_part`; the matrices that the certificates at the grid points concern, section 3).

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
labels the interval 'not separated'.

**Crossings.** Let a 'not separated' run [a, b] of the code be flanked by '<' on one side and '>' on the other, both
scans with certified ranks. Then either the branches of one pair of segment families are equal at some c ∈ [a, b],
or at a grid point c_g ∈ [a, b] of either scan with d^a(c_g) + d^b(c_g) > 0 (the code's `defect_points`) the two levels
of the families to the right of c_g differ by at most d^a(c_g) + d^b(c_g). Without defects at the grid points of the
run, the run contains a crossing.

**Bounds used for B.** (i) Norm bound of the built H1: ‖H1‖₂ ≤ max(‖H1_built‖₁, ‖H1_built‖_∞) + ‖H1 − H1_built‖₂,
the second term being the builder shift of `certify._builder_shift`; the build need not be exactly Hermitian (before
2026-12-08 the bound used ‖H1_built‖_∞ alone, which presumes it). For a sector scan, H1 is the Hermitian part of the
stored block and ‖H1‖₂ ≤ ‖H1‖_∞. (ii) Triangle bound Σ_t |b_t| ‖O_t‖₂ with ‖O_t‖₂ ≤ Π_letters ‖o‖_∞ (Lemma 4). Both are
upper bounds; the code uses the smaller.

**Lemma 4 (term norm).** For an operator string O = o₁ ⊗ … ⊗ o_m on distinct sites (with Jordan–Wigner signs where
the local space is fermionic) whose letters are Hermitian or have at most one nonzero entry in each row and in each
column, ‖O‖₂ ≤ Π_i ‖o_i‖₂ ≤ Π_i ‖o_i‖_∞. Every letter of the spin, fermion and boson local spaces (I, x, y, z, +, −,
n) is of this kind. For other letters the second inequality can fail: o = [[1, 0], [1, 0]] has ‖o‖_∞ = 1 and
‖o‖₂ = √2 (the statement before 2026-12-08 did not name the hypothesis).

## 2 Proof

**Proposition 1.** F_k(c) − H(c_k) = (c − c_k)H1 is Hermitian with ‖(c − c_k)H1‖₂ ≤ |c − c_k| B. Weyl's inequality
(Horn & Johnson, *Matrix Analysis*, Theorem 4.3.1; for Hermitian A, E: |λ_j(A + E) − λ_j(A)| ≤ ‖E‖₂ for every j) gives
the first inequality. For the second, F_k(c) − H(c_{k+1}) = (F_k(c) − F_k(c_{k+1})) + (F_k(c_{k+1}) − H(c_{k+1})), of norm
≤ |c − c_{k+1}| B + d_k; Weyl again. The tube statement follows by substituting the enclosures; the intersection of
two sets both containing λ_j(F_k(c)) contains it. Without S3, Theorem 1 at c_k gives an index i with
λ_i(H(c_k)) ∈ [l_j, u_j], and the first inequality with j := i gives the tube for λ_i(F_k(c)). The enclosure at c_{k+1}
gives in the same way a tube for λ_{i′}(F_k(c)) with an index i′ that need not equal i, so the two tubes are
intersected only when S3 fixes i = i′ = j at both points. ∎

**Proposition 2.** By Proposition 1 with E := F_k(c) − H(c_k), λ_j(F_k(c)) ∈ [λ_j(H(c_k)) − B|c − c_k|,
λ_j(H(c_k)) + B|c − c_k|] for every j. If λ_j(F_k(c)) < σ − B|c − c_k| then λ_j(H(c_k)) ≤ λ_j(F_k(c)) + B|c − c_k| < σ, so
every index counted on the left is counted in the middle; if λ_j(H(c_k)) < σ then λ_j(F_k(c)) ≤ σ + B|c − c_k|, so
every index counted in the middle is counted on the right. For the gap statement: λ_{k+1}(H(c_k)) ≥ L and Weyl
give λ_{k+1}(F_k(c)) ≥ L − B|c − c_k|. ∎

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
μ⁻ < 0 < μ⁺ or μ⁻ > 0 > μ⁺, so |μ⁺| ≤ |μ⁺ − μ⁻| ≤ d^a(c_g) + d^b(c_g), which is then positive, and c_g is in
`defect_points`. When no grid
point of [a, b] has a defect, μ is continuous on [a, b] and a crossing lies in the run. For two levels of one scan with
certified ranks, λ_a(c) ≤ λ_b(c) for a < b at every c, and the procedure returns no crossing. ∎

**Bound (i) for B.** For every matrix A, ‖A‖₂ ≤ (‖A‖₁‖A‖_∞)^{1/2} ≤ max(‖A‖₁, ‖A‖_∞) (Horn & Johnson, Corollary 5.6.35
/ the Schur test), and ‖A‖₁ = ‖Aᵀ‖_∞; `fp.inf_norm_upper` of A and of Aᵀ bounds the row and the column sums with their
rounding. The built H1 need not be exactly Hermitian (the builder forms the (i, j) and (j, i) entries from different
monomials, `construct.hermitian_part`), so the Hermitian identity ‖A‖₁ = ‖A‖_∞ is not used. ‖H1‖₂ ≤ ‖H1_built‖₂ +
‖H1 − H1_built‖₂ is the triangle inequality; the second term is the bound `_builder_shift` already used by S1 for the
model shift (it assumes no symmetry, `docs/proofs/appA_model-shift.md`). For a sector scan H1 is the Hermitian part of
the stored block, so ‖H1‖₂ ≤ ‖H1‖_∞, and no builder shift enters: the family is defined by the stored blocks.
**Bound (ii) and Lemma 4.** ‖Σ_t b_t O_t‖₂ ≤ Σ_t |b_t|‖O_t‖₂ (triangle inequality). ‖A ⊗ B‖₂ = ‖A‖₂‖B‖₂ (singular
values of a Kronecker product are the products); Jordan–Wigner strings multiply by diagonal ±1 matrices, which
are unitary and do not change the spectral norm; ‖o‖₂ ≤ ‖o‖_∞ for a Hermitian letter (‖o‖₁ = ‖o‖_∞, Bound (i)), and
for a letter with at most one nonzero entry in each row and column ‖o‖₂ = max |o_ij| = ‖o‖_∞ (o is a partial
permutation matrix times a diagonal one). The code evaluates `inf_norm_upper` of the upper moduli of the letter,
the largest row sum only, which is ‖o‖_∞ and bounds ‖o‖₂ under the hypothesis of Lemma 4 and not in general (the
example in section 1). The letters of the three local spaces (I, S^x, S^y, S^z, S^±, c^±, n, the parity z, b^±) are
Hermitian or have at most one nonzero per row and column (section 4, part I). The float letter matrices differ
from the exact ones by a relative u per entry (one rounding of a square root), covered by the factor (1 + 4u). ∎

**Affinity defect.** For the spec family, H(c_{k+1}) − H(c_k) − Δc H1 = Σ_t e_t O_t with e_t = coef_t(c_{k+1}) −
coef_t(c_k) − Δc b_t, so by the triangle inequality and Lemma 4 the norm is ≤ Σ_t |e_t| ‖O_t‖₂; e_t is computed
*exactly* in rationals (binary64 coefficients and Δc are dyadic), so d_k = 0 whenever the coefficients are affine.
For a sector block family (the Hermitian parts of the stored blocks) the defect is
‖H_s(c_{k+1}) − H_s(c_k) − Δc H1_s‖₂ ≤ ‖·‖_∞ of the exact difference, a Hermitian matrix, which is at most the row sums
of the computed difference plus the rounding of its three operations per entry (≤ γ₃(|H_b| + |H_a| + |Δc||H1|)
entrywise, standard model). Before 2026-12-08 the stored blocks themselves were used, which are Hermitian only up to
rounding; the certificates concern their Hermitian parts (`certify` symmetrises a stored operator that is not exactly
Hermitian), so the family is now built from the same matrices. ∎

## 3 Where the code implements it

`certify_ed/sweep.py` (branch `track/new-statements`):

* `derivative_spec` (56–72): H1 from the coefficients at c₀, c₁ (declaration; the defect checks it).
* Lemma 4: `term_norm_bound` (75–83), product of `inf_norm_upper(|o|)` over the letters times (1 + 4u).
* B: `h1_norm_bound` (86–98): triangle bound (line 90 ff., `add_up`/`up`), row-sum bound plus builder shift (97),
  the smaller returned (98); in `certified_sweep` line 219 (full or U(1)-block family, with
  `certify._builder_shift(h1, states)`), line 217 for a sector block family (row-sum bound of the stored H1_s).
* Affinity defect: `affinity_defect` (112–135; exact rational e_t, |e_t| rounded up, Σ with `add_up`), used at
  line 221; `matrix_affinity_defect` (101–109) for sector blocks, used at line 266.
* Proposition 1: `tube_at` (308–336): line 322 widen = up(B·|c − c_k|); line 324 adds d_k for the right grid point;
  lines 325–326 `sub_down`/`add_up` of the certificate's outward-rounded ends; the intersection is max/min of the
  two sides. `rank_certified` is the conjunction of the grid points' flags (S3 CERTIFIED and kind 'lowest'/'all',
  for the operator scope recorded in `rank_scope`). Proposition 2's gap line: `next_level_lower_bound_at`
  (339–354), same widening.
* Lemma 3: `certified_crossing_interval` (357–418): m_< and m_> at the sample points rounded up (nextafter), the
  sample width D rounded up (387), slack = up(B·D) (388), the criterion at 389 / 391; runs and crossing intervals
  (405: a not-separated run flanked by '<' and '>').
* `certified_sweep` (172–289) builds H(c_k) and H1 from the specs (zero-leak check for a U(1) block), runs
  `certify()` at every grid point, reads the S2 enclosures (radii including the model shift, `crossings._radii`;
  for sector claims the block radii of `body["enclosures"]`), S3's status and `next_eigenvalue_lower_bound`, and
  records the family, B with its source, the defects, `exactly_affine`, the per-point hashes and `rank_scope`.
* CLI: `certify-ed sweep --model … --param … --values …` (`cli.cmd_sweep`).

Rounding directions: every widening is rounded up, every tube end outward, every margin up; the sample width
up. The certificate ends l_j, u_j are already outward (`fp.sub_down`/`add_up` in `certify.py`).

*Since 2026-12-08 (branch `docs/d62-proofs`, line numbers at its head).* Bound (i): `h1_norm_bound` (87–101) takes
max(`inf_norm_upper(H1)`, `inf_norm_upper(H1ᵀ)`) plus the builder shift (99). Sector scans: `certified_sweep`
(177–300) forms H1_s and the blocks of the defects as `construct.hermitian_part` of the stored blocks (223, 238); the
claim keeps the stored block, whose Hermitian part `certify` certifies. Proposition 1 with ranks: `tube_at` (319–351)
intersects the two grid points' tubes only when both are rank-certified (334). Lemma 3′: `certified_crossing_interval`
(372–469) adds the defects of the scans with a grid point at the right end of a sample interval to the slack (410–415,
431) and labels an interval that ends at an interior grid point without certified ranks at both neighbouring points
'not separated' (417–428). Crossings: every crossing interval carries `defect_points` (453–455), named in the
statement by `_crossing_statement` (472–489). Tests: `tests/test_sweep_e04.py` (five tests, one per change, each
failing under a single-line mutant of its change, section 4).

*Sector scans.* With `sector_fn` the scan concerns the stored block family F_k(c) = H_s(c_k) + (c − c_k) H1_s
(H_s and H1_s the Hermitian parts of V₀ᴴHV₀ and V₀ᴴH1V₀ in floating point): the ranks are ranks within the block,
S1 audits V₀ at every grid point, and the lift to the full operator (sector lift shift) is certified at the grid
points only and recorded per point; between grid points the tube is a statement about the block family. The caveat
is in the record.

**Correction (2026-11-18), complex moduli; UNVERIFIED (D-12).** Bound (ii) evaluates `inf_norm_upper(np.abs(M))` on the
letters and |b_t| on the couplings, and the affinity defect uses |Hb| + |Ha| + |dc||H1| and |diff|, all with the moduli
taken as exact. For complex data these came from `numpy.abs`, whose error is not bounded (`docs/proofs/fp_modulus-up.md`). Since 3.3.0.dev0
`sweep` takes them from `fp.modulus_up` and `fp.abs_up` (≥ the exact moduli, Lemma M there), so the bounds hold as
written. For the letters of the three local spaces the complex entries are purely imaginary, whose modulus is exact
either way. No constant changes.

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
| G (2026-12-08) | Lemma 3′ and the crossing statement on scans of diagonal families with exact rational eigenvalues, random grids for two scans, affinity defects at the grid points (jumps up to 0.3) and points without certified ranks (subset claims that omit the lowest eigenvalue): every certified relation holds for the segment families on its closed intervals, every tube contains the branch of the point it was taken from, every crossing interval has a sign change inside one pair of segment families or at a recorded defect point; adversarial: a branch that rises to a grid point where the next grid Hamiltonian jumps down, an unranked point whose enclosure holds a lower eigenvalue, a crossing made by a jump alone (10 scales each); **negative controls**: the criterion without the defects (10 of 10 detected), without the rule for unranked grid points (10 of 10), tubes intersected without ranks (216 cases) | 150 random + 30 adversarial | 0 |
| H (2026-12-08) | Bound (i) for a built H1 that is not Hermitian (random with asymmetry 10⁻¹³ and column-heavy matrices, n ≤ 12, real and complex): B ≥ ‖A‖₂ at 50 digits; **negative control**: the row sums alone are below ‖A‖₂ in 19 cases | 60 | 0 |
| I (2026-12-08) | Lemma 4's hypothesis on every letter of six local spaces (Hermitian or at most one nonzero per row and column); the letter [[1, 0], [1, 0]] outside it has ‖o‖₂ > ‖o‖_∞ | 33 | 0 |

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

## 5 Analytic cross-check

1. *TFIM field sweep.* H(h) = −J Σ σ^z_iσ^z_{i+1} − h Σ σ^x_i: H1 = −Σ σ^x_i with ‖H1‖₂ = N exactly (the eigenvalues
   of Σσ^x are −N … N), and the triangle bound Σ_i |−1|·‖σ^x‖_∞ = N is tight: the record shows B = N (= 6 for the test,
   4 for the N = 4 runs). The coefficients −h are affine in h with b = −1 exactly, so d_k = 0 for grid values whose
   differences are exact in binary64 (e.g. 0.5, 1.0, 1.5) and of order 10⁻¹⁶·N otherwise (0.3, 0.8, 1.3), as the
   runs show.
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

## 6 Status

Status: Verified under D-62 on 2026-12-08 (machine check: docs/proofs/runs/verify_E-04_19dd855.txt; independent
re-derivation: VERDICTS.md row E-04_parameter_intervals, ERROR resolved, re-derivation of the completion
AGREES-WITH-REMARKS; review: round 17). None of these is a re-derivation by an author. The record below keeps the
status labels of D-12 that held when each entry was written.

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
