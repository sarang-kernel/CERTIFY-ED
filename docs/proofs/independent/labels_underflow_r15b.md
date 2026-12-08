# Independent re-derivation, third round: the amendment of round 15b to labels_underflow.md

Fresh context, written from the amended section 1 of `docs/proofs/labels_underflow.md` at edc6aba (Corollary S4′,
"Which matrix", and the model-shift part of Corollary C12′), the cited statements (Proposition 2 of
`E-07_davis_kahan.md`, the statement section of `appA_model-shift.md`) and the code it names (`labels_hook`,
`_infinite_commutator_reason`, `construct._apply_string`, `build_bitwise`, `contributions_cross`, `hermitian_part`,
`certify._builder_shift`, the tail of `check_model_fidelity` and the operator selection and S4 loop of `certify`),
before the proofs of section 2 were read; not a human check. UNVERIFIED (D-12). The text below is the re-derivation as
written; what was done with each remark is in section 6 of `docs/proofs/labels_underflow.md`.

## 1. What each amended part claims, and what it needs

### 1.1 Corollary S4′, "Which matrix" paragraph

For an exact-symmetry record written by `certify`, the flag `commutation_certified` (which a CERTIFIED label needs
through Proposition 7) is set only if [A_rec, diag(s)] = 0, where A_rec is the matrix whose cluster the record
describes:

- (a) A_rec = H, the declared model, when eps_s3 > 0 (S1 CERTIFIED, no sector audit). Then the code requires both:
  - `commutes_diagonal(Href, s)`, and
  - `not contributions_cross(spec, claim.states, s)`.
- (b) A_rec = Href when there is no producer operator and eps_s3 = 0.
- (c) Otherwise A_rec = op, the operator used for the bounds, after `certify`'s symmetrisation. This includes a
  producer matrix that S1 did not certify.
- If there is no stored matrix, the commutation is not certified.

The central sub-claim: if no nonzero contribution of the spec joins two states with different s, then [H, diag(s)] = 0
exactly.

Hypotheses this needs:

- **S4-H1.** eps_s3 > 0 holds exactly when S3/S4 concern H. This requires S1's `model_shift_bound` to be > 0 whenever
  Href ≠ H_spec. It also requires the value to be a non-negative real number.
- **S4-H2.** `contributions_cross` enumerates every monomial that contributes to H, including anything `_finalize`
  adds.
- **S4-H3.** `sdiag` is indexed in the order of `claim.states`, the same order used to build Href.
- **S4-H4.** leak = 0 for the declared model, so that H on `states` is the invariant restriction.
- **S4-H5.** The cluster certificate (S4 with eps_s3) is a certificate for H. Proposition 7's own hypotheses also
  apply.

### 1.2 Corollary C12′, model-shift part

When σ = eps_s3 > 0, `labels_hook` passes

  c′ = add_up(c, mul_up(2σ, s̄)) ≥ ‖[H, S]‖₂,

with:

- A = `hermitian_part`(s4_ref) and s4_ref = Href;
- c = `commutator_bound`(A, S)['bound'] ≥ ‖[A, S]‖₂ (Lemma K);
- s̄ = max(`inf_norm_upper`(S), `inf_norm_upper`(S^H));
- a σ that is NaN, negative or non-real taken as +∞;
- the term recorded separately.

With σ = 0, c is passed unchanged.

Hypotheses this needs:

- **C-H1.** ‖H − A‖₂ ≤ σ, imported from Appendix A (Lemmas A1–A3, Theorem A4).
- **C-H2.** c ≥ ‖[A, S]‖₂, or c = +∞.
- **C-H3.** `inf_norm_upper` returns a binary64 upper bound, so that `float()` does not round it down.
- **C-H4.** fp operations are round-to-nearest, and `mul_up`/`add_up` step up once.

For Proposition 2 to then apply to H, it also needs:

- **C-H5.** H Hermitian.
- **C-H6.** J_c contains H's cluster eigenvalues.
- **C-H7.** sep, γ₀ and the residual quantities s, η are measured for H (shrunk by the model shift).

## 2. Own proofs

### 2.1 Commutator inequality

Write E = H − A. Then [H, S] = [A, S] + ES − SE, so

  ‖[H, S]‖₂ ≤ ‖[A, S]‖₂ + 2‖E‖₂‖S‖₂ ≤ c + 2σ‖S‖₂.

This needs only C-H1 and C-H2. No Hermiticity is needed for the inequality itself.

Optional sharpening: [E, S] = [E, S − tI] for every scalar t, so ‖S‖₂ may be replaced by min_t ‖S − tI‖₂. For
Hermitian S that is (q_max − q_min)/2, which halves the term for S^z-like operators.

### 2.2 Norm of S

‖S‖₂² = ρ(S^H S) ≤ ‖S^H S‖_∞ ≤ ‖S^H‖_∞‖S‖_∞ = ‖S‖₁‖S‖_∞. Hence ‖S‖₂ ≤ √(‖S‖₁‖S‖_∞) ≤ max(‖S‖₁, ‖S‖_∞).

Since ‖S‖₁ = ‖S^H‖_∞, we get s̄ ≥ ‖S‖₂, given C-H3.

### 2.3 Rounding directions

- **σ.** `upper_float` gives σ ≥ eps_s3, or +∞.
- **2σ.** Multiplication by 2 in binary64 is exact, including subnormals, unless it overflows to +∞. Either way it is
  ≥ 2·eps_s3.
- **mul_up(x, y), x, y ≥ 0.** If RN(xy) ≥ xy we are done. If RN(xy) < xy, then xy lies strictly between RN(xy) and its
  successor, so nextafter(RN(xy), +∞) > xy. This also holds when RN underflows to 0 (the successor is 2⁻¹⁰⁷⁴) and for
  subnormal results. Overflow gives +∞, and nextafter(+∞, +∞) = +∞.
- **add_up(c, t).** The same argument applies. If c = +∞ the result is +∞.
- **Combination.** c′ ≥ c + 2σs̄ ≥ ‖[H, S]‖₂.
- **The s̄ = 0 branch** (term set to 0). Since s̄ is an upper bound in any range, s̄ = 0 implies S = 0, so [H, S] = 0
  for any σ, including σ = +∞. This branch also avoids ∞·0 = NaN. Correct.

### 2.4 No crossing contribution implies the declared model commutes

1. H_ij is the exact sum over all monomials mapping j to i of t = c·f₁⋯f_L·(±1).
2. A monomial is zero exactly when c = 0 or some f_ℓ = 0. Exact products of nonzero reals are nonzero.
3. In `_apply_string`, `ok` is false exactly when a letter leaves the local range or the stored f̂_ℓ = fl(f_ℓ) is 0.
   The local amplitudes are 1/2, √k, or ±1 signs, so fl(f) = 0 if and only if f = 0. `contributions_cross`
   additionally skips c == 0. So it visits exactly the nonzero monomials, independent of the computed `amp`.
   Underflow, rounding and cancellation in the build therefore cannot hide one.
4. If none of them joins s_i ≠ s_j, then H_ij is an empty sum, so 0, whenever s_i ≠ s_j.
5. Then ([H, diag(s)])_ij = H_ij(s_j − s_i) = 0 for all i, j.

This holds under S4-H2, S4-H3 and S4-H4. Two points about S4-H2:

- If `_finalize` only adds H^H ("+h.c.") or diagonal terms, the conclusion survives, because the crossing relation is
  symmetric and diagonal entries never cross.
- Anything else `_finalize` adds (a user matrix, a basis map) is not covered.

The test is sound but incomplete. Contributions that cancel exactly in the declared model are reported as crossing.
That is conservative.

### 2.5 Choice of s4_ref

Note first that `op` is symmetrised as (opm + opm^H)/2 before s4_ref is chosen. That symmetrised matrix is exactly
Hermitian: entry (j,i) = fl((b + ā)/2) = conj(fl((a + b̄)/2)). So `hermitian_part`(op) = op after the exact binary64
conversion, and the narrow-format question does not arise.

Paths:

1. **claim.operator None, Href present, S1 CERTIFIED (built).** eps_s3 = Δ_b > 0, s4_ref = Href. The cluster is of H.
   The labels use A = fl(Ĥ) with σ = Δ_b ≥ ‖fl(Ĥ) − H‖₂ (Lemma A3). The exact path uses `commutes_diagonal`(Href) plus
   `contributions_cross`. Consistent.
2. **Producer matrix compared, S1 CERTIFIED, no audit.** eps_s3 = up(‖D‖ + Δ_b) ≥ Δ_b, s4_ref = Href, not Hp. σ ≥ Δ_b
   ≥ ‖H − A‖₂ holds a fortiori. Consistent.
3. **Producer matrix compared, S1 FAILED / INCONCLUSIVE / NOT_CHECKED.** eps_s3 = 0, s4_ref = op (symmetrised producer
   matrix), and the cluster is of op. Consistent.
4. **Probes (or a black-box matvec), S1 CERTIFIED.** op = Href (or SpecOperator) and eps_s3 = Δ_b. s4_ref = Href, or
   None if Href is absent (SpecOperator is not a matrix), giving NOT-CHECKED. Consistent. The producer matrix is never
   used here.
5. **Probes / black box, S1 not CERTIFIED.** op = claim.operator, eps_s3 = 0, s4_ref = op if it is a matrix, else
   None. Consistent.
6. **Matrix-free / SpecOperator without Href.** s4_ref = None: NOT-CHECKED, okc False. Conservative.
7. **Sector audit.** eps_s3 = 0 by construction.
   - claim.operator None: s4_ref = Href = op.
   - Otherwise: s4_ref = op (the producer block, or Href under probes).
   
   The cluster is of that block. Consistent, with the wording caveat in R-6.

## 3. Attempts to break the claims

### 3.1 Can c′ fall below ‖[H, S]‖₂?

Given C-H1, no (section 2.3). C-H1 fails in the underflow range. This is a real gap inherited from Appendix A.

Causes:

- (i) Lemma A1 is a purely relative model |Ĥ − H|_ij ≤ γ(|H|abs)_ij. A monomial that underflows has absolute error |t|
  > γ|t|.
- (ii) In `_builder_shift`, `row * col` underflows. For row = col = 2⁻⁵²⁰ the product loses precision; for 2⁻¹⁰⁰² it
  is 0, giving Δ_b = up(0).
- (iii) `abs_matvec` itself underflows.
- (iv) In `hermitian_part`, /2 is inexact for subnormal sums, so Lemma A2's "one rounding" is not relative there.

Concrete case (two-site spin-½):

- Terms: J·S^z₀S^z₁ with J = 2⁻¹⁰⁰⁰, and K·S^x₀ with K = 2⁻¹⁰⁷⁴.
- K·(1/2) = 2⁻¹⁰⁷⁵ rounds to 0 (ties to even). So Href = diag(±2⁻¹⁰⁰²) exactly, and row = col = 2⁻¹⁰⁰².
- row·col → 0, so Δ_b = 0 if up(0) = 0.
- With an approximate symmetry S = S^z_tot: [A, S] = 0, and σ = 0 gives c′ = c.
- If Lemma K returns c = 0 for this exactly commuting diagonal pair, then c′ = 0 < ‖[H, S]‖₂ ≈ 2⁻¹⁰⁷⁵.

Whether an actual violation occurs depends on how tight c is. The proof step fails regardless. With σ > 0 the failure
needs the whole operator at scale ≲ 2⁻⁵¹¹. Mixed scales (J ≈ 1, K tiny) are covered, because Δ_b ≫ K.

### 3.2 Can certify pass a matrix or σ that does not match the clusters?

All S1 paths in section 2.5 are consistent when eps_s3 is a non-negative real number. There are two gaps.

**3.2a Gate inconsistency for NaN or negative eps_s3 (real, latent).**

- `certify` tests `eps_s3 > 0`, which is False for NaN or negative values.
- `labels_hook` maps the same NaN or negative value to σ = +∞.
- With a producer matrix certified by S1 and such a model shift, s4_ref = op (the producer matrix) while S3/S4
  "concern the declared model" with that shift.
- The exact path then skips `contributions_cross` and tests commutation on the producer matrix.
- NaN arises with op None and a non-finite coupling: the S1 tail shown certifies without a finiteness check.
- NaN or negative values arise if gamma(width) ≥ 1. That needs n_terms·2^Lmax ≥ 2⁵³, for example a parity or string
  term of ≥ 53 letters in a small sector. The result is inf/(1 − inf) = NaN, or a negative g, depending on `fp.gamma`,
  which I did not see.
- A negative eps_s3 would also narrow S3 counts. That is beyond these corollaries but is the same root cause.

**3.2b σ = 0 when Href ≠ H (inherited from 3.1).**

S1 then states Δ = 0, eps_s3 = 0, and the clusters are formally of Href. The label records are correct for Href but
are presented, through S1/Theorem A5, as statements about the declared model.

### 3.3 Can contributions_cross miss a nonzero contribution or mis-report?

Within S4-H2 it cannot miss one (section 2.4). Remaining issues:

- **`_finalize` (unseen).** Real only if it adds terms beyond the adjoint or diagonal.
- **Leaking contributions.** These are ignored by design, which is fine because S1 must be FAILED on leak. However,
  `build_bitwise`'s leak test is
  - masked by `amp != 0`, so an underflowed amp hides a leak, and
  - accumulated as |amp|². amp ≈ 1e-170 squares to 0, giving leak = 0 although H leaks.
  
  So S4-H4 can fail while S1 is CERTIFIED. This is real, and outside the two corollaries but premised by them.
- **Exact cancellation in the declared model.** It is reported as crossing, so the result is NOT-CERTIFIED. This is
  sound. The note's parenthetical "the contributions cancel or underflow in the build" is then inaccurate, because the
  cancellation is exact. This is a wording issue.
- **The `crosses` cache.** It is keyed by name and computed only after okc is True on the same s4_ref. The note's
  "Href commutes with S" is therefore true when it is printed. Covered.
- **NaN in sdiag.** NaN ≠ NaN reports a crossing. Conservative.

### 3.4 Is an exact label still certified for a matrix that does not commute?

For eps_s3 > 0, no. Under the hypotheses, `contributions_cross` gives [H, S] = 0 exactly.

Yes, via 3.2b. In the example of 3.1, take S^z_tot as an exact symmetry:

- Href is diagonal, so it commutes.
- eps_s3 = 0, so `contributions_cross` is skipped, and the label is CERTIFIED.
- Meanwhile S1 asserts Δ = 0 to H. Yet H couples |↑↑⟩ ↔ |↓↑⟩ (S^z_tot 1 vs 0) with strength 2⁻¹⁰⁷⁵, so H's
  eigenvectors are rotated by about 2⁻⁷⁴ out of the S^z eigenspaces.

The same occurs through 3.2a with NaN or negative eps_s3. This is exactly the underflow scenario the amendment
targets, defeated by gating on σ > 0.

### 3.5 σ NaN, negative, infinite, or S = 0

- **In `labels_hook`.**
  - NaN or negative σ becomes +∞, then term = +∞ (unless S = 0), then c′ = +∞, and the record is not certified.
    Covered.
  - Infinite σ: covered in the same way.
  - S = 0: term 0, correct (section 2.3).
  - A NaN in S makes `commutator_bound` see a non-Hermitian S and return c = +∞. Python's max(finite, nan) could drop
    a NaN norm, but c is already +∞. Covered.
- **Minor reason-text issue.** If c and the term are finite but add_up overflows, `_infinite_commutator_reason`
  reports "the model-shift term is +inf", which is the wrong cause. Wording only.
- **In `certify`.** NaN or negative eps_s3 is not covered; see 3.2a.

### 3.6 Hermiticity of the declared model (C-H5)

Lemma A2's identity Ĥ − H = (E + E^H)/2 assumes H_spec = H_spec^H. On the op-None path, S1 certifies without checking
that the spec is Hermitian. If the spec lacks "+h.c.", `hermitian_part` symmetrises silently: σ does not bound ‖H −
A‖₂, and Proposition 2 does not apply to H. This is a real gap unless ModelSpec validation enforces Hermiticity, which
I could not see.

## 4. Verdicts

**Corollary S4′, "Which matrix": AGREES-WITH-REMARKS.** The path analysis and the contributions argument are correct.
The gate on eps_s3 > 0 inherits the Appendix A underflow gap (R-1, R-2) and the NaN/negative inconsistency (R-3).

**Corollary C12′, model-shift part: GAP.** The inequality and the rounding directions are correct. But the premise ‖H
− A‖₂ ≤ σ, imported from Appendix A, is not valid "in any range", so c′ is not guaranteed to bound ‖[H, S]‖₂ when the
operator scale underflows (R-1).

Remarks:

- **R-1.** Appendix A ignores underflow. Lemma A1/A2 need an absolute term, roughly ≤ (m·L_max + 1)·2⁻¹⁰⁷⁴ per entry,
  times n for the norm. `_builder_shift` should compute √row·√col (or scale) instead of √(row·col). Without this, σ
  can be 0 or too small for operators at scale ≲ 2⁻⁵¹¹.
- **R-2.** Gate `contributions_cross` on "spec is not None and S1 CERTIFIED and no audit" rather than on eps_s3 > 0.
  Then an underflowed σ = 0 cannot bypass the check (example in 3.4).
- **R-3.** Validate S1's `model_shift_bound` once in `certify`: upper_float, with NaN or negative becoming +∞, before
  both the s4_ref selection and eps_s3. This keeps `certify` and `labels_hook` on the same branch. Also guard
  gamma(width) for width·u ≥ 1.
- **R-4.** State and enforce that `_finalize` adds only adjoint or diagonal contributions, or enumerate its additions
  in `contributions_cross`.
- **R-5.** Fix the leak test in `build_bitwise`: use the `ok` flags or a count of leaving monomials rather than
  Σ|amp|² over amp ≠ 0. Underflow currently hides leaks that S4′ and Appendix A assume are absent.
- **R-6.** Make "S1 adds a model shift σ > 0" read "eps_s3 > 0" in both corollaries. For sector claims eps_s3 = 0 even
  though S1's shift is positive, and the matrix is then the producer or spec block.
- **R-7.** Add H_spec = H_spec^H (and a check on the op-None path) to C12′'s and Appendix A's hypotheses. Lemma A2 and
  Proposition 2 need it.
- **R-8.** C12′ also needs J_c, sep/γ₀ and the residual quantities to be those of H (enlarged and shrunk by eps_s3).
  Name this explicitly as a hypothesis delivered by S4.
- **R-9.** Require `inf_norm_upper` to return binary64 (or round its result upward). Then `float()` in `labels_hook`
  cannot round s̄ down.
- **R-10.** Optional sharpening: replace s̄ by an upper bound on min_t ‖S − tI‖₂, for example (q_max − q_min)/2 for
  diagonal S. This halves the model-shift term.
- **R-11.** Wording fixes in records:
  - The crossing note should allow for exact cancellation in the declared model.
  - `_infinite_commutator_reason` misattributes an overflow of add_up(c, term) to the term.
  - `commutation_checked_on` should say "declared model (spec contributions)" when `contributions_cross` was used.
