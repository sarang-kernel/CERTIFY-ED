# Independent re-derivation, sixth round: the second amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its second amendment, the
remarks of the fifth round, and the code it names, without the proofs of section 2; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with each remark is in `docs/proofs/VERDICTS.md`
and in section 1 of `docs/proofs/appA_model-shift.md`.

**Review of the section 1 amendment (CERTIFY-ED, model shift in any range)**

**1. Changed or added clauses**

- **F-1.** Lemmas A1 to A3 hold as first written where no product of the build, of `hermitian_part` or of
  `_builder_shift` underflows "or overflows".
- **F-2.** "(Lemma A3 uses the average form of the first sentence of Lemma A2, not its display)".
- **F-3.** In branch (a), Δ_builder "is the expression of 3.3.1, bit for bit". This replaces "the value of Lemma A3".
- **F-4.** Lemmas A1′ to A3′ assume finite couplings and a finite build, with every product and sum of H_ref and of
  `hermitian_part` finite. Where the build is not finite, Δ_builder = +∞.
- **F-5.** `build_bitwise` and `SpecOperator` form the same products through `_apply_string`. Both keep exactly the
  monomials with `ok & (amp != 0)`. A product that overflows gives an infinite modulus in `abs_matvec`: one component
  is infinite, the other is nan from the exact ±0, and `modulus_up` returns +∞.
- **F-6.** An entry of H_ref, or a sum in `hermitian_part`, that overflows has modulus at least Ω/2 before its last
  rounding. So r̂ and ĉ exceed 2⁵¹², fl(r̂ĉ) is not finite, and branch (c) applies. This replaces the former open
  condition.
- **F-7.** The couplings are checked finite in `certify` through the hash. Where `_builder_shift` is called otherwise,
  finiteness is a hypothesis.
- **F-8.** The probe override acts "after it has formed the statements". The gap, spectrum and truncation records stay
  in the certificate, as an open item.
- **F-9.** The directed-step list is extended to `add_up`, `sub_down`, `mul_up`, `mul_down`, `div_up`, `umin_term` and
  `up`. The factor 1 + 8u of `up` covers one rounding of a normal result.
- **F-10.** `_apply_string` multiplies the rightmost letter first. f̂₁ is the amplitude of the letter that acts first.
- **F-11.** "`check_model_fidelity`, the first statement, hashes the spec". The nan comes from "an infinite component
  and the exact ±0 of NumPy's complex multiply".
- **F-12.** A spec with a non-finite coupling has no H_spec. Δ_builder is then +∞ when that coupling has a monomial on
  `states`, and may be finite when every monomial of it vanishes there.
- **F-13.** The eps_shift scan applies "for a claim with finite values".
- **F-14.** The new INCONCLUSIVE list:
  - S2, and "with the same reason code" S3 (lowest, window and all claims with enclosures, plus the C-02 count), S4
    and S8 with enclosures, and S7 for lowest and all claims with enclosures.
  - Without enclosures, S3 is NOT_CHECKED or INCONCLUSIVE, and S4 and S8 are NOT_CHECKED.
  - Deleted: "and no statement is certified from it", and the sentence on S3 subset, S5, S6, S7 window and the earlier
    S3/S7 branches.
- **F-15.** A claim with non-finite values gets no enclosure and no scan. S2 and S3 are INCONCLUSIVE for it.
- **F-16.** The records formed with the shift (S7 intervals, gap records, exported radii) use `add_up` and `sub_down`.
  The sentence "Elsewhere … only …" is deleted.

**2. Re-derivation per item**

**F-1.**
- True for products: overflow breaks the relative model.
- Incomplete: a sum of the build, or the sum in `hermitian_part`, can also overflow. "Product" does not cover it.
- The operations inside `modulus_up` (x², y², sum, sqrt, scaling) are still not named. Lemma M (`fp_modulus-up.md`) is
  not in the D-12 list.
- The upper side of the A1 factor (1 + γ) is not covered by `modulus_up`, which allows up to 12u relative error.
  Soundness only needs the lower side (m ≥ |z|), so this is harmless.
- Verdict: AGREES-WITH-REMARKS.

**F-2.**
- With the max display, entries are bounded by γ max(a_ij, a_ji) ≤ γ(a_ij + a_ji). That gives 2γ√(rc), a factor 2 too
  weak. So the display does not give A3.
- The average form gives γ√(rc) only by this route: ‖(|E| + |E|ᵀ)/2‖₂ ≤ ‖|E|‖₂ ≤ √(‖E‖₁‖E‖∞). This uses monotonicity
  of ‖·‖₂ on nonnegative matrices and ‖Aᵀ‖₂ = ‖A‖₂.
- Applying A3's first sentence directly to the averaged matrix gives γ(r + c)/2, which is larger than γ√(rc) by AM-GM.
- The rounding of `hermitian_part` fits in W = m + 2L_max + 2.
- The parenthetical is true but does not name the route.
- Verdict: AGREES-WITH-REMARKS.

**F-3.**
- Line 494 matches up(γ̂ √fl(r̂ĉ) / fl(1 − γ̂) · (1 + 4u)) in structure.
- The 3.3.1 expression is not shown, so "bit for bit" is a condition. It is not stated as one.
- γ̂ = `gamma(W)` ≥ γ_W is also unshown.
- Verdict: AGREES-WITH-REMARKS.

**F-4.**
- The hypotheses are strengthened: finite couplings, and `hermitian_part` included.
- "Where the build is not finite, Δ_builder = +∞" fails for a monomial that overflows and maps outside `states`.
  `SpecOperator` drops it (`index_of`, line 298), so r̂ can stay finite. The claim then rests on the leak check (see
  section 5).
- `_finalize` (line 213) is not shown. It is a condition, not stated.
- Verdict: AGREES-WITH-REMARKS.

**F-5.**
- "Same products, same mask" is shown at lines 193–194 and 294–295, both through `_apply_string`. True.
- The mechanism is false as a universal. NumPy multiplies complex numbers by the plain formula (a + bi)(x + yi) = (ax
  − by) + (ay + bx)i, after upcasting the real factor to complex.
- A coupling (c, 0) times f gives (cf, c·0 + 0·f) = (±∞, 0) at the overflowing step. If that step is the last one, the
  other component is exactly 0, not nan.
- One more multiplication gives (±∞, nan).
- A second further multiplication gives (∞·h − nan·0, …) = (nan, nan). `modulus_up` then returns nan, not +∞ (fp line
  282).
- The conclusion survives. `np.max` propagates nan, rc is +∞ or nan, branch (c) is taken, and line 495 returns +∞.
- That NumPy's complex multiply has no C99 Annex G recovery is itself an unshown condition.
- Verdict: ERROR. The wording is false; the conclusion holds.

**F-6.**
- An overflowing addition of two finite operands needs one operand of modulus at least Ω/2.
- Every partial sum is bounded by (1 + γ) Σ|amp̂|.
- The computed nonnegative sums r̂ and ĉ are at least (1 − γ) Σ modulus_up(amp̂). So r̂, ĉ ≥ about 2¹⁰²² > 2⁵¹², and
  r̂ĉ overflows.
- The same entry lies in row i and in column j, so ĉ is covered too.
- The same argument holds for `hermitian_part`, provided it forms H + Hᴴ before halving. Its code is not shown; this
  is a condition, not stated.
- "Modulus of at least Ω/2 before its last rounding" should say the larger operand of the overflowing addition.
- Verdict: AGREES-WITH-REMARKS.

**F-7.**
- `canonical_json` uses `allow_nan=False` (spec line 52), which raises for nan or infinity. `_coeff_to_json` emits
  real floats (lines 36–40).
- Three facts are not shown: that `to_dict` uses `_coeff_to_json` for couplings, that `certify` calls
  `check_model_fidelity` before any `_builder_shift`, and that the exception is not caught.
- None of the three is stated as a condition.
- `variational` calls `_builder_shift` (line 286) before `spec.sha256()` (line 288). This is consistent with
  "hypothesis elsewhere"; the spec is refused afterwards.
- Verdict: AGREES-WITH-REMARKS.

**F-8.**
- Lines 2109–2117 change statements only. The records do stay.
- The open item lists the gap, spectrum and truncation records but omits others that also stay:
  - `enclosures` (`enc.to_records()`, line 2127);
  - `kato_temple`;
  - the exported `radius` and `existence_radius` arrays.
- FAILED statements formed under a failed probe also stay; they are unreliable as well.
- That the override sits on every return path is not shown and not stated as a condition. This was part of the
  previous R-4.
- Verdict: AGREES-WITH-REMARKS.

**F-9.**
- `up` is `x·_GUARD + 0.0`. `_GUARD` = 1 + 8u is not shown; the comment at line 492 is consistent with it.
- For a normal x, fl(x(1 + 8u)) ≥ x(1 + 6u), which covers one rounding.
- For eps_shift = up(e + shift), a subnormal sum is exact, so "at least the exact sum" holds.
- The list omits several steps the section relies on:
  - `gamma` (γ̂ ≥ γ_W);
  - `modulus_up` (Lemma M);
  - `upper_float` (inside `umin_term`);
  - `_builder_underflow_terms`.
- Verdict: AGREES-WITH-REMARKS.

**F-10.**
- Lines 154 and 169 confirm the order: amp starts at coeff and is multiplied first by op[L−1].
- The builder paragraph still writes t̂ = fl(⋯fl(fl(c·f̂₁)·f̂₂)⋯) with f_ℓ the amplitude of letter ℓ (o₁ … o_L). That
  is the opposite order. The two paragraphs conflict.
- The "digit of s" is the digit of the current, shifted state (lines 158 and 171), not of the input state. This
  matters when letters repeat a site. It is not addressed.
- Neither point affects the γ bound.
- Verdict: AGREES-WITH-REMARKS.

**F-11.**
- "The first statement" is supported only indirectly: line 1344 reads S1 as `statements[0]`. The ordering itself is
  not shown.
- The nan wording has the defect of F-5.
- Verdict: AGREES-WITH-REMARKS.

**F-12.**
- (∞ + 0i)(f + 0i) has modulus ∞ or nan. Either way branch (c) returns +∞, provided the monomial maps a state of
  `states` into `states`.
- A monomial that leaves `states` is dropped by `SpecOperator`, so Δ_builder can be finite. That case is a leak.
- n == 0 returns 0 (line 478); this is covered by "vanishes there".
- "Has a monomial on `states`" should read "has a monomial mapping a state of `states` into `states`".
- Verdict: AGREES-WITH-REMARKS.

**F-13.**
- Line 1366 checks `not nonfinite`, and `nonfinite` includes non-finite eigenvector columns (line 1357). "Finite
  values" should name the vectors too.
- Verdict: AGREES-WITH-REMARKS.

**F-14.**

Status claims:
- S2 is INCONCLUSIVE via lines 1473–1474, in the branch with eigenvectors. The S2 branch for X = None (line 1390) is
  not shown, and the gate at line 1380 comes first.
- S3 is INCONCLUSIVE via line 1510, after the gate.
- C-02 is INCONCLUSIVE only after the checks at lines 1547–1558. Each of those gives NOT_CHECKED first: inertia
  disabled, no matrix, or dimension too large.
- S4: line 1694 (FP_GUARD_RANGE) precedes line 1702. With `eigenspaces == "none"`, S4 is NOT_CHECKED even with
  enclosures (line 1699).
- S7: line 1916 (FP_GUARD_RANGE) precedes line 1921.
- S8: line 1982 (FP_GUARD_RANGE) precedes line 1990.

So "with the same reason code" is false for S4, S7 and S8 when guard-range findings co-occur. The status is still
never CERTIFIED on the paths shown.

Deleted text:
- The deleted "no statement is certified from it" was the completeness claim. The section no longer says what S3 for a
  subset claim, S5, S6, S7 for a window claim, and any later statement do under UNDERFLOW_RISK.
- Deleting unshown claims answers the previous R-12. But the narrowing is not stated.

Verdict: ERROR on the reason code; GAP on the deletion.

**F-15.**
- True at lines 1382 and 1506, after the gates.
- S4 and S8 with enc = None are NOT_CHECKED (lines 1699 and 1987) when there are no guard-range findings. This is not
  stated.
- Verdict: AGREES-WITH-REMARKS.

**F-16.**
- The gap records use `add_up(enc.radius, eps_s3)` (line 1643), and the S7 records use `eps_s3` (lines 1896, 1906,
  1911). The relation of `eps_s3` to `eps_shift` is not shown.
- `intervals_from_enclosure` is not shown, so the `sub_down` claim is unverified. The initial value of `window` is not
  shown either.
- Exported radii: line 2155 sets `_shift = 0` when `eps_shift` is not finite. With Δ_builder = +∞, which F-4 and F-6
  now produce by design, or with `e is None` (line 1350), the radii are exported without the shift. Line 2145 says the
  sector radii "include the certified shift".
- Verdict: GAP.

**3. Previous remarks**

- **R-1.** Partly resolved.
  - First part: resolved (F-3).
  - "Or overflows": added for products only, not for sums.
  - `modulus_up` operations: open.
- **R-2.** Resolved. The shown code confirms both facts.
- **R-3.** Resolved (F-6), with `hermitian_part` code as an unstated condition.
- **R-4.** Partly resolved.
  - The records are stated as an open item, but the list is incomplete.
  - Placement on every return path and the correctness of `probe_float_environment` are not stated as conditions.
- **R-5.** Resolved.
- **R-6.** Partly resolved.
  - Rightmost-first: resolved.
  - Digit of the current state: open.
  - Builder paragraph: now inconsistent.
- **R-7.** Open. The Hypothesis H paragraph is unchanged and `"audit_space" in ev` (line 547) is not mentioned.
- **R-8.** Partly resolved. The wording is replaced, but with the F-5 defect. The three conditions (`to_dict`, call
  order, uncaught exception) are not stated.
- **R-9.** Resolved, as a stated condition (F-12), needing the refinement in R-12 below.
- **R-10.** Resolved by restriction (F-13, F-15).
- **R-11.** Resolved for status. A new reason-code error is introduced (F-14).
- **R-12.** Partly resolved. The unshown S3/S5/S6/S7 claims are deleted, not conditioned. Still unconditioned: `_gate`
  statuses, `UNDERFLOW_THRESHOLD`, `underflow_scan`, `_NORMAL_MIN`, `_GUARD`, and "S6 uses no floating point" (F-8).
- **R-13.** Partly resolved. "Only" is dropped. The `eps_s3` relation, the initial value of `window`,
  `intervals_from_enclosure` and the existence radii remain unshown and unconditioned.
- **R-14.** Resolved by statement (F-2). The route is not named.

**4. Meaning and hypotheses**

- Lemmas A1–A3, A1′–A3′, A4 and A5 are unchanged in text.
- The F-1 domain narrows A1–A3. This is legitimate.
- Finite-build hypothesis: kept and strengthened (couplings, `hermitian_part`).
- Finite-coupling hypothesis: kept. The former false fallback ("the nan it gives is returned as +∞") is replaced by a
  correct condition.
- "A build that is not finite gives branch (c)": kept and extended to sums. It is false for an overflowing monomial
  that leaves `states` (F-4).
- INCONCLUSIVE list: S4 and S8 narrowed to "with enclosures", which is correct. Scope is restricted to finite claims,
  which is correct.
- Two items were dropped beyond wording, with no replacement:
  - the global claim "no statement is certified from it";
  - the account of the other statements.

  This is a change of meaning.

**5. Attempts to break the new claims**

- **F-5 broken.** Overflow in the last multiplication gives (±∞, 0). Two or more later multiplications give (nan,
  nan), and `modulus_up` returns nan. The branch (c) conclusion survives through nan propagation.
- **Leak with overflow.** A monomial whose amplitude becomes (nan, nan) and that leaves `states` gives `leak2 = nan`
  (line 204), so leak is nan.
  - `leak > 0` is false for nan (sweep line 231).
  - The Leak paragraph promises a positive leak.
  - Δ_builder stays finite, since `SpecOperator` drops the monomial.
  - The lines after 215 and S1's leak test are not shown.
- **F-14 broken.** The reason code is FP_GUARD_RANGE, not UNDERFLOW_RISK, for S4, S7 and S8 when guard-range findings
  co-occur. S4 is NOT_CHECKED with enclosures under `eigenspaces="none"`. C-02 is NOT_CHECKED under the inertia,
  matrix or size checks.
- **F-16 broken.** An infinite eps_shift is exported as 0 (line 2155).
- **F-6 holds,** under the unshown form of `hermitian_part`.
- **F-12 holds** only for monomials mapping into `states`.
- **Outside the amendment.** Line 496 assumes W·u < 1/2, which section 1 never states. If W·u ≥ 1, then 1 − ν ≤ 0,
  g_up and G are negative, and branch (b) can return a negative value. This needs n_terms·2^{L_max} ≥ 2⁵³.

**6. Verdicts**

- F-1: AGREES-WITH-REMARKS
- F-2: AGREES-WITH-REMARKS
- F-3: AGREES-WITH-REMARKS
- F-4: AGREES-WITH-REMARKS
- F-5: ERROR (mechanism false; conclusion holds)
- F-6: AGREES-WITH-REMARKS
- F-7: AGREES-WITH-REMARKS
- F-8: AGREES-WITH-REMARKS
- F-9: AGREES-WITH-REMARKS
- F-10: AGREES-WITH-REMARKS
- F-11: AGREES-WITH-REMARKS
- F-12: AGREES-WITH-REMARKS
- F-13: AGREES-WITH-REMARKS
- F-14: ERROR (reason code) and GAP (deletion)
- F-15: AGREES-WITH-REMARKS
- F-16: GAP

Overall: GAP. No bound in the lemmas is shown false. Two descriptive claims are false, one deletion changes meaning,
and exported radii drop an infinite shift.

**Remarks**

- **R-1.** Replace the overflow mechanism (F-5, F-11) with: the overflowing component is ±∞ and the other is exactly
  0. Each later multiplication gives (±∞, nan), then (nan, nan). `modulus_up` returns +∞ or nan, `np.max` propagates
  nan, and branch (c) returns +∞. Name as a condition that NumPy's complex multiply is the plain formula.
- **R-2.** An overflowing monomial that leaves `states` can give leak = nan, and `leak > 0` is false for nan. Name the
  S1 leak test and the lines after 215 as conditions, or test `not (leak == 0)`. Exclude this case from "where the
  build is not finite, Δ_builder = +∞", or route it through the leak.
- **R-3.** In F-14, drop "with the same reason code" or qualify it. FP_GUARD_RANGE precedes UNDERFLOW_RISK for S4
  (line 1694), S7 (line 1916) and S8 (line 1982). S4 is NOT_CHECKED with `eigenspaces="none"`.
- **R-4.** The C-02 count is INCONCLUSIVE only after the NOT_CHECKED branches at lines 1547–1558. The gates (lines
  1380, 1504, 1913, 1980) precede all branches. State this.
- **R-5.** The deletion of "no statement is certified from it" narrows the claim. Say explicitly that the status of S3
  for a subset claim, S5, S6, S7 for a window claim, and later statements under UNDERFLOW_RISK is not covered. Or
  restore the claims as conditions.
- **R-6.** F-16: name as conditions the relation of `eps_s3` to `eps_shift`, `intervals_from_enclosure`, the initial
  value of `window`, and `existence_radius`. Line 2155 exports radii without the shift when eps_shift is +∞, contrary
  to line 2145. Export +∞ or state it.
- **R-7.** F-8: the records that stay after a failed probe also include `enclosures`, `kato_temple` and the exported
  arrays. Placement on every return path is a condition.
- **R-8.** F-1: add sums of the build and of `hermitian_part`, and the operations inside `modulus_up` (Lemma M), to
  the domain and conditions.
- **R-9.** F-2: name the route, ‖(|E| + |E|ᵀ)/2‖₂ ≤ ‖|E|‖₂. Row and column sums of the average give only (r + c)/2.
- **R-10.** F-9: add `gamma`, `modulus_up`, `upper_float` and `_builder_underflow_terms` to the list. State the values
  of `_GUARD`, `UNDERFLOW_THRESHOLD` and `_NORMAL_MIN`, and the behaviour of `underflow_scan`, as conditions.
- **R-11.** F-10: make the builder paragraph's t̂ order match. Say that the digit is that of the current, shifted state.
- **R-12.** F-12: "a monomial on `states`" should read "a monomial mapping a state of `states` into `states`".
- **R-13.** F-7, F-11: state as conditions that `to_dict` uses `_coeff_to_json`, that S1 is formed before any
  `_builder_shift` in `certify`, and that the exception is not caught.
- **R-14.** F-6: the code of `hermitian_part` (H + Hᴴ formed before halving) and of `_finalize` are conditions.
- **R-15.** F-3: the 3.3.1 expression and γ̂ = `gamma(W)` ≥ γ_W are conditions.
- **R-16.** F-13: "finite values" should include the eigenvectors (line 1357).
- **R-17.** Previous R-7 (`"audit_space" in ev`, line 547) remains open.
- **R-18.** Outside the amendment: state the hypothesis W·u < 1/2 (line 496). Above it, branch (b) can return a
  negative value.
