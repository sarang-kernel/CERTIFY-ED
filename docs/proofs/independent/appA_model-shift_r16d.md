# Independent re-derivation, fifth round: the first amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its first amendment, the
two GAP items and the remarks of the fourth round, and the code it names, without the proofs of section 2; not a human
check. UNVERIFIED (D-12). The text below is the re-derivation as written; what was done with each remark is in
`docs/proofs/VERDICTS.md` and in section 1 of `docs/proofs/appA_model-shift.md`.

**1. Changes made by the amendment**

- **E-1.** Correction, sentence 2. "absolute error of up to u_min in each component (a component of modulus at most
  2⁻¹⁰⁷⁵ is built as 0)" replaces "a monomial below 2⁻¹⁰⁷⁴ is built as 0".
- **E-2.** New sentence. A1 to A3 "hold as first written where no product of the build, of `hermitian_part` or of
  `_builder_shift` underflows". A1′ to A3′ restate them. "From here on Δ_builder denotes the value that
  `_builder_shift` returns, which in branch (a) is the value of Lemma A3, bit for bit."
- **E-3.** The arithmetic-model sentence loses "overflow is treated in branch (c) and the overflow remark below". A
  finite-build hypothesis is added. So is the claim "A product that overflows makes r̂ or ĉ infinite or nan, since
  `SpecOperator` forms the same products as `build_bitwise` (both through `construct._apply_string`)". A sum overflow
  with finite moduli sums is made an open condition.
- **E-4.** Probe. "(the exact recheck, which uses no floating point)" is added after S6. The reach is restated:
  `certify`, and so the per-grid-point certificates of `sweep`. The open condition is extended to `sweep` between grid
  points (`h1_norm_bound` with `_builder_shift(h1, states)`).
- **E-5.** New sentence. The directed steps `mul_up`, `div_up`, `add_up` and `umin_term` are those of Lemma N and
  Lemma A, UNVERIFIED (D-12).
- **E-6.** New clause. `_apply_string` starts every monomial with the coupling and multiplies by one local amplitude
  per letter, t̂ = fl(⋯fl(c·f̂₁)⋯f̂_L).
- **E-7.** `ModelSpec.n_terms` = `sum(len(t.couplings) for t in self.terms)`.
- **E-8.** Hypothesis H. "taken one step down twice" becomes "multiplied twice by 1 − u with each product rounded down
  (`mul_down`)". "`sweep`" becomes "`sweep` (its h1)".
- **E-9.** Lemma A2′ is restated in the average form γ_{m+2L_max}((|H|_abs)_{ij} + (|H|_abs)_{ji})/2 + …, with the max
  form as a consequence. The u_min term is now counted per row and per column.
- **E-10.** Branch (d) adds "an empty state set and a spec without terms". "+∞ when X, E are +∞" is qualified "outside
  (d)".
- **E-11.** The refusal of non-finite couplings: `check_model_fidelity` hashes first, and `canonical_json` raises. New
  sentence: "Where a spec with a non-finite coupling reaches `_builder_shift` otherwise, the nan it gives is returned
  as +∞."
- **E-12.** "Branch (a) never gives a Δ below 2⁻⁹⁰⁰" becomes "a value below 2⁻⁹⁰⁰ … Δ_builder ≥ γ_W 2⁻⁵¹¹".
- **E-13.** The scan. `certify` scans eps_shift, which is up(e + model shift) with an audit and at least the exact
  sum. A positive eps_shift below 2⁻⁹⁰⁰ is a finding, and no statement is certified from it. The list of INCONCLUSIVE
  statements is S2; S3 (lowest, window, all with enclosures, and the C-02 count); S4; S7 (lowest, all with
  enclosures); S8.
- **E-14.** Statements not certified from the shift: S3 subset is NOT_CHECKED. S3 without enclosures is NOT_CHECKED or
  INCONCLUSIVE. S5 compares solvers. S6 uses no floating point. S7 is not formed for window. The earlier branches of
  S3 and S7 (non-finite claim, FP_GUARD_RANGE) are INCONCLUSIVE.
- **E-15.** "Elsewhere in `certify` the shift enters only the gap records, which need S2 and S3 CERTIFIED, and the
  exported radii (`add_up`)."

**2. Re-derivation per change**

**E-1.**
- In the subnormal range the spacing is 2⁻¹⁰⁷⁴. Round to nearest gives an error of at most 2⁻¹⁰⁷⁵ = u_min per real
  component.
- 2⁻¹⁰⁷⁵ is a tie between 0 and 2⁻¹⁰⁷⁴. Ties-to-even gives 0. So "modulus at most 2⁻¹⁰⁷⁵ is built as 0" is exact.
- Values in (2⁻¹⁰⁷⁵, 2⁻¹⁰⁷⁴) round to 2⁻¹⁰⁷⁴, within u_min.
- Verdict: AGREES.

**E-2.**
- The restriction is right in substance. It is incomplete in two ways:
  - It also needs no overflow (see E-3).
  - It needs the operations inside `modulus_up` (not shown) not to underflow. A1's second sentence concerns the
    computed `abs_matvec` sums.
- The final clause is false as written. Lemma A3's value is the real number γ_W √(r·c) with the exact r and c. Branch
  (a) returns up(γ̂ √fl(r̂ĉ)/fl(1 − γ̂)·(1 + 4u)). That is a guarded upper evaluation from the computed r̂ and ĉ, not
  the value of Lemma A3. A3′ itself says correctly "the expression of 3.3.1, bit for bit".
- No soundness consequence follows, since branch (a) ≥ B.
- Verdict: ERROR (local wording).

**E-3.**
- `SpecOperator._apply` calls `_apply_string(self.spec, term.op, sites, c, self._s)` (construct.py 294). The products
  are those of `_apply_string`; that is shown.
- That `build_bitwise` uses `_apply_string` is not shown. It is a condition.
- "Same products" is not enough. `SpecOperator` keeps a monomial only where `ok & (amp != 0)` (line 295), and `ok` is
  false when a factor is 0 (line 170).
  - Take a product that overflows and is then multiplied by a zero factor. It is dropped by `SpecOperator`.
  - If `build_bitwise` filters only on validity, it would add inf·0 = nan to H_ref while r̂ stays finite.
  - The condition must be "the same products and the same filter".
- With the filter equal, an overflowed component stays non-finite or becomes nan. NumPy's complex multiply gives inf·0
  = nan in the cross term. The monomial is kept, since nan != 0 and inf != 0 are True.
- `np.add.at` and `np.max` propagate inf and nan. Then rc is not finite and branch (c) returns +∞.
  - This holds if `modulus_up` maps a non-finite input to a non-finite output.
  - `modulus_up` is not shown. That is a condition.
- The new open condition (a sum overflowing while the moduli sums stay finite) can be closed rather than left open:
  - An entry whose computed sum overflows has Σ|t̂| ≥ Ω/(1 + γ_m).
  - All its monomials lie in row i and column j. So r̂ and ĉ are each ≥ (1 − γ_m)Ω/(1 + γ_m) > 2⁵¹².
  - Then fl(r̂ĉ) = +∞, and branch (c) applies. This uses only modulus_up(a) ≥ |a| and monotone rounding of nonnegative
    sums.
  - The same argument covers an overflow of the addition in `hermitian_part`, which the finite-build wording does not
    cover.
- Verdict: AGREES-WITH-REMARKS.

**E-4.**
- Lines 2109 to 2117 show the probe call and the override of every CERTIFIED status except `S6.exact_recheck`, with
  "would otherwise be".
- Not shown, and so conditions:
  - what `probe_float_environment` tests;
  - that lines 2109 to 2117 lie in `certify` on every return path;
  - that S6 uses no floating point (`_exact_statement`).
- `sweep` calls `certify` at line 244. `_builder_shift(h1, states)` at line 222 is outside it. Declaring the
  between-grid bound an open condition is correct.
- The override changes statuses only. `gaps_record` (lines 1639 to 1646) is formed while S2 and S3 are CERTIFIED,
  before line 2109. It is not withdrawn when the probe fails. The same holds for `spectrum_record` and
  `truncated_record`.
- Verdict: AGREES-WITH-REMARKS.

**E-5.**
- fp.py 150 to 156 and 451 to 461 carry "UNVERIFIED … D-12". The step semantics stated in the comments are right:
  - nextafter(0, +∞) = 2⁻¹⁰⁷⁴ ≥ any exact value ≤ 2⁻¹⁰⁷⁵;
  - nextafter(inf, inf) = inf.
- The list is incomplete. `mul_down` (the branch (a) guard, lines 489 and 490) and `sub_down` (line 498) are also
  used. So is `up` with `_GUARD`, which is not shown.
- `add_up` is not shown.
- Verdict: AGREES-WITH-REMARKS.

**E-6.**
- Line 152 sets `amp` = complex(coeff). Line 169 multiplies by one `factor` per letter. The coupling is therefore the
  first factor, as D-4 required.
- The Jordan–Wigner sign multiplication (line 168) is exact.
- Every stored factor is real or purely imaginary. So each component of each product is one rounded real product, plus
  or minus an exact ±0, even for a complex coupling.
- The loop runs over pos = L − 1 … 0. The first factor multiplied is the amplitude of the last letter. The formula's
  f̂₁ is therefore letter L. ê is symmetric in the order, so the bound is unaffected.
- f_ℓ is evaluated at the digit of the current state s (lines 158 and 171), not the original one. This matters only if
  a site repeats in a string.
- Verdict: AGREES-WITH-REMARKS.

**E-7.**
- spec.py 136 to 137 and certify.py 481 are shown and match.
- Verdict: AGREES.

**E-8.**
- Multiplying by (1 − u) and rounding down gives at most x(1 − u). For subnormal x this is one step down. Twice gives
  a lower bound of the exact modulus of each component of the exact difference.
- Line 524 is not shown in this round. The match with code rests on the previous review.
- Restricting `sweep` to h1 is justified by line 244, subject to R-7.
- Verdict: AGREES-WITH-REMARKS.

**E-9.** Re-derived.
- Under H, Ĥ − H_spec = (E + Eᴴ)/2 entrywise. With A1′, |Ĥ − H_spec|_{ij} ≤ γ_{m+2L−1}(A_{ij} + A_{ji})/2 + (1 +
  γ_{m−1})(p_{ij} + p_{ji})ê/2.
- |H_spec|_{ij} ≤ (A_{ij} + A_{ji})/2, by Hermiticity.
- The add of `hermitian_part` contributes relative u; the halving contributes ≤ u_min per component. So (1 + u)γ_{k−1}
  + u ≤ γ_k and (1 + u)(1 + γ_{m−1}) ≤ 1 + γ_m. The average form follows, and the max form follows from it.
- Inexact halving needs a nonzero computed sum, so a monomial in (i, j) or (j, i). There are ≤ m per row from row i
  and ≤ m from column i. So ≤ 2m per row, and likewise per column.
- This is the form A3′ needs: ‖(A + Aᵀ)/2‖₂ ≤ √(rc) and 2m√2 u_min.
- Verdict: AGREES.

**E-10.**
- Line 478 returns 0 for n == 0, n_terms == 0, or all couplings == 0.
- n_terms == 0 also covers terms with empty coupling lists. That case is vacuously "all couplings 0", so the listing
  is redundant but true.
- Both norms are 0: the matrices are 0×0, or H_ref = H_spec = 0, since 0·(finite) = 0.
- The (d) test precedes `_builder_underflow_terms`. So "outside (d)" is exact.
- With X = +∞, the (a) guard fails (inf ≤ finite is False), and branch (b) gives inf. With rc non-finite, branch (c)
  gives inf or nan, returned as inf.
- That `SpecOperator(spec, states)` (line 476) constructs without error for an empty state set is not shown.
- Verdict: AGREES-WITH-REMARKS.

**E-11.**
- Shown: `check_model_fidelity` computes `spec.sha256()` at line 534, before anything else. `canonical_json` uses
  `allow_nan=False`, which raises for float nan and inf, including np.float64.
- Conditions:
  - `to_dict` emits couplings as JSON floats, including the parts of complex couplings, not strings;
  - `certify` reaches `_builder_shift` for the spec only after `check_model_fidelity`;
  - the exception is not caught and turned into a continuing run.
- The parenthetical "(an infinite product times a zero amplitude)" does not describe `SpecOperator`. A zero factor
  sets ok False and drops the monomial. The nan comes from the complex cross term inf·(+0) of an overflowed component.
- The new sentence presumes that a non-finite coupling gives a nan. It need not. If every monomial of that coupling
  has ok False on `states` (a zero factor or an invalid shift, e.g. S⁺ on top states), it is dropped. r̂ and ĉ stay
  finite, and Δ_builder is finite. Yet c·0 with c = ±∞ or nan leaves H_spec undefined.
- `variational` calls `spec.sha256()` at line 288, after `_builder_shift` at line 286. So it too refuses (under the
  `to_dict` condition), but after the shift. The amendment does not say so.
- Verdict: AGREES-WITH-REMARKS.

**E-12.**
- In (a), fl(r̂ĉ) ≥ `_NORMAL_MIN`. If that constant is 2⁻¹⁰²² (not shown; a condition), √ ≥ 2⁻⁵¹¹.
- γ_W ≥ W·u ≥ 3·2⁻⁵³. So the value ≥ about 2⁻⁵⁶³ > 2⁻⁹⁰⁰.
- The (c) part of the same if-statement returns +∞.
- Verdict: AGREES.

**E-13.**
- Lines 1343 to 1350 and 1366 to 1371 show the following:
  - eps_shift = model_shift, or up(e + model_shift);
  - eps_shift is scanned when > 0 and finite.
- "At least the exact sum" needs `up` to cover one rounding of the addition. `_GUARD` is not shown; that is a condition.
- Not shown: `UNDERFLOW_THRESHOLD` = 2⁻⁹⁰⁰ and the semantics of `underflow_scan` (strictly below? per element?). They
  are conditions, as in D-16.
- The scan runs only if `not nonfinite` (line 1366). For a claim with a non-finite value or column, a positive
  eps_shift below 2⁻⁹⁰⁰ is not a finding and `underflow` is False. "Is a finding" is then false. "No statement is
  certified from it" then rests on each statement's non-finite handling:
  - S3 is INCONCLUSIVE (line 1506);
  - S2 depends on `code_nf` (not shown);
  - S4, S7 and S8 under a non-finite claim are not shown.
- S4 and S8 are listed unqualified. With enc None they are NOT_CHECKED (lines 1699 and 1987), not INCONCLUSIVE. They
  should be qualified "with enclosures".
- Shown INCONCLUSIVE branches: S2 at line 1473; S3 at lines 1510 and 1559; S4 at line 1702; S7 at line 1921; S8 at
  line 1990.
- Verdict: GAP (the non-finite claim; scan semantics not shown).

**E-14.**
- Shown:
  - S3 'all' without enclosures is INCONCLUSIVE (line 1543);
  - S3 'lowest' without enclosures is NOT_CHECKED (line 1594);
  - S3 'window' without enclosures goes through C-02 (lines 1559 and 1565);
  - the inertia, NEEDS_MATRIX and SIZE_LIMIT branches are NOT_CHECKED;
  - the S3 earlier branches at lines 1506 and 1517 are INCONCLUSIVE;
  - the S7 FP_GUARD_RANGE branch at line 1916 is INCONCLUSIVE.
- Not shown, and so conditions:
  - S3 for subset (lines 1601 to 1635);
  - S7 for window (after line 1930);
  - S5;
  - S6;
  - the statuses of `_gate` (lines 1504 and 1913).
- The S7 chain shown (lines 1913 to 1928) has no "non-finite claim" branch. The phrase "earlier branches of … S7 (a
  non-finite claim, …)" is not supported by the code shown.
- Verdict: AGREES-WITH-REMARKS.

**E-15.**
- Shown: `gaps_record` uses eps_s3 under S2 and S3 CERTIFIED (lines 1639 to 1643). S7's `spectrum_record` and
  `truncated_record` use eps_s3 (lines 1896, 1906, 1911).
- The relation of eps_s3 to eps_shift is not shown. Neither is the initial value of `window`, nor any "exported radii".
- The universal "only" cannot be checked from the excerpts.
- Verdict: GAP (condition, as asked in R-12).

**3. Previous items**

- **D-3.** Resolved for the override (lines 2109 to 2117) and for `sweep` between grid points (now an open condition).
  Still a condition: what `probe_float_environment` checks, and that lines 2109 to 2117 run on every return path of
  `certify`. New: gap and spectrum records survive the override.
- **D-16.** Partly resolved. The naming of eps_shift is fixed, the list is explicit, and most gating is shown. Still
  conditions: `UNDERFLOW_THRESHOLD`, `underflow_scan`, S5, S6, S3 subset, S7 window, gate statuses, and the
  "elsewhere" claim. New gap: non-finite claims skip the scan.
- **R-1.** Resolved.
- **R-2.** Resolved by restriction and redefinition, apart from the "value of Lemma A3, bit for bit" error and the
  missing no-overflow qualifier.
- **R-3.** Resolved, stated as open conditions.
- **R-4.** Resolved for `_apply_string` and `SpecOperator` (shown). That `build_bitwise` uses `_apply_string` remains
  a condition.
- **R-5.** Resolved.
- **R-6.** Resolved in wording. The code match rests on line 524, not shown in this round.
- **R-7.** Left open. Not addressed.
- **R-8.** Resolved for A2′. A2 keeps the max form. Its first sentence still gives the average route, so this is minor.
- **R-9.** Resolved.
- **R-10.** Stated as a fact, not a condition. Partly shown. Needs `build_bitwise` and the same filter as conditions.
  The sum-overflow case can be closed by argument.
- **R-11.** Partly resolved: the hash order and `allow_nan=False` are shown. Still conditions: `to_dict`, and the call
  order in `certify`. New: a non-finite coupling need not give a nan.
- **R-12.** Naming resolved. The listing is partly shown. "Not used elsewhere" remains open.
- **R-13.** Resolved as a stated condition. The list should add `mul_down`, `sub_down` and `up`.

**4. Meaning and hypotheses**

- The texts of A1, A2, A3, A4, A5, A1′, Leak and A3′ (outside (d) and the refusal text) are unchanged.
- A1 to A3 are now restricted to "no product underflows". This narrows them, as R-2 asked. Their meaning is unchanged
  within that domain. Overflow is not excluded in the wording.
- A2′ is strictly stronger than before: the average form implies the old max form, and the column count is added.
  Hypothesis H is kept.
- Branch (d) gains two cases. In both, the returned 0 equals the norms. No case of the old (d) is lost.
- The finite-build hypothesis is a new hypothesis, not a dropped one. It replaces the earlier implicit treatment of
  overflow through branch (c).
- A3′ still says "Theorem A4 holds with this Δ_builder in any range". After E-3 this needs "under the finite-build
  hypothesis or in branch (c)", unless the closing argument of E-3 is added.
- Hypothesis H now reads "multiplied twice by 1 − u, rounding down". This is a different operation from "one step down
  twice" for normal numbers. Both give a lower bound, so the necessary condition stays valid.
- The open conditions are broadened (`sweep` between grid points) or narrowed with justification (H in `sweep`: h1
  only).
- No hypothesis is dropped.

**5. Attempts to break the new claims**

- **The scan.** It is skipped for non-finite claims (line 1366); see E-13. The S7 "non-finite" earlier branch is not
  in the code shown. S4 and S8 without enclosures are NOT_CHECKED.
- **The probe.** The statuses are downgraded, but `gaps_record`, `spectrum_record` and `truncated_record`, formed from
  CERTIFIED S2 and S3 before line 2109, are not.
- **Non-finite couplings.** A coupling of ±∞ or nan whose monomials all have ok False gives a finite Δ_builder and an
  undefined H_spec. A nan amplitude in a user `LocalSpace` gives a nan X or E (handled as +∞). It is not caught by the
  hash unless the local space is hashed.
- **Order in `_apply_string`.** The coupling is first, as claimed. The letter order is reversed relative to the
  formula's labels, which is harmless.
- **Same products.** True for the products. The filter `ok & (amp != 0)` must also be shared by `build_bitwise`.
  Otherwise inf·0 enters H_ref unseen by r̂.

**6. Verdicts**

| Item | Verdict |
|---|---|
| E-1 | AGREES |
| E-2 | ERROR (local wording; no soundness effect) |
| E-3 | AGREES-WITH-REMARKS |
| E-4 | AGREES-WITH-REMARKS |
| E-5 | AGREES-WITH-REMARKS |
| E-6 | AGREES-WITH-REMARKS |
| E-7 | AGREES |
| E-8 | AGREES-WITH-REMARKS |
| E-9 | AGREES |
| E-10 | AGREES-WITH-REMARKS |
| E-11 | AGREES-WITH-REMARKS |
| E-12 | AGREES |
| E-13 | GAP |
| E-14 | AGREES-WITH-REMARKS |
| E-15 | GAP |
| D-3 | AGREES-WITH-REMARKS (probe contents a condition) |
| D-16 | GAP (narrowed) |

Overall verdict: GAP. It is confined to the scan's coverage of non-finite claims and to unshown code that the
amendment states as fact. E-2 has one local wording error.

**Remarks**

- **R-1.** In E-2, replace "which in branch (a) is the value of Lemma A3, bit for bit" with "which in branch (a) is
  the expression of 3.3.1, bit for bit". Add "or overflows" to the domain of A1 to A3. Also add the operations inside
  `modulus_up`.
- **R-2.** Name as conditions: `build_bitwise` builds every monomial through `_apply_string`, and it keeps exactly the
  monomials with `ok & (amp != 0)`, as `SpecOperator._apply` does at line 295.
- **R-3.** The open condition "a sum of the build that overflows while the sums of the moduli stay finite" can be
  closed. Such an entry forces r̂ and ĉ > 2⁵¹², so fl(r̂ĉ) = +∞ and branch (c) applies. The same argument covers the
  addition in `hermitian_part`. Add it, or qualify "Theorem A4 holds … in any range".
- **R-4.** `probe_float_environment`, and the placement of lines 2109 to 2117 on every return path of `certify`, are
  conditions. The override does not withdraw `gaps_record`, `spectrum_record` or `truncated_record`. Withdraw them, or
  say they are not certified when a probe fails.
- **R-5.** Add `mul_down`, `sub_down` and `up` (`_GUARD`) to the list of directed steps resting on D-12.
- **R-6.** In E-6, note that the first letter multiplied is the rightmost (line 154). The formula's f̂₁ is letter L.
  The digit used is that of the current state.
- **R-7.** Previous R-7 (S1 tests H only when "audit_space" is in ev, line 547) is not addressed. It remains open.
- **R-8.** For non-finite couplings, conditions remain: `to_dict` emits couplings as JSON floats, and `certify` calls
  `check_model_fidelity` before any `_builder_shift` on the spec and does not catch the exception. Replace "(an
  infinite product times a zero amplitude)" with "(an overflowed component times the exact ±0 of NumPy's complex
  multiply)".
- **R-9.** A non-finite coupling whose monomials all vanish on `states` gives a finite Δ_builder and an undefined
  H_spec. Return +∞ in `_builder_shift` when a coupling is not finite, or state the condition. Note that `variational`
  refuses such a spec at line 288, after the shift.
- **R-10.** The scan is skipped for a claim with non-finite values (line 1366). Either say "for a finite claim", or
  show that S2 (`code_nf`), S4, S7 and S8 are not CERTIFIED for a non-finite claim.
- **R-11.** Qualify S4 and S8 in the INCONCLUSIVE list "with enclosures". Without them they are NOT_CHECKED (lines
  1699 and 1987).
- **R-12.** Several items are stated as fact but not shown; name them as conditions: S3 for subset, S7 for window, S5,
  S6 (`_exact_statement`), the statuses of `_gate`, `UNDERFLOW_THRESHOLD` = 2⁻⁹⁰⁰, `underflow_scan`, `_NORMAL_MIN` =
  2⁻¹⁰²² and `_GUARD`. The S7 chain shown has no non-finite branch; drop "a non-finite claim" for S7 or show it.
- **R-13.** "Elsewhere … only the gap records … and the exported radii" cannot be checked. The relation of eps_s3 to
  eps_shift, the initial value of `window`, and the exported radii are not shown. S7's records also use eps_s3 (lines
  1896, 1906, 1911). State the claim as a condition or show the code.
- **R-14.** Lemma A2 keeps the max form. A3's bound on ‖fl(Ĥ) − H_spec‖₂ follows from A2's first sentence (the average
  form), not from its display. Say so, or restate A2's display as A2′'s now is.
