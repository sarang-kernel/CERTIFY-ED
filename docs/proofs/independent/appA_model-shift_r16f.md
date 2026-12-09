# Independent re-derivation, seventh round: the third amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its third amendment, the
remarks of the sixth round, and the code it names, without the proofs of section 2; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with each remark is in `docs/proofs/VERDICTS.md`
and in section 1 of `docs/proofs/appA_model-shift.md`.

**1. Changed or added sentences**

- **G-1.** Correction: the domain of A1 to A3 "as first written" now covers every product or sum of the build, of
  `hermitian_part`, of the computed sums (`abs_matvec`, `abs_rmatvec`) and of `_builder_shift`.
- **G-2.** Correction: Lemma A3 uses the average form "through ‖(|E| + |E|ᵀ)/2‖₂ ≤ ‖|E|‖₂".
- **G-3.** Correction: the overflow mechanism. r̂ and ĉ become infinite or nan. The overflowing component is ±∞. The
  complex multiply is "taken to be the plain formula" and forms nan from ∞·0 at the next factor. `modulus_up` returns
  +∞ or nan. `np.max` keeps a nan.
- **G-4.** Correction: the probe runs "at its end". The records that stay are listed: enclosures, Kato–Temple bounds,
  gap, spectrum and truncation records, exported arrays. This is an open item.
- **G-5.** Correction: the directed steps now add `upper_float` (Lemma C) and `modulus_up` (`fp_modulus-up.md`, Lemma
  M). `up` has `fp._GUARD` = 1 + 8u.
- **G-6.** Correction: `gamma(W)` rounds two operations and raises for W u ≥ 1/2 before either branch. So W u < 1/2.
- **G-7.** Correction: `fp.UNDERFLOW_THRESHOLD` = 2⁻⁹⁰⁰ and `certify._NORMAL_MIN` = 2⁻¹⁰²².
- **G-8.** Correction: f̂₁ is taken "at the digit of the current, already shifted state (so also in the builder
  paragraph above)".
- **G-9.** Hypothesis H: on the sector path, S1 tests only when it builds the reference itself (the U(1) block or the
  full space).
- **G-10.** Leak: the leak is at least 2⁻¹⁰⁷⁴ "also when the sum of the squares is nan after an overflow".
- **G-11.** A3′: refusal of non-finite couplings. `to_dict` writes the couplings with `_coeff_to_json`. `certify`
  forms S1 before it uses the model shift and does not catch the exception.
- **G-12.** A3′: a nan reaches `_builder_shift` only as "the nan that NumPy's complex multiply forms from" an infinite
  component.
- **G-13.** A3′: the value is +∞ when the non-finite coupling has "a monomial mapping a state of `states` into
  `states`".
- **G-14.** A3′: the scan runs for a claim "whose values and vectors are finite".
- **G-15.** A3′: S2 is INCONCLUSIVE (UNDERFLOW_RISK). The other listed statuses hold "after the budget gates and the
  branches that precede the scan's (FP_GUARD_RANGE, and NOT_CHECKED where a factorization or a part is not requested
  or too large)".
- **G-16.** A3′: "S3 for a subset claim, S5, S6, S7 for a window claim" are not covered.
- **G-17.** A3′: "`certify` passes the shift only to S2, S3, S4, S7 and S8, the gap records and the export".
- **G-18.** A3′: a claim with non-finite values "or vectors" gets no enclosure and no scan. S2 and S3 are INCONCLUSIVE
  for it.
- **G-19.** A3′: "the exported radii drop a shift that is not finite (open item)".

**2. Re-derivation per item**

**G-1.** True.
- A sum cannot underflow under gradual underflow. Naming it is harmless.
- The internal operations of `modulus_up` are not literally "products or sums of the computed sums". They are covered
  instead by Lemma M, now in the list (G-5).

**G-2.** True. The triangle inequality gives ‖(|E| + |E|ᵀ)/2‖₂ ≤ ‖|E|‖₂.
- The route actually applies it to the majorant γ|H|_abs.
- It needs one more step: ‖A‖₂ ≤ ‖B‖₂ for |A| ≤ B entrywise.
- Then ‖|H|_abs‖₂ ≤ √(rc). The monotonicity step is not named.

**G-3.** True on the code shown. Trace:
- Before the overflow, amp is finite. All finite·0 terms are 0, so the overflowing product is (±∞, finite) or (±∞, ±∞).
- At the next real factor (f, +0), the imaginary part is ∞·0 + … = nan. One factor later both components are nan.
- With a purely imaginary factor the result is (nan, ±∞).
- `amp != 0` is True for nan, so the monomial is kept (line 295).
- By its docstring, `modulus_up` gives +∞ if any component is infinite, else nan.
- `np.add.at` and `np.max` propagate the value. `rc` is not finite, so line 494 gives inf or nan, and line 495 returns
  +∞.
- An overflow at the last factor gives no nan: (±∞, x) has modulus +∞. "Infinite or nan" covers this.
- The promotion of a real factor to complex with +0 imaginary belongs to the same plain-formula condition.
- The entry and `hermitian_part` part rests on `hermitian_part`, which is not shown.

**G-4.** The probe block is shown at lines 2109–2117, before the assembly at 2150.
- "At its end" and "on every return path" are about code not shown.
- The Kato–Temple records are not shown either.
- The list of remaining records is named as an open item, which is enough.

**G-5.** `upper_float` is shown, and its docstring cites Lemma C.
- The value of `_GUARD` is not shown. It is asserted, not stated as a condition.
- Lemma M is cited by the `modulus_up` docstring.

**G-6.** Mostly true.
- For W < 2⁵³, n·U is exact (a power-of-two scaling) and 1 − nu is exact. Only the division rounds. "Two operations"
  is an upper count.
- For W ≥ 2⁵³, W u ≥ 1 and the test raises.
- For an int W above the float range, `n * U` raises OverflowError, not ValueError. It still raises before line 489.
- So W u < 1/2 holds in both branches.
- In branch (b), nu ≤ 1/2 − 2⁻⁵³ gives γ_W ≤ 1 − 2⁻⁵¹ + O(2⁻¹⁰⁵). Two upward steps keep g_up below 1. So sub_down(1,
  g_up) > 0, G > 0, and the value is ≥ 0. The R-18 failure cannot occur.
- (m + 1)u < Wu < 1/2, so line 445 is safe.
- Consequence: for W u ≥ 1/2 there is no Δ_builder at all (an exception), not +∞.

**G-7.** `_NORMAL_MIN` is shown (line 417). `UNDERFLOW_THRESHOLD` is not shown; asserted.

**G-8.** The digit is correct: lines 154–171 read the digit from the current s, updated at 171.
- The builder paragraph is unchanged. It still writes t̂ = fl(⋯fl(fl(c·f̂₁)·f̂₂)⋯f̂_L) with f_ℓ the amplitude of
  letter ℓ of o₁ … o_L. That makes o₁ the first factor.
- The correction makes f̂₁ the letter that acts first, which is o_L.
- The parenthesis transfers only the digit. The index order still differs between the two paragraphs.

**G-9.** True.
- Line 547: `audit_space` is set exactly when `restrict_to_u1` returns a block (541) or the full space is built (545).
- With `H_full_ref` given, `red` is None (538) and neither branch runs.

**G-10.** True.
- Overflowing finite amplitudes or nan amp give `np.abs`² = ∞ or nan.
- ∞ + nan = nan. `sqrt(nan)` = nan and `nan > 0` is False.
- leak2 grows only at line 204, after line 203 set `leaves` = True. So line 218 returns 2⁻¹⁰⁷⁴.
- An ∞ leak passes `leak > 0` directly.
- S1 is FAILED at line 627 (sweep: line 230).

**G-11.** Partly shown.
- `_coeff_to_json` (lines 36–40) and `allow_nan=False` (line 52) raise for nan or ±∞ in either component, and for an
  int beyond the float range (complex() raises).
- `spec.sha256()` is the first line of `check_model_fidelity` (534), before every `_builder_shift` in it.
- Not shown: that `to_dict` serialises couplings through `_coeff_to_json` (only lines 147–150 are visible). Not shown:
  the call site of `check_model_fidelity` in `certify`, its order, and the absence of a handler. These are asserted as
  facts, not stated as conditions.

**G-12.** True given finite stored local amplitudes.
- F, X and E cannot be nan: F = ∞ gives X = E = ∞, and `umin_term(inf)` = inf.
- rc = ∞·0 cannot occur, because an overflowing kept monomial enters both a row and a column sum.
- The finiteness of the stored local amplitudes is an unstated hypothesis.

**G-13.** True.
- complex(nan) = (nan, 0). After one factor it is (nan, nan). With no letter, `modulus_up` of (nan, 0) is nan by the
  zero-component rule. An infinite coupling gives modulus +∞.
- Either way branch (c) returns +∞.
- The complementary clause "may be finite when every monomial vanishes there" should also cover monomials that all
  leave `states` (excluded at line 298).

**G-14.** True: lines 1356–1358 and 1366.

**G-15.** Not true as written. Breaks:
- **S2 status.** S2 is not always INCONCLUSIVE (UNDERFLOW_RISK) after a finding.
  - The S2 gate comes first (line 1380).
  - An eigenvalue-only claim is scanned (1366 does not require X) and gets S2 NOT_CHECKED, NEEDS_EIGENVECTORS (1390).
  - Lines 1396–1465 are not shown. Whether the FP_GUARD_RANGE path of S2 reaches line 1473 is unseen.
  - The qualifier sits after "and so are", so it does not apply to S2.
- **C-02 count.** The NEEDS_MATRIX branch (1550, no stored matrix) also precedes it. That branch is neither "not
  requested" nor "too large".
- **Without enclosures.** "S4 and S8 are NOT_CHECKED" is false when guard-range findings exist and X is not None. Then
  enc is None (if enclosures are not formed under FP_GUARD_RANGE, which is unseen), and S4 (1694) and S8 (1982) are
  INCONCLUSIVE with FP_GUARD_RANGE. Gate statements also precede. The qualifier of the previous sentence does not
  reach this one.
- **S3 with enclosures.** UNDERFLOW_RISK (1510) precedes FP_GUARD_RANGE (1517). The parenthesis is therefore per
  statement, not a common order.
- **S4, S7, S8.** The order gate → FP_GUARD_RANGE → NOT_CHECKED → UNDERFLOW_RISK is confirmed (1690–1705, 1913–1924,
  1980–1993). S4 with `eigenspaces="none"` is covered by "not requested".

**G-16.** Acceptable. Two omissions:
- S7 for a subset claim.
- Any statement after S8 not shown.

S1 is formed before the scan and is unaffected; it could be named.

**G-17.** Asserts code that is not shown.
- Visible uses: S3 (`eps_s3`, 1568, 1600), S7 records (1896, 1906, 1911), gap records (1643), export (2155).
- Not shown: the use in S2, S4 and S8; the absence of a use in S5; the relation `eps_s3` ↔ `eps_shift`.
- On the sector path, S7 passes 0.0 (1896, 1906). Unless `enc.radius` already contains the shift there (unseen), the
  S7 intervals of a sector claim omit it. The sentence "records formed with the shift (the intervals of S7…)" needs
  this as a condition.

**G-18.** True after the gates: lines 1380 and 1504 precede 1382 and 1506. enc stays None (1354).

**G-19.** True: line 2155. A nan shift is also dropped. It is named as an open item.

**3. Previous remarks**

| Remark | Status | Note |
|---|---|---|
| R-1 | Resolved | G-3, plain formula stated as a condition |
| R-2 | Resolved | Its premise is partly wrong. Line 218 already turns a nan leak into 2⁻¹⁰⁷⁴ because `leaves` is True. In `certify` the case is routed through the leak (G-10). |
| R-3 | Resolved | Reason code made explicit; preceding branches named |
| R-4 | Partly | The NEEDS_MATRIX branch is not covered |
| R-5 | Resolved | With the omissions in G-16 |
| R-6 | Partly | The export drop is now an open item. `eps_s3` vs `eps_shift`, `intervals_from_enclosure`, the initial `window` and `existence_radius` are not stated as conditions. |
| R-7 | Partly | Records listed. Placement on every return path is asserted ("at its end"), not stated as a condition. |
| R-8 | Resolved | Sums added; Lemma M cited |
| R-9 | Resolved | Monotonicity step unnamed (G-2) |
| R-10 | Partly | `gamma`, `modulus_up` and `upper_float` added. `_GUARD` and `UNDERFLOW_THRESHOLD` are asserted, not shown or stated as conditions. The behaviour of `underflow_scan` is not stated. |
| R-11 | Partly | Digit fixed; factor order in the builder paragraph not matched |
| R-12 | Resolved | |
| R-13 | Partly | Asserted as facts about code not shown |
| R-14 | Open | `hermitian_part` and `_finalize` are not stated as conditions |
| R-15 | Open | The identity with 3.3.1 is still asserted. γ̂ ≥ γ_W is not stated. γ̂ = fl(Wu/(1 − Wu)) can lie below γ_W by one rounding, so the condition should be the comment's six-rounding count, not γ̂ ≥ γ_W. |
| R-16 | Resolved | |
| R-17 | Resolved | G-9 |
| R-18 | Resolved | G-6 |

**4. Meaning and hypotheses**

- Lemmas A1′, A2′, A3′ and Theorems A4, A5 keep their displays. No hypothesis was dropped.
- The domain of A1 to A3 is narrowed, which is safe.
- The S1 Hermiticity test on the sector path is narrowed. It is consistent with the existing open-condition list.
- The scan precondition is narrowed to finite vectors. It is consistent with G-18.
- Outside the amendment: unchanged Lemma A1 claims the computed `abs_matvec` / `abs_rmatvec` sums lie within a factor
  (1 ± γ_{m+2L_max−1}). `modulus_up` is only bounded by |z|(1 + 12u) + 2⁻¹⁰⁷³. So the upper half is not supported.
  Only the lower half is used (A1′).

**5. Break attempts**

- **Overflow and branch (c):** holds (G-3).
- **Nan leak:** holds (G-10).
- **UNDERFLOW_RISK list:** fails for S2 (gate, eigenvalue-only), for C-02 (NEEDS_MATRIX) and for "without enclosures"
  S4/S8 (FP_GUARD_RANGE) (G-15).
- **Non-finite couplings:** sound where `sha256` runs first. The serialisation path and the absence of a handler are
  not shown (G-11).
- **W u < 1/2:** holds. For larger W the result is an exception, not +∞ (G-6).

**6. Verdicts**

| Item | Verdict |
|---|---|
| G-1 | AGREES-WITH-REMARKS |
| G-2 | AGREES-WITH-REMARKS |
| G-3 | AGREES-WITH-REMARKS |
| G-4 | AGREES-WITH-REMARKS |
| G-5 | AGREES-WITH-REMARKS |
| G-6 | AGREES-WITH-REMARKS |
| G-7 | AGREES-WITH-REMARKS |
| G-8 | AGREES-WITH-REMARKS |
| G-9 | AGREES |
| G-10 | AGREES |
| G-11 | AGREES-WITH-REMARKS |
| G-12 | AGREES-WITH-REMARKS |
| G-13 | AGREES-WITH-REMARKS |
| G-14 | AGREES |
| G-15 | GAP |
| G-16 | AGREES-WITH-REMARKS |
| G-17 | AGREES-WITH-REMARKS |
| G-18 | AGREES-WITH-REMARKS |
| G-19 | AGREES |

Overall: GAP.

**Remarks**

- **R-1.** In the UNDERFLOW_RISK paragraph, qualify the S2 status. The S2 gate (line 1380) precedes it. An
  eigenvalue-only claim with a finding gets S2 NOT_CHECKED (NEEDS_EIGENVECTORS, line 1390). The FP_GUARD_RANGE path of
  S2 (lines 1396–1465) is not shown; state its precedence as a condition.
- **R-2.** For the C-02 count, add the NEEDS_MATRIX branch (line 1550) to the preceding NOT_CHECKED branches.
- **R-3.** "Without enclosures … S4 and S8 are NOT_CHECKED" is false when guard-range findings exist and X is not
  None. S4 (line 1694) and S8 (line 1982) are then INCONCLUSIVE with FP_GUARD_RANGE. Gates also precede. Extend the
  qualifier to this sentence.
- **R-4.** The order of preceding branches is per statement. For S3 with enclosures, UNDERFLOW_RISK (1510) precedes
  FP_GUARD_RANGE (1517). Say "where they precede" or list per statement.
- **R-5.** "A claim with non-finite values or vectors … S2 and S3 are INCONCLUSIVE" holds after the gates (1380,
  1504). Say so.
- **R-6.** "`certify` passes the shift only to S2, S3, S4, S7 and S8, the gap records and the export" concerns code
  not shown. Make it a condition, together with the relation of `eps_s3` to `eps_shift`.
- **R-7.** On the sector path, S7 calls `intervals_from_enclosure(enc, 0.0)` (lines 1896, 1906). State as a condition
  that `enc.radius` there already contains the shift, or name it as open.
- **R-8.** G-2: name the monotonicity ‖A‖₂ ≤ ‖B‖₂ for |A| ≤ B entrywise. Say that the average inequality is applied to
  the majorant γ|H|_abs.
- **R-9.** G-6: `gamma` rounds one operation for W < 2⁵³; "two" is an upper count. For an int W beyond the float range
  it raises OverflowError. Say that for W u ≥ 1/2 `_builder_shift` raises, so the caller gets no Δ_builder, not +∞.
- **R-10.** The values of `fp._GUARD` and `fp.UNDERFLOW_THRESHOLD`, and the behaviour of `underflow_scan`, are not
  shown. State them as conditions. `_NORMAL_MIN` is shown.
- **R-11.** G-11: the `to_dict` coupling serialisation, the call order in `certify` and the absence of a handler are
  not shown. State them as conditions. Lines 36–52 and 534 support the rest.
- **R-12.** G-12 and G-3 assume finite stored local amplitudes. State this, since a nan amplitude would be another nan
  source.
- **R-13.** G-13: the "may be finite" clause should read "when every monomial of that coupling vanishes on `states` or
  leaves it".
- **R-14.** G-8: the builder paragraph still multiplies f̂₁ (letter o₁) first. Rewrite it so that the first factor is
  the rightmost letter, as in the correction. The parenthesis transfers only the digit.
- **R-15.** G-4: placement of the probe on every return path of `certify` is not shown. State it as a condition.
- **R-16.** G-16: add S7 for a subset claim, and any statement after S8, to the not-covered list.
- **R-17.** Previous R-14 (`hermitian_part`, `_finalize`) remains open.
- **R-18.** Previous R-15 remains open. The identity with 3.3.1 is asserted about code not shown. γ̂ ≥ γ_W need not
  hold, because γ̂ is rounded to nearest. State the six-rounding guard of line 492 as the condition instead.
- **R-19.** Outside the amendment: Lemma A1's upper factor (1 + γ_{m+2L_max−1}) for the computed sums is not
  supported, given `modulus_up` ≤ |z|(1 + 12u) + 2⁻¹⁰⁷³. Keep only the lower half, which A1′ uses.
- **R-20.** Outside the amendment: `compose` (with `st_a`), `variational` and the h1 of `sweep` call `_builder_shift`
  without a leak test. Name leak = 0 as an open condition there.
