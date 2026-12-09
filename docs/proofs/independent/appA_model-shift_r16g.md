# Independent re-derivation, eighth round: the fourth amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its fourth amendment, the
remarks of the seventh round, and the code it names (the statement-forming part of `certify` in full), without the
proofs of section 2; not a human check. UNVERIFIED (D-12). The text below is the re-derivation as written; what was
done with each remark is in `docs/proofs/VERDICTS.md` and in section 1 of `docs/proofs/appA_model-shift.md`.

**Review of the amendment to section 1 (Statement)**

**1. Changed or added sentences**

- **H-1.** Correction paragraph. Lemma A3 now uses the average form of Lemma A2, applied to the majorant γ_W |H|_abs,
  with ‖(A + Aᵀ)/2‖₂ ≤ ‖A‖₂ and "the monotonicity of ‖·‖₂ on nonnegative matrices". Previously it used ‖(|E| +
  |E|ᵀ)/2‖₂ ≤ ‖|E|‖₂.
- **H-2.** The probe sentence now reads "where it assembles the certificate after it has formed the statements".
  Previously it read "at its end".
- **H-3.** "`gamma(W)` rounds at most two operations and raises for W u ≥ 1/2 before either branch, so that
  `_builder_shift` returns no value there and W u < 1/2 in both branches."
- **H-4.** "The stored local amplitudes are finite and real or purely imaginary."
- **H-5.** The letter-order sentence is rewritten. The amplitudes are taken "rightmost letter first, at the digit of
  the current, already shifted state". "The order of the letters does not matter for the bounds below, since F bounds
  every factor." t̂ is "read with f̂₁ the amplitude of the letter that acts first". The parenthesis "(so also in the
  builder paragraph above)" is deleted. The builder paragraph is unchanged.
- **H-6.** Hypothesis H paragraph adds: "there leak = 0 is not tested either (open condition)". This covers `compose`,
  `variational` and `sweep`.
- **H-7.** Lemma A3′ adds: "`tests/test_model_shift_underflow.py` checks that `certify` raises".
- **H-8.** Lemma A3′: the "may be finite" clause now reads "when every monomial of that coupling vanishes on `states`
  or leaves it".
- **H-9a.** "Then no statement that uses the shift is CERTIFIED." Each of S2, S3, S4, S7 and S8 has a branch for the
  finding that makes it INCONCLUSIVE. The branches before it do not certify.
- **H-9b.** "`certify` passes it to S2, S3, S4, S7 and S8". The word "only" is gone, but it is implied by H-9a. Gap
  records and export are no longer in this list.
- **H-10.** "A claim with non-finite values or vectors is not scanned; it gets no enclosure, and S2 and S3 are not
  CERTIFIED for it." Previously: "INCONCLUSIVE".
- **H-11.** "On the sector path S2 to S4 and S7 concern the producer's sector block, and the exported radii include
  the shift to the full operator."
- **H-12.** Deleted: the per-statement status list under UNDERFLOW_RISK. This included "without enclosures S3 is
  NOT_CHECKED or INCONCLUSIVE, and S4 and S8 are NOT_CHECKED" and the "not covered here" sentence.

**2. Re-derivation per item**

**H-1.**
- The chain for fl(Ĥ) is as follows. First, |fl(Ĥ) − H_spec| ≤ (|E| + |E|ᵀ)/2 entrywise in the relative range, with
  the extra rounding absorbed in γ_{m+2L_max}. Second, |E| ≤ γ|H|_abs. Third, ‖M‖₂ ≤ ‖|M|‖₂ ≤ ‖γ(|H|_abs +
  |H|_absᵀ)/2‖₂ ≤ γ‖|H|_abs‖₂ ≤ γ√(rc).
- The step ‖M‖₂ ≤ ‖|M|‖₂ for a complex M is monotonicity in the form "|A| ≤ B entrywise ⇒ ‖A‖₂ ≤ ‖B‖₂". The amendment
  names monotonicity only "on nonnegative matrices" (0 ≤ A ≤ B). That form does not give the step from complex M to
  |M|.
- Verdict: AGREES-WITH-REMARKS.

**H-2.**
- Lines 2109–2117 apply the probe in the assembly. All CERTIFIED statements except `S6.exact_recheck` become
  INCONCLUSIVE.
- That this code is reached on every return path of `certify` is not shown. No early return is visible in 1336–2000.
  Lines 2000–2105 are not shown.
- Verdict: AGREES-WITH-REMARKS.

**H-3.**
- `gamma` (fp.py 95–100): nu = n·U.
  - For an integer W < 2⁵³, nu is exact.
  - 1 − nu is exact for nu < 1/2 on the grid 2⁻⁵³.
  - So only the division rounds. "At most two" is a true upper count.
- For an integer W beyond the float range, n·U raises OverflowError. That is also "raises".
- Line 486 calls `gamma(width)` before X, E and both branches. The exception propagates, so no value is returned.
- Verdict: AGREES.

**H-4.**
- Finiteness of the stored amplitudes is asserted about `LocalSpace`, which is not shown.
- Line 437 would propagate a nan into F, through `max(F, nan)`, depending on argument order. So finiteness is a needed
  hypothesis.
- Verdict: AGREES-WITH-REMARKS. It should be stated as a hypothesis.

**H-5.**
- The code (lines 154–171) multiplies from pos = L−1 down to 0. `factor = ampvec[digit]` is taken at the digit of the
  current s, which line 171 has already shifted.
- The claim that the order does not affect the bounds is true:
  - the rounding count is the same;
  - ê scales each added u_min by later factors each ≤ F(1+u);
  - the JW sign is an exact ±1.
- The builder paragraph still defines f_ℓ as the amplitude of letter ℓ "at the digit of s". It still writes
  fl(fl(c·f̂₁)·f̂₂) with f̂₁ for letter o₁. The old parenthesis transferred the digit to that paragraph; it is now
  deleted.
- For a coupling whose sites repeat, the exact t and |H|_abs depend on the digit at which each letter acts. The
  builder paragraph then defines them wrongly. Nothing in the section states that sites are distinct.
- This is a regression on R-14.
- Verdict: GAP.

**H-6.**
- An open condition for `compose`, `variational` and `sweep` is enough. That code is not shown.
- The same gap exists inside `certify`, in the code shown:
  - The path n_ref > `reference_max_dim` (lines 600–611) calls `_builder_shift(spec, claim.states)`. It returns
    CERTIFIED, or probe-compares, without `build_bitwise(..., return_leak=True)`.
  - `SpecOperator._apply` drops leaving monomials (`found`, line 298).
  - The Leak paragraph says "so S1 is FAILED for such a spec". That is false on this path.
- The D-02 path (lines 586–599) has no leak test either. The matrix-free operator is not shown.
- Verdict: AGREES-WITH-REMARKS.

**H-7.**
- Test lines 221–231 assert ValueError from `ce.certify` and from `check_model_fidelity`. This holds for nan, +inf and
  −inf couplings, on a spin-1 two-site spec with a "lowest" claim.
- `canonical_json` uses `allow_nan=False` (line 52). Line 534 hashes first.
- The test does not show that no model shift is used before the raise in general. The `to_dict` coupling serialisation
  (lines 147ff., cut) is not shown. The test was not run here.
- Verdict: AGREES-WITH-REMARKS.

**H-8.**
- Coupling inf or nan, monomial with a zero factor: `ok` is False (line 170) and the monomial is dropped (line 295),
  even though amp is nan.
- Leaving monomial: dropped by `found` (line 298).
- Kept monomial: amp has an infinite or nan component. `modulus_up` then gives +∞ or nan, and the max is +∞ or nan.
  Then rc is not finite, giving branch (c), and line 495 returns +∞.
- The all-zero test (line 478) is False for a nan coupling.
- Verdict: AGREES.

**H-9a.**
- Branch walk with `underflow` True. The finding implies `opts.underflow_check` is set and `nonfinite` is False (line
  1366).
- **S2:**
  - gate (1380), or
  - X None → NOT_CHECKED (1390), or
  - gr_findings → INCONCLUSIVE FP_GUARD_RANGE (1400), or
  - enc not None → INCONCLUSIVE at 1473.
  - If `enclose` returned None without raising, no S2 statement is appended at all. That is not CERTIFIED.
- **S3:**
  - gate (1504);
  - nonfinite (1506) is unreachable;
  - enc not None with kind lowest, window or all → INCONCLUSIVE (1510);
  - kind "all" certifies only with enc not None (1537), which is caught at 1510;
  - lowest or window with enc None: NARROWED_BY_USER (1547), NEEDS_MATRIX (1550), SIZE_LIMIT (1554), window →
    INCONCLUSIVE (1559), lowest → NOT_CHECKED (1594);
  - C-02 (1565) is not reached;
  - subset → NOT_CHECKED (1630).
- **S4:** gate, FP_GUARD_RANGE (1694), NOT_CHECKED (1699), INCONCLUSIVE (1702). There is no path beyond these.
- **S7:**
  - gate, FP_GUARD_RANGE (1916);
  - enc not None with kind all or lowest → INCONCLUSIVE (1921);
  - otherwise `window` is None. With enc not None, S3 took 1510; with enc None, the records are not formed.
  - Then `truncated_record` and `spectrum_record` are None. Line 1925 needs enc. 1928 fails. 1950 gives NOT_CHECKED.
- **S8:** gate, FP_GUARD_RANGE (1982), NOT_CHECKED (1987), INCONCLUSIVE (1990). The code after 2000 is unreachable.
- No path to CERTIFIED was found in the code shown.
- Records formed with the shift under the finding:
  - Gap records need S2 and S3 CERTIFIED.
  - Kato–Temple and S4 cluster records need `window`.
  - Only the exported radii (2155–2161) are formed.
- The stated justification is incomplete. Several non-certifying branches lie after the finding branch, reached when
  its condition (enc, kind) fails, not "before" it:
  - S3 1559, 1594, 1630;
  - S7 1950.
- The claim also rests on code not shown:
  - `_gate` never returns CERTIFIED;
  - `underflow_scan` reports a positive value below 2⁻⁹⁰⁰ (R-10);
  - lines 2000–2109 do not change statuses.
- S1 forms the shift and records it, and stays CERTIFIED. That is consistent only if "uses" means "rests on it for a
  CERTIFIED status".
- Verdict: AGREES-WITH-REMARKS.

**H-9b.**
- The recipient list is asserted as fact about code partly not shown: lines before 1336, lines 2000–2150, and
  `_exact_statement`.
- S6 receives `statements` (line 1890). These carry S1's `model_shift_bound` and S2's `sector_lift_shift`. That S6
  does not use them is not shown.
- Kato–Temple, gap records and the export also receive eps_s3 or eps_shift. They are records, not statements; the list
  should say so.
- `eps_s3` = model_shift off the sector path and 0 on it (line 1487). The section does not state this relation (R-6).
- Verdict: GAP.

**H-10.**
- Line 1366 skips the scan. The S2 branch at 1382 forms no enclosure.
- S3 is the gate (1504) or INCONCLUSIVE (1506). This assumes gates are never CERTIFIED (not shown).
- Verdict: AGREES.

**H-11.**
- eps_s3 = 0 when audit is not None (1487). S7 uses 0 (1896, 1906). S4's bounds use eps_s3. Gap records are labelled
  "sector block". Export uses eps_shift = up(e + model shift) when finite.
- S2 is mixed. The enclosure is of the sector block. The CERTIFIED test (1444) and the summary use radius + eps_shift,
  which is the full operator. The evidence `radius_refers_to` (1413) says "declared model (spec)" when S1 is
  CERTIFIED, for a sector-block radius.
- Theorem A4's clause "for a sector claim Δ_builder of the audit space is used" and A5's β → β + Δ do not apply to S3
  or S4 on this path. The lift is in `compose` (not shown). The section should say this.
- Verdict: AGREES-WITH-REMARKS.

**H-12.**
- The deletion removes the false sentence of R-3 and the per-statement precedence errors (R-1, R-2, R-4, R-16).
- Verdict: AGREES.

**3. Previous remarks**

- **R-1:** Resolved by H-9a/H-12. The S2 FP_GUARD_RANGE path (1396–1403) is now shown and precedes the finding branch.
- **R-2:** Resolved. NEEDS_MATRIX is in the list of H-9a.
- **R-3:** Resolved. The sentence is deleted.
- **R-4:** Resolved by "in each statement". The after-branches are missing (new R-6).
- **R-5:** Resolved by "not CERTIFIED".
- **R-6:** Open. The recipient list is still asserted, not a condition. The eps_s3 relation is not stated.
- **R-7:** Resolved as a statement (H-11), with the S2 caveat.
- **R-8:** Partly resolved. The majorant is named. Monotonicity is named in the weaker nonnegative form.
- **R-9:** Resolved.
- **R-10:** Partly resolved. `_GUARD` and `UNDERFLOW_THRESHOLD` are now visible (fp.py 35, 52). The behaviour of
  `underflow_scan` is still asserted, not a condition.
- **R-11:** Partly resolved by the test. The `to_dict` coupling serialisation and the absence of a handler in
  `certify` are not shown and not stated as conditions.
- **R-12:** Resolved in content. It is stated as fact rather than as a hypothesis.
- **R-13:** Resolved.
- **R-14:** Not resolved; regressed. The builder paragraph is unchanged and the digit transfer was deleted.
- **R-15:** Open. The wording changed. Placement on every return path is not stated as a condition.
- **R-16:** Resolved by H-12/H-9a, subject to H-9b.
- **R-17:** Open.
- **R-18:** Open. Branch (a) "bit for bit" and Δ_builder ≥ B are still asserted. γ̂ is rounded to nearest. The
  six-rounding guard of line 492 is not stated as the condition.
- **R-19:** Open. Lemma A1's upper factor is unchanged.
- **R-20:** Resolved as an open condition for `compose`, `variational` and `sweep`. The same gap exists inside
  `certify` (new R-4).

**4. Meaning of the lemmas and hypotheses**

- Lemmas A1 to A5 and A1′, A2′ are textually unchanged.
- A3′ changes only in H-7, H-8 and the closing paragraph (H-9 to H-12). The branches (a) to (d) are unchanged.
- No hypothesis was dropped. Finiteness of local amplitudes (H-4) and leak = 0 off S1 (H-6) were added.
- One correction was dropped: the transfer of the digit to the builder paragraph (H-5). Its definition of t and
  |H|_abs is now uncorrected for couplings with repeated sites.

**5. Attempt to break H-9a**

- No path to CERTIFIED for S2, S3, S4, S7 or S8 was found after a model-shift finding, in lines 1336–2000.
- The only things formed with the shift under the finding are the exported radii (2155–2161). They are a record.
- The weak points are the unshown pieces:
  - `_gate` status;
  - `underflow_scan`;
  - lines 2000–2109;
  - `_exact_statement`, which receives `statements`.

**6. Verdicts**

| Item | Verdict |
|---|---|
| H-1 | AGREES-WITH-REMARKS |
| H-2 | AGREES-WITH-REMARKS |
| H-3 | AGREES |
| H-4 | AGREES-WITH-REMARKS |
| H-5 | GAP |
| H-6 | AGREES-WITH-REMARKS |
| H-7 | AGREES-WITH-REMARKS |
| H-8 | AGREES |
| H-9a | AGREES-WITH-REMARKS |
| H-9b | GAP |
| H-10 | AGREES |
| H-11 | AGREES-WITH-REMARKS |
| H-12 | AGREES |

**Overall: GAP.**

**Remarks**

- **R-1.** H-5 makes R-14 worse.
  - Rewrite the builder paragraph so the first factor is the rightmost letter, at the digit of the current shifted
    state, as in lines 154–171.
  - Alternatively, state as a hypothesis that the sites of a coupling are distinct, so the digit of s equals the
    current digit.
  - Do not delete the transfer without one of these.
- **R-2.** H-1: name the monotonicity in the form "|A| ≤ B entrywise ⇒ ‖A‖₂ ≤ ‖B‖₂". This covers ‖M‖₂ ≤ ‖|M|‖₂ for the
  complex M = fl(Ĥ) − H_spec. "On nonnegative matrices" does not.
- **R-3.** H-9b: state as a condition that only S2, S3, S4, S7 and S8 use the shift.
  - Lines before 1336 and 2000–2150 are not shown. `_exact_statement` is not shown.
  - S6 receives `statements`, which carry `model_shift_bound` and `sector_lift_shift` (line 1890).
  - Name eps_s3 = model_shift off the sector path and 0 on it (line 1487).
  - Name Kato–Temple, gap records and export as records that receive the shift.
- **R-4.** The Leak paragraph's "so S1 is FAILED for such a spec" is false above `reference_max_dim` (lines 600–611).
  There `_builder_shift` is called and S1 can be CERTIFIED without a leak test. It is also false on D-02 (lines
  586–599). Qualify it, or add these paths to the open condition of H-6.
- **R-5.** H-9a rests on `_gate` never returning CERTIFIED and on `underflow_scan` reporting a positive value below
  2⁻⁹⁰⁰. Neither is shown. State both as conditions, with lines 2000–2109 not changing statuses.
- **R-6.** H-9a: extend the justification to the branches after the finding branch, reached when its condition on enc
  or kind fails. These are S3 lines 1559, 1594, 1630 and S7 line 1950, all non-certifying. Also note that S2 appends
  nothing if `enclose` returns None without raising.
- **R-7.** H-9a: "no statement that uses the shift" should exclude S1. S1 forms and records the shift and stays
  CERTIFIED. Say "no statement that rests on the shift for its status".
- **R-8.** H-11: S2 on the sector path tests and reports radius + eps_shift, which is the full operator (lines 1433,
  1444). Its evidence `radius_refers_to` says "declared model (spec)" for a sector-block radius (line 1413). Say that
  S2's accuracy test concerns the full operator. Say that A5's S3/S4 transfer is not applied on this path, the lift
  being in `compose` (not shown).
- **R-9.** H-4: state finiteness of the stored local amplitudes as a hypothesis. `LocalSpace` is not shown, and line
  437 would carry a nan into F.
- **R-10.** H-2: placement of the probe on every return path of `certify` is still not stated as a condition. Previous
  R-15 remains open.
- **R-11.** H-7: the test covers one spec and one claim kind and was not run. The `to_dict` coupling serialisation and
  the absence of a handler in `certify` remain conditions.
- **R-12.** Previous R-10, in part: the behaviour of `underflow_scan` remains a condition.
- **R-13.** Previous R-17 remains open.
- **R-14.** Previous R-18 remains open.
- **R-15.** Previous R-19 remains open.
