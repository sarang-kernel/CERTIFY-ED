# Independent re-derivation, ninth round: the fifth amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its fifth amendment (with
the rewritten builder paragraph), the remarks of the eighth round, and the code it names, without the proofs of
section 2; not a human check. UNVERIFIED (D-12). The text below is the re-derivation as written; what was done with
each remark is in `docs/proofs/VERDICTS.md` and in section 1 of `docs/proofs/appA_model-shift.md`.

**Items changed or added**

- I-1. Builder paragraph: f_ℓ is taken at the digit of its site in the state reached after the letters to its right
  have acted, and the rightmost letter acts first. t̂ = fl(⋯fl(fl(c·f̂_L)·f̂_{L−1})⋯f̂₁), with the letters taken from
  the right.
- I-2. Correction: the monotonicity is restated as "|M| ≤ B entrywise ⇒ ‖M‖₂ ≤ ‖B‖₂".
- I-3. Correction: "(that every return of `certify` with statements passes there is a condition)".
- I-4. Correction: the stored local amplitudes are taken to be finite. This is a hypothesis on `LocalSpace`. A nan
  amplitude would be another source of a nan.
- I-5. Correction: `_apply_string` multiplies "in the order of the builder paragraph (rightmost letter first, at the
  digit of the current state)". The old reading "f̂₁ the amplitude of the letter that acts first" is removed.
- I-6. Leak: "S1 is FAILED for such a spec where it builds a stored reference". On D-02 and the matrix-free path above
  `reference_max_dim` the leak is not tested (open condition). The same holds in `compose`, `variational` and `sweep`.
- I-7. A3′ tail: "no statement whose status rests on the shift is CERTIFIED". The shift is passed to S2, and as eps_s3
  (the model shift off the sector path, 0 on it) to S3, S4, S7 and S8. Each has a finding branch. The branches before
  it and after it do not certify.
- I-8. "S1 records the shift and stays CERTIFIED."
- I-9. Conditions:
  - `_gate` never returns CERTIFIED;
  - `underflow_scan` reports every positive value below its threshold;
  - S6 and the code after S8 set no status from the shift.
- I-10. On the sector path, S2 to S4 and S7 concern the producer's sector block. The accuracy test of S2 and the
  exported radii include the shift to the full operator.

**Re-derivation**

I-1.
- Lines 151–171: amp starts at complex(coeff), which is exact. pos runs from len(op)−1 down to 0.
- The digit is read from the current s (line 158). s is shifted after each valid letter (line 171).
- factor = ampvec[digit] times ±1.0. The sign multiply is exact; the complex multiply by (±1 + 0i) adds only exact ±0.
- amp = amp·factor is one rounding per letter. The formula t̂ = fl(⋯fl(fl(c·f̂_L)·f̂_{L−1})⋯f̂₁) is exact to the code.
- The exact monomial follows the same integer state path, so f_ℓ and f̂_ℓ are taken at the same digit.
- The rounding count is unchanged (L products, L amplitude roundings, m−1 sums), so A1 is unaffected.
- Some claims rest on `LocalSpace`, which is not shown: "real, or purely imaginary for S^y", "exact for spin-½ and
  fermions" and "one rounding for S ≥ 1 and bosons". This content is unchanged from before but is still asserted, not
  stated as a hypothesis.

I-2.
- True. ‖Mx‖₂ ≤ ‖|M||x|‖₂ ≤ ‖B|x|‖₂ ≤ ‖B‖₂‖x‖₂.
- This holds for complex M and real nonnegative B. It covers ‖M‖₂ ≤ ‖|M|‖₂.
- The letter B collides with B of Lemma A3′.

I-3.
- Lines 2109–2116 downgrade every CERTIFIED statement except id "S6.exact_recheck".
- If S6 carries another id, it is downgraded too, which is the safe direction.
- Placement on every return path is not shown. Stating it as a condition is enough.

I-4.
- Stating it as a hypothesis is enough.
- Line 437 does not carry a nan into F. Python's max(F, nan) keeps F, because nan > F is false.
- A nan amplitude therefore leaves F understated rather than nan.
- A nan amplitude that is reached makes amp nan. amp != 0 holds, so the monomial is kept.
- `modulus_up` (assumed nan) and `np.max` make r̂ nan. rc is nan, branch (c) applies, and the result is +∞.
- A nan amplitude that is not reached does not matter.
- The parenthetical is true for the build but not for F.

I-5.
- Matches lines 154–171 and is consistent with I-1.
- "Each component is one real product, rounded once" needs the stored purely imaginary amplitudes to have real part
  exactly 0. That is the unshown `LocalSpace` claim of I-1.

I-6.
- Non-sector stored path:
  - Line 613 builds with return_leak=True. Line 627 returns FAILED for leak > 0, before line 631.
  - Line 195 covers products that underflow; line 218 covers squares that underflow and a nan sum.
  - The claim holds there.
- D-02 (lines 586–599) and the matrix-free path (lines 600–611) have no leak test. Correctly stated as open.
- Sector path:
  - S1 builds a stored reference: the U(1) block from `restrict_to_u1`, or the full space.
  - No leak is computed (lines 538–545).
  - The full space cannot leak, since out-of-range digits are invalid, not leaving.
  - Leak 0 on the U(1) block rests on `restrict_to_u1`, which is not shown. The evidence string only asserts "exactly
    invariant; leak 0".
  - So "S1 is FAILED for such a spec where it builds a stored reference" is not what the code does on the sector path.
  - The sentence is unsupported there and is neither a condition nor an open item.

I-7. Checked branch by branch, with underflow true. Underflow true implies nonfinite false, because the scan runs only
for finite claims.
- S2:
  - Gate, then X None (NOT_CHECKED), then gr_findings (INCONCLUSIVE).
  - With enc not None, line 1473 overrides any st to INCONCLUSIVE.
  - enc None with no exception and no gr_findings appends nothing. That is not CERTIFIED but is not mentioned.
- S3:
  - Line 1510 catches every enc not None of kind lowest, window or all.
  - With enc None: line 1517 (INCONCLUSIVE), 1543 (kind all, INCONCLUSIVE), 1547–1558 (NOT_CHECKED), 1559
    (INCONCLUSIVE), 1594 and 1630 (NOT_CHECKED).
  - Kind subset with enc reaches 1630.
  - None certify.
- S4: line 1694, 1699, then 1702. Complete.
- S7:
  - Line 1921 catches kind all or lowest with enc.
  - Otherwise truncated_record and spectrum_record are None, because both need enc. So 1928 and 1958 are unreachable
    and 1950 is NOT_CHECKED.
  - Complete.
- S8:
  - Lines 1987 and 1990 catch every case under underflow.
  - Later branches (after line 2000) are not shown.
  - That eps_s3 is passed to S8 is not visible in the code shown.
- eps_s3 = model_shift if audit is None else 0 (line 1487). Off the sector path, eps_shift = model_shift (line 1346),
  so the naming is exact.
- Under a finding, window stays None. The Kato–Temple bounds, gap records and S7 records are therefore not formed.
- The exported radii (lines 2153–2161) are still formed with eps_shift. They are arrays, not statuses.

I-8.
- Nothing in lines 1336–2000 modifies statements[0]. True.
- "stays CERTIFIED" presumes S1 was CERTIFIED. S1 may be FAILED or INCONCLUSIVE, and the probe at line 2115 can
  downgrade it.
- S1 also uses Δ_builder in `_spec_not_hermitian`, but only to FAIL. This is consistent with A3′ being an upper bound
  in any range.

I-9.
- Stating these as conditions is enough for `_gate` and `underflow_scan`.
- "the code after S8 sets no status from the shift" is weaker than what the conclusion needs. The conclusion needs
  that no code after a statement is formed raises it to CERTIFIED. The probe code shown only lowers statuses.
- The rest of S8 after line 2000 is not "after S8". It is unshown, but reachable only when underflow is false, if the
  chain stays elif.
- Statements formed before line 1336, other than S1, are not covered.

I-10.
- Line 1444 tests radius + eps_shift against the target. eps_shift = up(e + model_shift) on the sector path.
- Lines 2155–2161 export with eps_shift.
- S3, S4 and S7 use eps_s3 = 0 (lines 1487, 1896, 1906). The gap records say "sector block" (line 1645). True.
- e comes from `_subspace_shift`, which is not shown.
- Lines 1444 and 1452 add in round-to-nearest, not `add_up`. A sum within half an ulp of the target can pass the test.
- The `radius_refers_to` field (line 1413) still says "declared model (spec)" for a sector-block radius. Not addressed.

**Previous remarks**
- R-1: resolved, by rewriting the builder paragraph.
- R-2: resolved.
- R-3: in part.
  - eps_s3 is named. S6 and the code after S8 are stated as a condition.
  - Kato–Temple bounds (lines 1672–1680) and the S7 truncated upper bound (line 1911) are not named among the records
    formed with the shift.
  - Code before line 1336 is not covered.
- R-4: resolved for D-02 and the matrix-free path. The sector U(1) path is left unsupported (see I-6).
- R-5: stated as a condition, but weaker than asked (see I-9).
- R-6: resolved for the after-branches. The S2 empty-append case is not noted.
- R-7: resolved.
- R-8: in part. The S2 accuracy test is stated. The `radius_refers_to` mismatch and the lift in `compose` are left open.
- R-9: resolved as a hypothesis, but its premise about line 437 is inaccurate (see I-4).
- R-10: resolved as a condition.
- R-11: left open.
  - The test sentence is unchanged. One spec, one claim kind, not run.
  - `to_dict` is shown only to line 150, so whether it uses `Term.to_json` is not shown.
  - The absence of a handler in `certify` is not shown.
- R-12: resolved as a condition.
- R-13, R-14, R-15: no visible change addresses them. Left open, unless previous R-18 was the letter order, which I-1
  now fixes.

**Meaning and hypotheses**
- Lemmas A1 to A3, A1′ to A3′, Theorems A4 and A5, and Hypothesis H are textually unchanged.
- I-1 corrects the definition of f_ℓ to the operator semantics. The bounds are unchanged.
- No hypothesis was dropped. Finite amplitudes moved from an assertion to a hypothesis.
- The leak assumption leak = 0 is kept, with new open paths.

**Break attempts**
- Repeated sites in a coupling: I-1 now handles them, since the digit is read from the shifted state.
- A nan amplitude: it does not reach F (Python max), but it does reach r̂ when it is reached, giving +∞.
- Underflow with kind subset or window and enc None, across S3, S7 and S8: no certifying branch is reachable.
- Sector path with a leaking U(1) spec: no shown test. This is the I-6 gap.
- Accuracy test at line 1444: rounded to nearest, not directed.

**Verdicts**
- I-1: AGREES-WITH-REMARKS (R-1).
- I-2: AGREES-WITH-REMARKS (R-2).
- I-3: AGREES.
- I-4: AGREES-WITH-REMARKS (R-3).
- I-5: AGREES-WITH-REMARKS (R-1).
- I-6: GAP (R-4).
- I-7: AGREES-WITH-REMARKS (R-5, R-6).
- I-8: AGREES-WITH-REMARKS (R-7).
- I-9: AGREES-WITH-REMARKS (R-8).
- I-10: AGREES-WITH-REMARKS (R-9, R-10).

Overall: GAP.

**Remarks**
- R-1. Some claims about `LocalSpace` are asserted, not shown:
  - local amplitudes real or purely imaginary, with real part exactly 0 for S^y;
  - exact for spin-½ and fermions;
  - one square-root rounding for S ≥ 1 and bosons.
  
  State them as hypotheses beside finiteness.
- R-2. Rename B in "|M| ≤ B entrywise ⇒ ‖M‖₂ ≤ ‖B‖₂". B is defined in Lemma A3′.
- R-3. Line 437 uses Python max, which keeps F when the amplitude modulus is nan. A nan amplitude leaves F
  understated, not nan. The hypothesis covers this, but say it.
- R-4. Leak paragraph, sector path:
  - S1 builds a stored reference (U(1) block or full space) without a leak test (lines 538–545).
  - The full space cannot leak.
  - Leak 0 on the U(1) block rests on `restrict_to_u1`, which is not shown.
  - Restrict "S1 is FAILED" to the non-sector stored path. State the U(1) invariance as a condition.
- R-5. "passes ... as eps_s3 to S8": S8's use of eps_s3 lies after line 2000 and is not shown. Mark it as asserted
  about unshown code, or as a condition.
- R-6. S2 appends no statement when `enclose` returns None without raising. It is harmless, but it was asked for
  (previous R-6).
- R-7. Replace "stays CERTIFIED" with "keeps its status". S1 may be FAILED or INCONCLUSIVE, and the probe can
  downgrade it.
- R-8. Strengthen the condition of I-9:
  - "code after the statements are formed lowers statuses only, never sets CERTIFIED";
  - include the part of S8 after line 2000;
  - include any statement formed before line 1336 other than S1.
- R-9. Lines 1444 and 1452 compare radius + eps_shift to the target in round-to-nearest, not `add_up`. Note it, or
  state it as an open item.
- R-10. The evidence field `radius_refers_to` (line 1413) still says "declared model (spec)" for a sector-block
  radius. The lift of S3/S4 in `compose` (not shown) is not stated. Previous R-8 is open in part.
- R-11. Name the Kato–Temple bounds (lines 1672–1680) and the S7 truncated upper bound (line 1911) among the records
  formed with the shift. Note that under an UNDERFLOW_RISK finding the exported radii are still formed with eps_shift.
- R-12. Previous R-11 is open. The test is not run, covers one spec and one claim kind, and the `to_dict` path and the
  absence of a handler are not shown.
- R-13. Previous R-13, R-14 and R-15 (earlier R-17 to R-19) show no change and remain open, except where they concern
  the letter order now fixed by I-1.
