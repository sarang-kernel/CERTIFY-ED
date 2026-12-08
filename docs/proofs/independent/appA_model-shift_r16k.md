# Independent re-derivation, twelfth round: the eighth amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its eighth amendment, the
remarks of the eleventh round, and the code it names, without the proofs of section 2; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with each remark is in `docs/proofs/VERDICTS.md`
and in section 1 of `docs/proofs/appA_model-shift.md`.

**Changes**

L-0. Builder paragraph. Compared sentence by sentence with the version before the amendment, it is textually
identical. Nothing in it was rewritten.

L-1. Correction paragraph. "a nan amplitude would leave F too small, since `modulus_up` gives nan for it and Python's
`max` keeps F" becomes "a nan amplitude could leave F too small or make it +∞".

L-2. Leak paragraph, added: "(that `u1_state_set`, `index_of` and `_finalize` are correct is a condition)".

L-3. Leak paragraph, added: "and S1 still records the assumption that CERTIFY-ED built it (open condition)". This is
for the case of a caller-supplied full reference.

L-4. Lemma A3′. "S8 is INCONCLUSIVE before it reaches `degeneracy_counts`" becomes "S8 is not CERTIFIED and does not
reach `degeneracy_counts`, to which it passes eps_s3 otherwise (it is NOT_CHECKED for an eigenvalue-only claim and
INCONCLUSIVE with enclosures)".

L-5. Lemma A3′. "The records formed with the shift use directed operations: …" becomes "Among the records formed with
the shift, the intervals of S7 …, its truncated upper bound, the Kato–Temple bounds, the gap records … and the
exported radii … add it with `add_up` and `sub_down` (that the functions not shown with this appendix do so is a
condition)".

L-6. Lemma A3′. "the cluster bounds of S4 are `up` of sums rounded to nearest, whose factor covers one rounding of a
normal result" becomes "the shift terms of S4 (the cluster bounds, Davis–Kahan, the labels) belong to
`E-07_davis_kahan.md` and to Corollary C12′ of `labels_underflow.md`, not to this appendix".

L-7. Accuracy test of S2. Added "the target, itself rounded to nearest in the default case". "by one rounding" becomes
"by a rounding".

L-8. Accuracy test of S2. "the bounds are the directed values of the evidence fields and of the exported arrays (the
summary prints the rounded sum to three digits)" becomes "the bound is the directed sum of the exported arrays (the
evidence holds radius and shift separately, and the summary prints them, or their rounded sum on the sector path)".

No other sentence of section 1 differs. This includes Lemmas A1 to A3, Theorems A4 and A5, Hypothesis H, and Lemmas
A1′ and A2′.

**Re-derivation**

L-0. The paragraph agrees with `_apply_string` (lines 145–172).
- The coupling is the start value (line 152).
- The letters are taken from the right (line 154).
- The local amplitude is read at the current digit (line 161).
- The Jordan–Wigner factor is an exact ±1 (line 168).
- One product per letter (line 169).
- The entry is a COO→CSR sum of duplicates (lines 209–210).
- `_finalize` (line 213) is not shown. That it does not change the entries is implicit.
- "At most m monomials" needs at most two components per letter. That is a stated hypothesis on `LocalSpace`.
- The paragraph is unchanged, so there is no amendment to judge.
- Verdict: AGREES-WITH-REMARKS (R-1).

L-1. True as far as the code shown goes.
- Line 437 is `F = max(F, float(np.max(modulus_up(a))))`. Python's `max(F, x)` returns F unless x > F, and nan > F is
  false.
- So a nan from `modulus_up` keeps F. A +∞ makes F = +∞. A finite value for nan leaves F not a bound.
- `modulus_up(nan)` itself is not shown. The new wording ("could") no longer asserts its value.
- Under the stated finiteness hypothesis the clause is moot.
- Verdict: AGREES.

L-2. The condition is adequate and complete for "leak 0 ⇒ the U(1) block is exactly invariant", given the code shown.
- `build_bitwise` sees every monomial with ok true. That covers kept monomials (lines 201–204) and dropped ones whose
  amplitude is 0 with c ≠ 0 (lines 195–198).
- ok false arises only from an invalid digit (an exact zero action) or a stored amplitude that is exactly 0. A stored
  amplitude is 0 only when the exact one is, by the amplitude hypotheses: a rounded square root of a positive number
  is positive.
- `restrict_to_u1` returns a block only after leak = 0 (lines 204–206). The cache holds only such blocks.
- It also returns a block only when every row of V is found (lines 209–211).
- `digit_sum` need not be in the condition. Invariance of `st` is what the leak tests, whatever `st` is.
- Verdict: AGREES.

L-3. True.
- With `H_full_ref` given, `red` is None (line 538) and `audit_space` is not set. So neither leak nor Hermiticity is
  tested.
- `bshift` is computed for the full space at line 564.
- Line 581 records "full-space reference built by CERTIFY-ED from the spec (bitwise path)" unconditionally.
- The amendment states this as an open condition.
- Verdict: AGREES-WITH-REMARKS (R-2).

L-4. Re-derived from lines 1976–2010 with underflow = true.
- The gate gives the gate status. Not CERTIFIED, under the stated condition on `_gate`.
- `gr_findings` with X present gives INCONCLUSIVE (FP_GUARD_RANGE).
- enc None gives NOT_CHECKED.
- Otherwise the result is INCONCLUSIVE (UNDERFLOW_RISK) at line 1990, before line 2010.
- So "not CERTIFIED and does not reach `degeneracy_counts`" is true. "passes eps_s3 otherwise" matches line 2010.
- The parenthetical is incomplete. enc is None not only for an eigenvalue-only claim. It is also None when S2 was
  gated, since the scan at line 1366 runs regardless of the S2 gate, and when `enclose` returned None (previous R-8).
  Both give NOT_CHECKED with vectors present.
- "INCONCLUSIVE with enclosures" holds except under an S8 gate. enc ≠ None implies `gr_findings` is empty, because enc
  is formed only when `gr_findings` is empty and stays None if it raises.
- The main claim is correct.
- Verdict: AGREES-WITH-REMARKS (R-3).

L-5. Checked against the lines shown.
- Truncated upper bound: `add_up(nb, eps_s3)` (line 1911).
- Kato–Temple: `sub_down`/`add_up` at lines 1672–1674 and 1680. It runs off the sector path only (`audit is None`,
  line 1652), so eps_s3 is the model shift there.
- Gap records: `add_up(enc.radius, eps_s3)` (line 1643), gated on S2 and S3 CERTIFIED (line 1640).
- Exported radii: `add_up(…, _shift)` (lines 2160–2161). These are formed whenever enc is present, so also under a
  finding.
- Not shown, and stated as a condition: `intervals_from_enclosure` (S7) and `gap_records`.
- "Among" makes the list non-exhaustive, as asked.
- The decisive steps of S3 in `_certify_lowest` (lines 711–713, 753–755, 776–778, 819) are also directed. The
  to-nearest expressions at lines 717, 742, 744 and 767–769 only choose probe shifts.
- Verdict: AGREES.

L-6. The removed sentence was the one found insufficient. The replacement is a pointer to two documents not shown.
- It is not phrased as a condition.
- For Davis–Kahan (line 1782, `model_shift=eps_s3`) and the labels (line 1837) the attribution is plausible.
- For the cluster bound (lines 1739–1748) it is doubtful. The comment there derives the 3.5 and `lip` factors from
  Theorem 2′ and Theorem 4 (the ρ/ε Lipschitz argument), not from Davis–Kahan.
- A rough count for line 1748 gives about seven relative roundings including that of `up` itself. That is three in t =
  (1+η)/(1−η), about one more through the square root and the sum, plus the product and the sum. (1 + 8u)(1 − u)^7 ≥ 1
  for normal operands, so the first option of the previous R-2 was available.
- Line 1747 has two roundings plus that of `up`.
- Verdict: AGREES-WITH-REMARKS (R-4).

L-7. True.
- Line 1444 compares `enc.radius.max() + eps_shift` to nearest with `target`.
- In the default case the target is `DEFAULT_REL_ACCURACY * max(1.0, Hn_)`, one product to nearest (line 1440).
- "Exceeds the target by a rounding" understates it. In the worst case the exact sum can exceed the exact presumed
  target by the rounding of the sum plus the rounding of the target.
- It only affects the accuracy presumption, not a bound.
- Verdict: AGREES-WITH-REMARKS (R-5).

L-8. True for the CERTIFIED summary.
- The evidence holds `max_radius`, `model_shift` and `sector_lift_shift` separately (lines 1405–1412).
- Off the sector path the CERTIFIED summary prints radius and "+model shift" separately (line 1435). On the sector
  path it prints the radius and the rounded sum (line 1433).
- The directed sum is only in the exported arrays (lines 2155–2161). These drop a non-finite shift, as stated.
- Incomplete: the FAILED summary (line 1464) and the IMP-13 INCONCLUSIVE summary (lines 1456–1458) print rounded sums
  on both paths.
- Verdict: AGREES-WITH-REMARKS (R-6).

**Previous remarks**

- R-1: resolved (L-4). The parenthetical is incomplete; see R-3 below.
- R-2: moved out of the appendix by a pointer (L-6). Not stated as a condition, and the target document of the cluster
  bound is uncertain.
- R-3: resolved. It is now a condition for the functions not shown (L-5). The list is non-exhaustive, and Davis–Kahan
  and the labels are named (L-6).
- R-4: resolved (L-1).
- R-5: resolved as a condition (L-2).
- R-6: resolved as an open condition (L-3). The code is unchanged.
- R-7: resolved (L-7, L-8), with the two small gaps above.
- R-8: left open. No change.
- R-9: left open. `radius_refers_to` at line 1413 and the lift in `compose` are unchanged.
- R-10: left open. No change.
- R-11: left open. The sentence is not added and no condition is stated.
  - The fact holds. Every return of `_certify_lowest` other than line 782 has window None. Line 782 returns CERTIFIED,
    recorded at line 1625.
  - `window` is otherwise set only for kind "all" (line 1541).
  - So line 1928 is reached only with S3 CERTIFIED at formation.

**Meaning of the lemmas and hypotheses**

- Lemmas A1 to A3, A1′ to A3′ (up to the S8 sentence), Theorems A4 and A5, and Hypothesis H are unchanged word for word.
- No hypothesis was dropped. The finite-amplitude hypothesis stays. L-2 and L-3 add conditions.
- The removed S4 sentence was a claim, not a hypothesis.
- The S8 sentence now follows the "Conditions of this sentence" list. Its gate case needs the condition on `_gate`,
  which applies but is not repeated.

**Attempts to break the new claims**

- L-1: a nan amplitude actually used on `states` passes `amp != 0` (nan ≠ 0 is true). It makes r̂ nan if
  `modulus_up(nan)` is nan; then line 489 goes to branch (c) and the shift is +∞. Only a finite `modulus_up(nan)`
  would give a finite shift for a nan build. The clause does not claim otherwise. The hypothesis excludes it.
- L-2: a monomial that underflows to 0 and leaves is caught at lines 195–198. A nan leak2 with `leaves` set returns
  2⁻¹⁰⁷⁴ (line 218). No counterexample found.
- L-4: the S2 gate together with an underflow finding gives S8 NOT_CHECKED "eigenvalue-only claim" with vectors
  present. This contradicts the parenthetical, not the main claim.
- L-5: on the sector path eps_s3 = 0, and S7, gap and Kato–Temple add no shift. This is consistent with "S2 to S4 and
  S7 concern the producer's sector block".
- L-8: the FAILED summary prints `enc.radius.max() + eps_shift` rounded to nearest off the sector path. This
  contradicts "the summary prints them" read literally for all statuses.

**Verdicts**

- L-0: AGREES-WITH-REMARKS
- L-1: AGREES
- L-2: AGREES
- L-3: AGREES-WITH-REMARKS
- L-4: AGREES-WITH-REMARKS
- L-5: AGREES
- L-6: AGREES-WITH-REMARKS
- L-7: AGREES-WITH-REMARKS
- L-8: AGREES-WITH-REMARKS

Overall: AGREES-WITH-REMARKS. Previous R-8 to R-11 are carried open.

**Remarks**

- R-1. The builder paragraph is unchanged, despite being described as rewritten. That `_finalize` leaves the entries
  as sums of monomials is implicit. State it as a condition, as L-2 now does.
- R-2. The assumption string at line 581 still reads as a fact in the certificate. The amendment documents it but does
  not change it. Consider having the code record "caller-supplied full reference" when `H_full_ref` is given.
- R-3. Replace the S8 parenthetical with: "it has the gate status under a gate, is INCONCLUSIVE under FP_GUARD_RANGE,
  NOT_CHECKED when no enclosure was formed (an eigenvalue-only claim, a gated S2, or `enclose` returning None), and
  INCONCLUSIVE otherwise". Repeat that it rests on `_gate` never returning CERTIFIED.
- R-4. Phrase the S4 deferral as a condition: "that `E-07_davis_kahan.md` and Corollary C12′ cover the shift terms of
  lines 1739–1749, 1782 and 1837 is a condition". The cluster bound at lines 1746–1748 is argued from Theorem 2′ and
  Theorem 4, not from Davis–Kahan. Name its document or state it as open. A count of about seven relative roundings at
  line 1748, covered by (1 + 8u) for normal operands, would discharge it here.
- R-5. In the accuracy test, write "by up to two roundings (the sum and, in the default case, the target)".
- R-6. Restrict "the summary prints them" to the CERTIFIED summary. The FAILED and IMP-13 INCONCLUSIVE summaries print
  rounded sums on both paths.
- R-7. Previous R-8 (no S2 statement when `enclose` returns None) is open. It now also affects the S8 parenthetical
  (R-3).
- R-8. Previous R-9 (`radius_refers_to`, line 1413; the lift in `compose`) is open.
- R-9. Previous R-10 and R-11 are open.
- R-10. Previous R-12 is still neither added as a fact nor kept as a condition. Re-derived here, the fact holds: line
  1928 is reached only with S3 CERTIFIED at formation (window ≠ None only from line 782 for kind "lowest").
