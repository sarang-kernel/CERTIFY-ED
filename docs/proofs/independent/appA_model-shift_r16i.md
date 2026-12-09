# Independent re-derivation, tenth round: the sixth amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its sixth amendment, the
remarks of the ninth round, and the code it names, without the proofs of section 2; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with each remark is in `docs/proofs/VERDICTS.md`
and in section 1 of `docs/proofs/appA_model-shift.md`.

Review of the amendment to section 1 (model shift, Appendix A statement)

1. Changed or added text

J-1. The builder paragraph at the start of section 1. The task calls it rewritten. It is word for word the same before
and after the amendment.

J-2. Correction. In "|M| ≤ B entrywise ⇒ ‖M‖₂ ≤ ‖B‖₂", B is renamed N.

J-3. Correction. The LocalSpace sentence now states hypotheses on `LocalSpace.shift_components`:
- finite amplitudes;
- real or purely imaginary, with real part exactly 0 for S^y;
- exact for spin ½ and fermions;
- one square-root rounding for S ≥ 1 and bosons.

It adds "a nan amplitude would leave F too small, since Python's `max` keeps F". It drops "a nan amplitude would be
another source of a nan".

J-4. Leak. "S1 is FAILED ... where it builds a stored reference" is restricted to "for `states` (the path without a
sector audit)".

J-5. Leak. New sentence: on the sector path the audit space is either the full space, which no monomial leaves, or a
U(1) block, which `restrict_to_u1` returns as exactly invariant (stated as a condition).

J-6. Lemma A3′. "S1 records the shift and stays CERTIFIED" becomes "keeps its status".

J-7. Lemma A3′. The conditions now read: S6, the statements formed before the scan other than S1, and the code after
the statements are formed "(the rest of S8, which passes eps_s3 to `degeneracy_counts`, and the probe) only lower
statuses, never set CERTIFIED from the shift".

J-8. Lemma A3′. The records formed with the shift now list:
- the S7 intervals and the S7 truncated upper bound;
- the Kato–Temple bounds;
- the gap records;
- the exported radii, "which are formed also under a finding".

All are said to use directed operations.

J-9. Lemma A3′. New sentence: the S2 accuracy test compares radius + shift with the target, rounded to nearest. It
decides only presumed accuracy. The enclosure that S2 states and exports is the directed one.

2. Re-derivation

J-1. No change was made.
- The paragraph still asserts the LocalSpace properties as facts: real or imaginary, exact, one rounding.
- It still ends "(otherwise S1 is FAILED)" without restriction. That is false on the D-02 path (lines 587–599), on the
  matrix-free path above `reference_max_dim` (lines 600–611), and on every sector path (lines 536–583). None of these
  runs a leak test that fails S1.
- J-3 points back to this paragraph ("as in the builder paragraph"), but this paragraph states facts, not hypotheses,
  and does not say "real part exactly 0".
- The amended Leak paragraph now contradicts the last parenthesis.
- Verdict: GAP.

J-2. True. For nonnegative N, ‖M‖₂ ≤ ‖|M|‖₂ ≤ ‖N‖₂. N clashes with no symbol in section 1; `N = n_sites` exists only
in code. Verdict: AGREES.

J-3. The hypotheses are complete for the claim "each component is one real product, rounded once".
- Line 152 starts from complex(coeff). Lines 168–169 multiply by a real ±1 or by a stored factor with one component
  exactly 0.
- NumPy's complex multiply with one zero component of a finite factor adds an exact ±0.

The nan clause checks out against line 437. F starts at 0.0. Python `max(F, nan)` returns F, because `nan > F` is
False. So F is never nan, and it understates a nan amplitude.

The clause also relies on `modulus_up` returning nan for a nan input, which is not shown. If it returned +∞, F would
be +∞, not "too small". Under the finiteness hypothesis this does not matter.

Verdict: AGREES-WITH-REMARKS.

J-4. True on the shown path.
- Line 613 builds with `return_leak=True`. Line 627 returns FAILED for leak > 0.
- The only earlier return is the cross-construction branch (line 619). It requires `states.label == "full"`, where
  leak = 0 because no valid monomial leaves the full space (lines 160, 170–171).
- On FAILED by leak, `model_shift_bound` is not yet set (line 631 follows). This is harmless.

Verdict: AGREES.

J-5. The two named cases are correct.
- Full space: `valid` keeps every digit in range, so an ok monomial ends in the full space. This rests on `index_of`,
  which is not shown.
- U(1) block: `restrict_to_u1` is now shown. It returns a block only when `build_bitwise(..., return_leak=True)`
  reports leak = 0 (lines 204–206), with the leak semantics of lines 194–218. The cache stores only leak-0 blocks
  (lines 207–208).
- So the condition can be reduced to the shown leak test plus `u1_state_set` and `index_of`, which are not shown.

The dichotomy is incomplete. When the caller supplies `H_full_ref`:
- `restrict_to_u1` is not called (line 538), and `audit_space` is not set;
- the audit uses the caller's matrix;
- `model_shift_bound` is `_builder_shift(spec, None)` (line 564), a bound on CERTIFY-ED's own full build, not on the
  caller's matrix.

That the caller's matrix is the spec operator is untested, and so is everything leak would cover. The Hypothesis H
paragraph lists this path. The Leak paragraph does not.

Verdict: AGREES-WITH-REMARKS.

J-6. True for lines 1336–2000. They read `statements[0]` and never write it. The probe (lines 2113–2116) can lower S1,
and "keeps its status" refers to the finding, so this is consistent.
- "S1 records the shift" holds on the paths that reach `model_shift_bound`.
- On the sector path a finding can come from e alone, with S1 FAILED or INCONCLUSIVE and model_shift = 0 (lines
  1344–1350). S1 still recorded the shift there (line 564).

Verdict: AGREES.

J-7. The probe part is true: it only lowers CERTIFIED to INCONCLUSIVE.

The S8 part is literally false. The rest of S8 sets CERTIFIED (line 2013) from `degeneracy_counts(...,
eps_shift=eps_s3)` (line 2010). It is unreachable under a finding, because the branch at line 1990 precedes the `else`
at line 2002, and lines 2003–2020 sit inside that `else`. This is now shown. So it is a fact, not a condition, and
should be stated as one.

"Only lower statuses" is the wrong form for statements that set their own status, such as S6 and the statements before
the scan. The intended condition is "set no status from the shift" or "are not CERTIFIED on account of the shift".

The parenthesis reads as an exhaustive list. Code between line 2020 and line 2105, and after line 2117, is not shown
and is not named.

S6 receives the list `statements` (line 1890) and could read S2's status. The condition covers this.

S5 (line 1878) receives enc but not the shift, so it does not fall under this sentence. A finding on the stored
operands is not covered by it either; that is outside the amendment.

Verdict: AGREES-WITH-REMARKS.

J-8. Checked against the shown code:
- Kato–Temple: `add_up` and `sub_down` (lines 1672–1680). True. The recorded "width" (line 1683) is a to-nearest
  difference, but it is not a bound.
- S7 truncated upper bound: `add_up` (line 1911). True.
- Gap records: `_rad` is formed with `add_up` (line 1643) and needs S2 and S3 CERTIFIED (line 1640). True.
  `gap_records` is not shown.
- S7 intervals: `intervals_from_enclosure(enc, eps_s3)` is not shown. That it uses directed operations is asserted
  about unshown code.
- Exported radii: `add_up` (line 2160), formed whenever enc is not None (line 2153), so also under a finding. True.

The list omits the S4 cluster records. These use `up(rho + 2.5·eps_s3)` and `up(eps + lip·eps_s3)` (lines 1747–1748),
which are to-nearest sums with a guard, not `add_up`/`sub_down`. It also omits `rad_m` (line 1749). Under a finding S4
is not reached (line 1702), but without one these are records formed with the shift.

Verdict: AGREES-WITH-REMARKS.

J-9. The code matches: line 1444 compares a to-nearest sum, and target is itself a to-nearest product (line 1440). A
sum that rounds down can keep CERTIFIED with an exact radius + shift up to half an ulp above target. The sentence
implies this but does not say it.

"The enclosure that S2 states ... is the directed one" is true of `enc.radius` and of the evidence fields (max_radius,
model_shift, sector_lift_shift, recorded separately). It is not true of the summary text: lines 1433, 1457 and 1464
print a to-nearest sum at three significant digits, which can understate.

"Rounded to nearest" is ambiguous between the sum and the target. Both are to nearest.

Verdict: AGREES-WITH-REMARKS.

3. Previous remarks
- R-1: resolved in the Correction (J-3). The builder paragraph still asserts the same properties as facts (J-1).
  Partly resolved.
- R-2: resolved.
- R-3: resolved, subject to `modulus_up(nan)` being nan, which is not shown.
- R-4: resolved in the Leak paragraph. The builder paragraph is unchanged. The caller-supplied reference is not
  covered (J-5). The U(1) condition is stated, and could now be reduced to shown code. Partly resolved.
- R-5: resolved. Lines 2002–2010 are now shown and named.
- R-6: left open. With no gr_findings, a `None` from `enclose` gives no S2 statement (lines 1394–1404). That `enclose`
  can return None is not shown.
- R-7: resolved.
- R-8: mostly resolved. The wording is wrong for S8 and for status-setting statements, and the list may read as
  exhaustive (J-7).
- R-9: stated as a note. Resolved, with the remarks of J-9.
- R-10: left open. Line 1413 is unchanged, and the lift in `compose` is not stated.
- R-11: resolved. The S4 records and the unshown S7 intervals are new gaps (J-8).
- R-12: partly resolved, through the newly shown code, not through any change of wording.
  - Shown: the `to_dict` path (lines 147–158, 36–40, 49–52), where `allow_nan=False` raises ValueError for nan or ±∞
    in either component; and the unguarded `spec.sha256()` at line 534.
  - Still open: the test is not run, it covers one spec and one claim kind (lines 221–231), and the absence of a
    handler in `certify` before line 1336 is not shown.
- R-13: left open. No change addresses previous R-13 to R-15 beyond the letter order.

4. Meaning of the lemmas
Lemmas A1 to A5, A1′ to A3′, Hypothesis H and Theorems A4 and A5 are textually unchanged. No hypothesis was dropped.
The finiteness hypothesis on the amplitudes is kept, and the realness, exactness and rounding hypotheses are added.
The dropped clause "another source of a nan" was a remark, not a hypothesis. The conditions sentence was widened, not
narrowed.

5. Attempts to break the new claims
- "Otherwise S1 is FAILED" (builder paragraph): broken on the D-02, matrix-free and sector paths.
- "On the sector path the audit space is the full space or a U(1) block": broken when the caller supplies `H_full_ref`.
- "The rest of S8 ... never sets CERTIFIED from the shift": broken without a finding (line 2013). It holds under a
  finding by line 1990.
- "Records formed with the shift use directed operations": broken for the S4 cluster records (lines 1747–1748).
- "The enclosure that S2 states is the directed one": broken for the summary text, which is to-nearest and printed at
  3 digits.
- "Restrict_to_u1 returns exactly invariant": holds by lines 204–206, subject to `u1_state_set` and `index_of`.
- "Kato–Temple and S7 truncated bound use `add_up`/`sub_down`": holds.
- "Exported radii are formed under a finding": holds.
- Outside the amendment: S7 truncated is CERTIFIED at line 1928 when window is not None and the intervals are counted,
  without testing that S3 is CERTIFIED. Whether `_certify_lowest` returns window = None for a non-CERTIFIED S3 is not
  shown.

6. Verdicts
J-1 GAP. J-2 AGREES. J-3 AGREES-WITH-REMARKS. J-4 AGREES. J-5 AGREES-WITH-REMARKS. J-6 AGREES. J-7
AGREES-WITH-REMARKS. J-8 AGREES-WITH-REMARKS. J-9 AGREES-WITH-REMARKS.

Overall: GAP.

Remarks
R-1. The builder paragraph was not rewritten. Do two things there:
- Restrict "(otherwise S1 is FAILED)" to the non-sector stored path, or point to the Leak paragraph.
- Mark the LocalSpace properties as the hypotheses of the Correction, including "real part exactly 0 for S^y".

R-2. Leak paragraph: add the sector path with a caller-supplied `H_full_ref`. There the leak is untested, and so is
the identity of the caller's matrix with CERTIFY-ED's build, which `model_shift_bound` bounds (line 564). State both
as an open condition.

R-3. The U(1) condition can be discharged. `restrict_to_u1` returns a block only with leak = 0 (lines 204–206, cache
lines 207–208). What remains a condition is `u1_state_set`, `index_of` and `_finalize`.

R-4. Rewrite the condition of J-7:
- For S8, state as a fact that under a finding line 1990 makes S8 INCONCLUSIVE before line 2002, so lines 2003 onward
  are not reached.
- Replace "only lower statuses" by "set no status from the shift".
- Make the parenthesis non-exhaustive, so that it covers code between line 2020 and line 2105 and after line 2117.

R-5. J-3: the nan clause assumes `modulus_up(nan)` is nan. It is not shown. Say so, or state "F may understate or be
+∞".

R-6. J-8: the S7 intervals (`intervals_from_enclosure`) and `gap_records` are not shown, so their directed rounding is
asserted. Also, the S4 cluster records are formed with the shift through `up()` of to-nearest sums (lines 1747–1749).
Name them, and the rounding they use.

R-7. J-9:
- Say that the to-nearest test can keep CERTIFIED when the exact radius + shift exceeds the target by up to one
  rounding.
- Name both the sum and the target as rounded to nearest.
- Say that the S2 summary prints a to-nearest sum at three digits, and that the directed values are the evidence
  fields and the exported arrays.

R-8. Previous R-6 (no S2 statement when `enclose` returns None) is open.

R-9. Previous R-10 is open. `radius_refers_to` (line 1413) still says "declared model (spec)" for a sector-block
radius, and the lift of S3 and S4 in `compose` is not stated.

R-10. Previous R-12 is open in part:
- the test is not run;
- it covers one spec and one claim kind;
- the absence of an exception handler in `certify` before line 1336 is not shown.

The `to_dict` path and the unguarded hash at line 534 are now shown and agree with the text.

R-11. Previous R-13 (earlier R-13 to R-15) remains open; no wording changed.

R-12. Outside the amendment: line 1928 certifies S7 truncated on window ≠ None and counted intervals, without testing
the S3 status. The comment at line 1900 assumes S3 CERTIFIED. State as a condition that `_certify_lowest` returns
window = None unless S3 is CERTIFIED.
