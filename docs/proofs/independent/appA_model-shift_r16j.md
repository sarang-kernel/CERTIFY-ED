# Independent re-derivation, eleventh round: the seventh amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its seventh amendment, the
remarks of the tenth round, and the code it names, without the proofs of section 2; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with each remark is in `docs/proofs/VERDICTS.md`
and in section 1 of `docs/proofs/appA_model-shift.md`.

**Review of the amendment to section 1 (statement)**

**1. Changed or added clauses**

- **K-1.** Builder paragraph. After "one rounding — a square root — for S ≥ 1 and bosons" it adds "hypotheses on
  `LocalSpace`, see the correction below".
- **K-2.** Builder paragraph. "(otherwise S1 is FAILED)" becomes "(where S1 tests it: the Leak paragraph of the
  correction below)".
- **K-3.** Correction paragraph, nan clause. "since Python's `max` keeps F" becomes "since `modulus_up` gives nan for
  it and Python's `max` keeps F".
- **K-4.** Leak paragraph. The U(1) block is "which `restrict_to_u1` returns only when its leak is 0". This replaces
  "returns as exactly invariant (a condition)".
- **K-5.** Leak paragraph, new clause. On the sector path with a caller-supplied full reference, the leak is not
  tested. Nor is the identity of that matrix with CERTIFY-ED's build, which the model shift bounds. Both are an open
  condition.
- **K-6.** Conditions sentence. It now reads "S6, the statements formed before the scan other than S1, and the code
  after the statements are formed (among it the probe) set no status from the shift".
- **K-7.** New sentence: "Under a finding S8 is INCONCLUSIVE before it reaches `degeneracy_counts`, to which it passes
  eps_s3."
- **K-8.** Records sentence, rewritten. It now names:
  - the S7 intervals (`intervals_from_enclosure`, `add_up`, `sub_down`) and the truncated upper bound;
  - the Kato–Temple bounds;
  - the gap records ("radii with the shift added upward");
  - the exported radii (`add_up`);
  - the S4 cluster bounds, as "`up` of sums rounded to nearest, whose factor covers one rounding of a normal result".
- **K-9.** Accuracy-test sentence, rewritten. It covers:
  - the to-nearest sum of radius and shift;
  - that CERTIFIED can be kept with an excess of one rounding;
  - that the bounds are the directed values of the evidence fields and the exported arrays;
  - that the summary prints the rounded sum to three digits.

Lemmas A1–A3, Theorems A4 and A5, Hypothesis H and Lemmas A1′–A3′ are unchanged word for word. Apart from K-3, the
correction paragraph is unchanged except for line breaks.

**2. Re-derivation**

**K-1.** True. The Correction lists the hypotheses on `LocalSpace.shift_components`:
- finite amplitudes;
- real or purely imaginary, with real part exactly 0 for S^y;
- exact, or rounded once.

The pointer covers both parts of the previous R-1. Verdict: AGREES.

**K-2.** True. The Leak paragraph separates three cases:
- the stored non-sector path, where S1 is FAILED;
- the sector path;
- the untested paths.

The Leak paragraph is a sibling paragraph after Hypothesis H, not visibly part of "the correction"; this is cosmetic.
Verdict: AGREES.

**K-3.** The clause now names its dependence, but asserts as fact that `modulus_up(nan)` is nan. `modulus_up` is not
shown, and Lemma M as cited concerns the upward modulus, not nan.

If `modulus_up(nan)` were +∞, then F = +∞. With L_max ≥ 2 this gives geo = +∞, X = `umin_term(+inf)` = +∞, the test at
line 489 fails, and branch (b) returns +∞. So F would not be "too small".

`np.max` of an array with a nan is nan. `max(F, nan)` keeps F, as the text says. The clause sits under the hypothesis
that amplitudes are finite, so soundness is unaffected. Verdict: AGREES-WITH-REMARKS.

**K-4.** True of the code.
- Lines 204–206 return None for leak > 0.
- Cache entries are stored only after that test (lines 207–208).
- `check_model_fidelity` calls `restrict_to_u1` without a cache (line 538), so the test always runs on the S1 path.

`build_bitwise`'s leak report (lines 194–218) agrees with the Leak paragraph:
- A dropped underflowed product with c ≠ 0 is tested at lines 195–198.
- A nonzero amplitude that is not found is tested at lines 202–204.
- A zero, or nan, sum of squares with `leaves` set returns 2⁻¹⁰⁷⁴ (line 218).

"(a condition)" was dropped. Invariance of the block also needs `u1_state_set`, `index_of` and `_finalize` (line 213),
none of which is shown. The previous R-3 named these as the remaining condition; they are not stated. Verdict:
AGREES-WITH-REMARKS.

**K-5.** True.
- With `H_full_ref` supplied, `red` is None (line 538) and "audit_space" is not set (lines 543–547).
- No leak or Hermiticity test runs.
- Line 564 computes `_builder_shift(spec, None)`, which bounds CERTIFY-ED's full build, not the caller's matrix.

This is stated as an open condition. It is consistent with the Hypothesis H paragraph. Verdict: AGREES.

**K-6.** It is a condition. The parenthesis is non-exhaustive, so it covers lines 2020–2105 and code after line 2117.
The probe (lines 2109–2117) lowers CERTIFIED to INCONCLUSIVE independently of the shift, so it agrees. Verdict:
AGREES.

**K-7.** False as worded. The S8 branch order is:
- the gate (line 1980);
- FP_GUARD_RANGE (line 1982), when X is not None;
- `enc is None` → NOT_CHECKED (line 1987);
- `underflow` → INCONCLUSIVE (line 1990).

The scan runs for eigenvalue-only claims (line 1366 requires only finite values). So with a finding and X = None, S8
is NOT_CHECKED (NEEDS_EIGENVECTORS), not INCONCLUSIVE. Under a gate it has the gate's status.

What does hold in every case: under a finding, S8 does not reach line 2010 and is not CERTIFIED (given the `_gate`
condition). The previous R-4 used the same imprecise wording. Soundness is unaffected. Verdict: ERROR (one-phrase
fix).

**K-8.** Partly shown, partly asserted.

Shown and directed:
- truncated upper bound (line 1911, `add_up`);
- Kato–Temple ends (lines 1672–1680);
- gap-record radii (line 1643, `add_up`);
- exported radii (lines 2160–2161);
- `rad_m` (line 1749).

Not shown:
- `intervals_from_enclosure`, so "(`add_up` and `sub_down`)" is asserted;
- `gap_records` internals;
- `_cluster_bound`, `sin_theta_davis_kahan(..., model_shift=eps_s3)` (line 1781) and `labels_hook(...,
  model_shift=eps_s3)` (line 1836). These also use the shift and are not in the list, which reads as exhaustive.

The S4 clause misdescribes the rounding count:
- Line 1747: `up(rho + 2.5*eps_s3)` contains a product and a sum, so two roundings before `up`.
- Line 1748: `up(eps + lip*eps_s3)` contains a product and a sum. `lip` (line 1746) is itself formed to nearest with a
  division, a sqrt, a further division and an addition. When its second argument wins, it can lie below the exact
  Lipschitz factor.

The text says the factor of `up` covers "one rounding". As cited, that does not justify these values.

(1 + 8u) very likely covers the roughly 6–8 relative roundings involved. This holds for normal operands, which the
scan ensures for a positive finite eps_s3 when `underflow_check` is on. But this needs a stated count, or a stated
condition. Verdict: GAP.

**K-9.** Mostly true.
- Line 1444 compares a to-nearest sum with `target`. It can keep CERTIFIED when the exact sum exceeds the target by up
  to half an ulp of the sum. "One rounding" is acceptable.
- The target is to nearest only in the default case (line 1440, a rounded product). A producer target is used as
  given. The previous R-7 asked to name the target's rounding; this is not done.
- "the directed values of the evidence fields" is inaccurate. S2 evidence stores `max_radius`, `sector_lift_shift` and
  `model_shift` separately (lines 1405–1412). No evidence field holds a directed sum. Only the exported arrays do
  (`add_up`, line 2160), and those drop a non-finite shift (stated open item).
- "The summary prints the rounded sum to three digits" holds on the sector path (line 1433, `.2e`) and in the FAILED
  and IMP-13 summaries (lines 1457–1464). Off the sector path, the CERTIFIED summary prints radius and shift
  separately (line 1435).

Verdict: AGREES-WITH-REMARKS.

**3. Previous remarks**

- **R-1.** Resolved (K-1, K-2).
- **R-2.** Resolved (K-5).
- **R-3.** Discharged in part (K-4). The remaining condition (`u1_state_set`, `index_of`, `_finalize`) is not stated.
  Open in part.
- **R-4.**
  - Bullets 2 and 3: resolved (K-6).
  - Bullet 1: stated, but the wording is false for X = None and under a gate (K-7). Open in part.
- **R-5.** Not resolved. The dependence is now named, but `modulus_up(nan)` = nan is still asserted, not stated as a
  condition (K-3).
- **R-6.** In part.
  - The S4 records are named, but their rounding is misdescribed.
  - `intervals_from_enclosure` and `gap_records` are still asserted.
  - The Davis–Kahan and `labels_hook` uses of the shift are not listed.
- **R-7.**
  - Bullet 1: resolved.
  - Bullet 2: open for the target.
  - Bullet 3: resolved with two inaccuracies (K-9).
- **R-8.** Open. If `enclose` returns None with no guard finding, lines 1400 and 1404 append no S2 statement.
- **R-9.** Open. Line 1413 is unchanged, and the lift in `compose` is not stated.
- **R-10.** Open (no change).
- **R-11.** Open (no change).
- **R-12.** Not addressed, but it can now be discharged from the code shown.
  - In `_certify_lowest`, every return except line 782 returns window None. Line 782 returns with "CERTIFIED", and
    line 1625 records that status for S3.
  - The other assignments of `window` before line 1928 are line 1483 (None), line 1541 (on CERTIFIED only) and line
    1611 (kind "window", which line 1928 excludes).
  - So `truncated_record` is not None only when S3 is CERTIFIED at formation. The later probe downgrades S3 and S7
    together.

**4. Meaning and hypotheses**

No lemma, theorem or hypothesis changed wording or meaning.

Two former conditions were replaced by code facts:
- **U(1) invariance (K-4).** The replacement covers the leak test but not `u1_state_set`, `index_of` or `_finalize`.
  That residual condition is now unstated, which is a narrowing of a hypothesis.
- **S8 after a finding (K-7).** The replacement fact is mis-worded, but the property needed (S8 not CERTIFIED, line
  2010 not reached) holds.

**5. Attempts to break the new claims**

- **K-7** breaks: an eigenvalue-only claim with an underflow finding gives S8 NOT_CHECKED.
- **K-3** depends on unshown behaviour. With `modulus_up(nan)` = +∞ the conclusion flips to Δ_builder = +∞.
- **K-8**, S4: line 1748 has at least four to-nearest roundings inside `up` (more when the second argument of `lip`
  wins), against the "one rounding" stated.
- **K-9**, evidence fields: no evidence field holds the directed sum.
- **K-4**: could not be broken from the code shown. Without a cache, the leak test always runs. With a cache, only
  checked blocks are stored.
- **K-5**: could not be broken. Line 581's assumption text still says "full-space reference built by CERTIFY-ED from
  the spec" when the caller supplied it (see R-6 below).

**6. Verdicts**

| Item | Verdict |
|---|---|
| K-1 | AGREES |
| K-2 | AGREES |
| K-3 | AGREES-WITH-REMARKS |
| K-4 | AGREES-WITH-REMARKS |
| K-5 | AGREES |
| K-6 | AGREES |
| K-7 | ERROR (minor, no soundness effect) |
| K-8 | GAP |
| K-9 | AGREES-WITH-REMARKS |

Overall: GAP. The open items are narrower than before.

**Remarks**

- **R-1.** K-7: replace "S8 is INCONCLUSIVE before it reaches `degeneracy_counts`" with "S8 is not CERTIFIED and does
  not reach `degeneracy_counts` (line 2010)". With X = None it is NOT_CHECKED (line 1987); under a gate it has the
  gate status.
- **R-2.** K-8, S4: lines 1747–1748 apply `up` to a to-nearest product and sum. Line 1748 also uses `lip` (line 1746),
  formed to nearest with a division, a sqrt, a further division and an addition. Either:
  - state the number of relative roundings that (1 + 8u) must cover, with normal operands; or
  - state the S4 shift terms as a condition.
- **R-3.** K-8: `intervals_from_enclosure`, `gap_records`, `_cluster_bound`, `sin_theta_davis_kahan` and `labels_hook`
  are not shown. Their directed rounding with the shift is asserted. Mark it as a condition. Make the list
  non-exhaustive, or add the Davis–Kahan and label uses.
- **R-4.** K-3: `modulus_up(nan)` = nan is not shown. State it as a condition, or write "F may be too small or +∞". It
  is harmless under the finiteness hypothesis.
- **R-5.** K-4: state the residual condition that `u1_state_set`, `index_of` and `_finalize` are correct, so that a
  leak of 0 implies the block is exactly invariant.
- **R-6.** K-5: in the caller-supplied case, line 581 records the assumption "full-space reference built by CERTIFY-ED
  from the spec (bitwise path)". That is not true there. Note it, or have the code record the caller's matrix.
- **R-7.** K-9: "the directed values of the evidence fields" is not accurate. The evidence holds radius and shift
  separately. The only directed sum is in the exported arrays, which drop a non-finite shift. Off the sector path, the
  CERTIFIED summary prints radius and shift separately. Also name the target as rounded to nearest in the default
  case.
- **R-8.** Previous R-8 (no S2 statement when `enclose` returns None) is open.
- **R-9.** Previous R-9 is open: `radius_refers_to` at line 1413, and the lift in `compose`.
- **R-10.** Previous R-10 and R-11 are open (no change).
- **R-11.** Previous R-12 can be discharged as a fact. Every return of `_certify_lowest` other than line 782 has
  window None, and line 782 returns CERTIFIED, which line 1625 records. Line 1928 is therefore reached only with S3
  CERTIFIED at formation. Add this sentence, or keep it as a condition.
