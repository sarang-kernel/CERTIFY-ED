# Independent re-derivation, fifteenth round: a model shift that is not finite, and the exact commutation test

Fresh context, written from the code diff of round 16b against c80841e (`certify.py` in the working tree before the
answers to this round; e686152 commits it with those answers), the functions it calls (`checker.exact_matrix`,
`construct.contributions_cross`, `eigenspace.commutes_diagonal`, excerpts of `crossings` and `sweep`), `_certify` in
full, and the diff of the amended text (Appendix A, `labels_underflow.md`, the changelog part); not a human check.
UNVERIFIED (D-12). The text below is the re-derivation as written; what was done with each remark is in the sixteenth
round (`appA_model-shift_r16o.md`) and in `docs/proofs/VERDICTS.md`.

## P1

**Where the shift enters.** `check_model_fidelity` wraps `_check_model_fidelity`. It changes the statement only when
the inner status is CERTIFIED and `model_shift_bound` is not finite (nan or ±inf, since `math.isfinite` catches nan).
In that case it sets INCONCLUSIVE, stores `model_shift_bound = inf` and sets `reason_code = NONFINITE_BOUND`.

In `_certify`, the new `elif` takes `model_shift = inf` whenever S1 is INCONCLUSIVE with a non-finite stored shift.
That covers the converted case and any inner INCONCLUSIVE that carries such a shift. The sector shift is `eps_shift =
inf` if `e is None`, else `up(e + model_shift)`. Then `eps_s3 = model_shift` (no audit) or 0 (sector).

**S2, all kinds.** The accuracy test now requires `np.isfinite(r_max + eps_shift)` before `<= target`. A CERTIFIED S2
with an infinite or nan shifted radius becomes INCONCLUSIVE with NONFINITE_BOUND, also for a target of +inf. The
underflow scan skips a non-finite shift, so it cannot turn this back. S2 cannot be CERTIFIED with a non-finite
`eps_shift`.

**S3.** The new branch comes before the underflow, guard and vectorless-window branches, for kinds lowest, window and
all, and it fires when `eps_s3` is not finite. This covers the eigenvalue-only window path, which would otherwise call
`_certify_window_vectorless(..., inf)`. For kind subset S3 is NOT_CHECKED. `window` stays None.

**Gap records and Kato-Temple.** Both need `window` (and the gap records need S2 CERTIFIED), so they are not formed.

**S4.** The new branch comes after the gate, guard and `enc is None` checks and before the underflow branch. It gives
INCONCLUSIVE, so `labels_hook` is never reached with σ = inf.

**S7.** For kinds all and lowest with `enc` present, the new branch gives INCONCLUSIVE. Other kinds give NOT_CHECKED.
`spectrum_record` and `truncated_record` need `window` and are not formed.

**S8.** The new branch comes after `enc is None`, so the C-16 exact bracket is not reached.

**Sector path.**
- `eps_shift` is +inf when the model shift is +inf, and +inf or nan when the audit bound is not finite.
- S2 is INCONCLUSIVE as above.
- `eps_s3 = 0`, so S3, S4, S7 and S8 can be CERTIFIED. They concern the producer's sector block (the documented
  scope), not the declared model. They do not rest on the model shift, but they are not refused either (see P3).

**Producer-matrix path and probe path.**
- With the conversion, `s1_status != "CERTIFIED"`, so a black-box operator or a probe-compared matrix is used as `op =
  claim.operator`.
- `model_shift = inf` still applies, so S2 to S8 behave as above.
- `radius_refers_to` reads "declared model (spec)" because `model_shift > 0`, which is consistent.

**S1 FAILED with a non-finite shift.** This is not converted. `model_shift = 0` and the statements refer to the
producer operator, so nothing rests on S1. The status is FAILED, not INCONCLUSIVE (see R-1).

**Export.** `arrays["radius"]` and `arrays["existence_radius"]` are `add_up(r, inf)` whenever `eps_shift` is not
finite (inf or nan). They are +inf provided `add_up(x, +inf)` returns +inf and not nan; that is a hypothesis about
`add_up`, which is not in the material.

Two outputs still carry a nan lift shift rather than +inf:
- `subject.sector.lift_shift = eps_shift`
- the S2 evidence `sector_lift_shift = eps_shift`

These are not radii, but the ruling asks that the shift itself be exported as +inf (R-2). `residual_bound` excludes
the shift by design.

**Consumers.**
- `level_interval` raises unless S2 is CERTIFIED, and also on a non-finite radius.
- `sweep._intervals` returns None unless S2 is CERTIFIED, for both `block=False` and `block=True`.
- The `_radii` fallback adds the shift only when `shift > 0`, which is false for nan. This is unreachable behind the
  S2 gate (R-3).

**Paths I could not check from the material:**
- `_check_model_fidelity` (its FAILED or INCONCLUSIVE outcomes with a non-finite shift, and whether
  `model_shift_bound` can be None)
- `_builder_shift`
- `_subspace_shift` (whether `e` can be nan)
- `MatrixFreeOperator` (whether the D-02 per-row rounding sits in the shift or in `enc.radius`)
- S5 (`corroborate`) and S6 (`_exact_statement`, which receives `statements`): whether either can be CERTIFIED about
  the declared model under an INCONCLUSIVE S1
- `compose`, `variational`, `_stmt` (where `reason_code` is stored), and certificate serialisation of inf

**Conclusion for P1.** On every non-sector path I could check, no statement from S2 to S8 can be CERTIFIED through
`certify`, and the exported radii are +inf (given the `add_up` hypothesis). S5 and S6 are open.

## P2

**Claim.** `crosses = False` implies [P H P, diag(s)] = 0, where H is the declared model and P projects onto
span(states). The claim holds under the hypotheses below.

**Hypotheses.**
- **H-a (indexing):** `sdiag[k]` is the value of S on the state at position k of `states.states_in_order()` (or of
  `full_state_set(spec)`). It has exactly n entries, and that order is the row order of X and of `Href`. Neither
  branch checks this; a longer `sdiag` passes silently in branch 1.
- **H-b (exact_matrix):** `exact_matrix` is the declared model. That is, every exact contribution is (coupling as a
  binary64 rational) × (product of the exact local amplitudes), with the JW sign evaluated on the intermediate state
  and the rightmost letter applied first. Also, `exact_scaled_components` and `exact_weights` give K = D⁻¹HD with
  per-site multiplicative weights w > 0. Under H-b, K_ij ≠ 0 if and only if H_ij ≠ 0.
- **H-c (restriction):** contributions with `found = False` (leaving the state set) are dropped. This is correct for P
  H P, whose entries are H_ij with i, j in the set. The ruling is about P H P, not H.
- **H-d (contributions_cross):** `ok` is true for every contribution with all local amplitudes exactly nonzero. It
  must not be computed from a binary64 product that can underflow. `c == 0` tests the coupling exactly.
- **H-e (declared model):** the declared model has no entries other than sums of these contributions.
- **H-f (sector):** `declared` implies `claim.sector_isometry is None`. Otherwise n and `sdiag` refer to different
  bases. This holds if `audit is None` whenever a sector isometry is given; I could not check that.

**Branch 1** (n ≤ `exact_max_dim`).
- Under H-b, H-c and H-e, the stored entries are exactly the nonzero entries of P K P: the sums are exact rational
  integers and the `keep` mask drops only zeros.
- K_ij ≠ 0 if and only if H_ij ≠ 0, since H_ij = √(w_i/w_j) K_ij.
- So `np.any(s[rows] != s[cols])` is False exactly when H_ij = 0 for all i, j in the set with s_i ≠ s_j.
- That is [PHP, diag(s)]_ij = H_ij (s_j − s_i) = 0.
- A nan in s compares unequal and gives True, which is conservative.

**Branch 2.**
- Under H-a, H-c, H-d and H-e, every exact contribution to an in-set entry with s_i ≠ s_j has `ok` true and would be
  seen.
- If none is seen, each such entry is an empty sum and is 0.

**Side note.** `exact_matrix` raises ValueError or OverflowError on a nan or inf coupling (`Fraction(float(...))`),
and the S4 loop catches only GuardRangeError. With such a coupling S1 presumably yields a non-finite shift, so the S4
NONFINITE_BOUND branch comes first and this is likely unreachable (R-6).

## P3

**1. appA §3, new paragraph.**
- Doc: "`check_model_fidelity` makes S1 INCONCLUSIVE (reason code NONFINITE_BOUND, the shift named in its summary)
  whatever its comparison gave".
- Docstring: "S1 is then INCONCLUSIVE ... whatever the comparison gave".
- Code: converts only when `stmt["status"] == "CERTIFIED"`. A FAILED result, or an inner INCONCLUSIVE with a different
  reason, keeps its status and reason and does not name the shift.

**2. appA §3, same paragraph.**
- Doc: "S3, S4, S7 and S8 (each with a branch for it) are not CERTIFIED".
- Code: on the sector path `eps_s3 = 0` and these branches do not fire, so S3, S4, S7 and S8 can be CERTIFIED for the
  sector block.
- The doc should scope this sentence to "outside a sector", or state the sector exception.

**3. "Shift named in its summary"** (appA, changelog and docstring). The summary names the quantity ("the model shift
... is not finite") but not its value. The stored value is overwritten with inf, so a nan is lost.

**4. Changelog: "below it such a model is CERTIFIED as in 3.3.1".**
- labels_underflow says "CERTIFIED again, as at 8a60887".
- From the material I cannot tell whether 8a60887 is 3.3.1.
- "Is CERTIFIED" also overstates the outcome: the label decision of Lemma X and the S4 cluster bounds still apply.
  "Can be CERTIFIED" would be accurate.

**5. Example wording.**
- Docstring: "terms that cancel, as S^x S^x + S^y S^y against S^z do".
- Doc: "as S^x S^x + S^y S^y does against S^z".
- Changelog: "xx + yy against S^z".
- The cancellation is between the S⁺S⁺ and S⁻S⁻ parts of S^x S^x and S^y S^y. "Against S^z" reads as cancellation with
  an S^z term.

**6. labels_underflow, Corollary C12′.**
- Doc: "under the hypothesis √(1 + η) + δ < 2.5".
- Code: always uses `rho = up(rho + 2.5 * eps_s3)` and never tests this hypothesis (R-5).

**7. Branch-1 commutation note.** The note reads "the reference matrix built from the spec commutes with S". When
`declared` holds but `Href is None` and `s4_ref` is the operator used, `commutation_checked_on` says "operator used
for the bounds", so the note contradicts it. This is minor and its reachability is unknown.

**8. Not checkable from the material:** the Δ table row and the erratum citation of `_builder_shift`, "the matrix that
S1 tests for Hypothesis H", "13 of 13 S^z clusters", and the commit hashes.

The remainder agrees with the code: the S4 caller table row, the round 16b paragraph, the Corollary S4′ proof (given
the P2 hypotheses), the `level_interval` refusal and the export as +inf.

## P4

**R-2 (nan lift shift).** `eps_shift` can be nan (if `e` is nan). The arrays become +inf, but
`subject.sector.lift_shift` and the S2 evidence `sector_lift_shift` keep nan.

**R-3 (`_radii` fallback).** The test `if shift > 0` drops a nan shift. This is unreachable behind the S2 gate, but it
is not fail-safe.

**R-4 (S2 overflow message).** In S2, a finite radius plus a finite shift can overflow to inf. The comment "the model
shift or the sector lift shift is not" finite is then wrong. The summary text is acceptable.

**R-5 (unchecked 2.5 factor).** The factor 2.5 is applied without checking √(1+η) + δ < 2.5. This is an open soundness
condition for S4 in the declared-model case, now stated in the document but not enforced.

**R-7 (float(None)).** `float(statements[0]["evidence"].get("model_shift_bound", 0.0))` raises TypeError if the key is
present with the value None. `check_model_fidelity` guards against None; `_certify` does not.

**R-8 (`which` label).** On the sector path `which` reads "sector lift shift" even when the model shift is the
non-finite part.

## Verdicts

- P1: AGREES-WITH-REMARKS (non-sector paths are closed; S5, S6 and the matrix-free shift are unchecked; a nan lift
  shift is not exported as +inf)
- P2: AGREES-WITH-REMARKS (holds under H-a to H-f)
- P3: GAP ("whatever its comparison gave"; the sector scope of "S3, S4, S7 and S8 ... are not CERTIFIED"; the 2.5
  hypothesis)
- P4: GAP
- Overall: GAP

## Remarks

**R-1.** Location: `certify.check_model_fidelity`.
- Issue: only CERTIFIED is converted, which contradicts its docstring and appA §3.
- Resolve: convert every status whose stored shift is not finite to INCONCLUSIVE with NONFINITE_BOUND. Alternatively,
  amend both texts to "when S1 would otherwise be CERTIFIED" and argue why FAILED stays sound.

**R-2.** Location: `_certify`, the `eps_shift` formation.
- Issue: a nan lift shift reaches `subject.sector.lift_shift` and the S2 evidence.
- Resolve: add `if not math.isfinite(eps_shift): eps_shift = math.inf` right after it is formed. Also record the
  original value (for example `str(shift)`) in the S1 evidence so that nan is not lost.

**R-3.** Location: `crossings._radii`.
- Issue: the fallback skips a nan shift.
- Resolve: use `if not (shift <= 0)` (that is, `shift > 0 or nan`) before `add_up`, or refuse a non-finite shift
  outright.

**R-4.** Location: `_certify` S2 NONFINITE branch comment.
- Resolve: say the sum radius + shift is not finite, either because a shift is not finite or because the addition
  overflowed.

**R-5.** Location: `_certify` S4 shift terms, and labels_underflow Corollary C12′.
- Issue: the hypothesis √(1 + η) + δ < 2.5 is stated but not checked.
- Resolve: test `math.sqrt(1 + eta) + _bound["delta"] < 2.5` (INCONCLUSIVE otherwise), use the actual factor, or
  derive the bound from the constraints on η and δ in the open-item document.

**R-6.** Location: `_declared_model_crosses` / `exact_matrix`.
- Issue: a non-finite coupling raises an uncaught ValueError or OverflowError, and so does a MemoryError at large nnz.
- Resolve: catch these in the S4 loop and record the commutation as not decided. Also state H-a (order and length of
  `sdiag`) and H-f (no sector isometry when `declared`) in Corollary S4′ and in the docstring, and assert `len(sdiag)
  == n`.

**R-7.** Location: `_certify` model-shift `elif` (and the CERTIFIED branch).
- Issue: `float(None)` raises TypeError.
- Resolve: read the value with an explicit None check, as `check_model_fidelity` does.

**R-8.** Location: appA §3 new paragraph and the changelog.
- Issue: on the sector path S3, S4, S7 and S8 are not covered by the NONFINITE_BOUND branches.
- Resolve: scope the claim to "outside a sector", or add the sector-path behaviour explicitly.

**R-9.** Location: changelog and the round 16b note.
- Issue: "is CERTIFIED as in 3.3.1" versus "as at 8a60887".
- Resolve: name one reference consistently and write "can be CERTIFIED".

**R-10.** Location: docstring, labels_underflow and changelog.
- Issue: "against S^z" in the cancellation example.
- Resolve: rephrase as "the S⁺S⁺ and S⁻S⁻ parts of S^x S^x and S^y S^y cancel, so S^z is conserved".

**R-11.** Location: P1 open paths.
- Issue: S5 (`corroborate`), S6 (`_exact_statement`), `_check_model_fidelity`, `_subspace_shift`, `MatrixFreeOperator`
  and `add_up(x, inf)` were not in the material.
- Resolve: supply them, or add tests that run `certify` with couplings of about 1e155 on the lowest, window, all,
  subset, sector and matrix-free paths. These should assert that no statement other than (by design) sector-block S3,
  S4, S7 and S8 is CERTIFIED, that the arrays are +inf, and that `level_interval` and `sweep` refuse.

**R-12.** Location: branch-1 commutation note.
- Issue: the text says "reference matrix built from the spec" even when `commutation_checked_on` says otherwise.
- Resolve: derive the wording from `comm_op`.
