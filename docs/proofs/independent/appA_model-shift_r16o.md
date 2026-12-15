# Independent re-derivation, sixteenth round: the answers to the fifteenth round

Fresh context, written from the fifteenth round (`appA_model-shift_r16n.md`), the answer to each of its remarks, the
code diff c80841e..e686152 with the functions it names, the new tests and the amended text (to 4b01a9e); not a human
check. UNVERIFIED (D-12). The text below is the re-derivation as written; what was done with its findings is in the
seventeenth round (`appA_model-shift_r16p.md`) and in `docs/proofs/VERDICTS.md`.

## Remarks of the fifteenth round

**R-1: RESOLVED.**
- The docstring and appA §3 now restrict the conversion to "where S1 would be CERTIFIED". They state that a FAILED S1
  keeps its status and refers to the operator used.
- This matches `_certify`: a FAILED S1 gives `model_shift = 0`.
- An inner INCONCLUSIVE with a non-finite stored shift, a nan included, is caught by the `elif` (`math.isfinite` is
  false for nan), as appA says.

**R-2: RESOLVED (export); one part not done.**
- `eps_shift` is normalised to +inf right after it is formed. Every later reader of `eps_shift` (sector `lift_shift`,
  the S2 evidence, the arrays) therefore sees +inf.
- The suggested record of the original value was not added. A nan is still lost in the converted S1.
- A nan stored by an inner FAILED or INCONCLUSIVE S1 is still exported as nan in the S1 evidence. Minor.

**R-3: JUSTIFIED.**
- S2 CERTIFIED now requires `np.isfinite(radius + eps_shift)`.
- With R-2, no nan reaches an exported shift from this version.
- The fallback stays non-fail-safe only for a certificate not produced by this code, such as a loaded or edited one.
  That is outside this change.

**R-4: RESOLVED.** The comment now names a non-finite shift or an overflow of the sum. The summary label (`which`)
distinguishes the two paths.

**R-5: OPEN.**
- No code tests √(1 + η) + δ < 2.5.
- The ruling makes this a documented open item, not a justified no-change.
- labels_underflow.md states the hypothesis but does not say that `certify` does not check it. A reader can take the
  declared-model case of S4′ and C12′ as conditional on a checked hypothesis.

**R-6: JUSTIFIED.**
- The existing test `test_certify_refuses_a_spec_with_a_non_finite_coupling` expects ValueError from both `certify`
  and `check_model_fidelity`. A non-finite coupling therefore never reaches `exact_matrix`.
- A MemoryError, or an IndexError from a short `sdiag`, aborts `certify` rather than yielding CERTIFIED, so these are
  fail-safe.
- A longer `sdiag` would fail the dimension check in `X^H S X`.
- H-a and H-f are now stated in the docstring and in Corollary S4′. H-f still rests on `audit` being present for every
  sector claim, which is not shown.

**R-7: OPEN.**
- The disposition asserts that every branch of `_check_model_fidelity` stores a number, but that function's body is
  not in the material.
- `check_model_fidelity` itself still tests `shift is not None`, which contradicts the claim that None cannot occur.
- The `elif` in `_certify` still calls `float(...)` without a None check. Consequence: a TypeError, which is fail-safe
  but unexplained. The fix is one line.

**R-8: RESOLVED.**
- appA §3 scopes the S3, S4, S7 and S8 claim to "outside a sector" and describes the sector path.
- `which` names the sector lift shift as containing the model shift.
- Residual: the older appA sentence "On the sector path S2 to S4 and S7 concern the producer's sector block" omits S8
  and lists S2, unlike the new paragraph.

**R-9: OPEN.**
- The changelog says "decided as in 3.3.1". The round 16b note says "as at 8a60887". The disposition identifies
  8a60887 as the main of 3.3.1.dev0, which is not 3.3.1, so two references remain.
- "Decided as in 3.3.1" is also inaccurate as a general statement. 3.3.1 tested the built matrix. The code now tests
  the exact matrix, and the two differ wherever the build loses an entry.
- Suggested wording: "the exact labels of such a model can be CERTIFIED again (e.g. at 8a60887)".

**R-10: RESOLVED.** All texts now describe the cancellation of the parts that change S^z by ±2. The docstring writes
"by 2", which is a trivial difference.

**R-11: OPEN.** Part of the remark is closed, part is not.

Closed:
- S6 uses the spec in exact arithmetic and no shift; S3 supplies only a hint.
- `add_up(r, inf)` = `nextafter(inf, inf)` = +inf for finite r, so the P1 hypothesis holds.
- The new tests cover window, all, subset, the path without a stored reference, and sector.

Not closed:
- S5: the caller passes `cor["status"]` through unfiltered, and `corroborate` is not shown. "Never CERTIFIED" is
  therefore an assertion, not something the material shows.
- Matrix-free: "model shift 0 by design (D-02)" is not shown, and there is no test for this path.
- Serialisation of +inf in the evidence and arrays is not addressed (see N-3).

**R-12: RESOLVED.** Both notes say "the matrix tested (commutation_checked_on) commutes with S". They are emitted only
when `commutes_diagonal` returned True, so the wording is accurate.

## New findings

**N-1. The new tests split a degenerate multiplet.**
- The open 4-site Heisenberg chain has a singlet ground state and a triplet first excitation.
- `w[:2]` (lowest) and the window `(2 w[0], (w[1] + w[2]) / 2)` cut through the numerically split triplet.
- S3 and S4 would therefore not be CERTIFIED regardless of the shift, so the assertion "nothing CERTIFIED" does not
  show that the new NONFINITE_BOUND branches are what refuses.
- Fix: assert `reason_code == "NONFINITE_BOUND"` on S3, S4, S7 and S8 per path, and use claims that respect the
  multiplets (k = 1 or k = 4, a window around the ground state).

**N-2. The test conflicts with S6 by design.**
- `test_a_model_shift_that_is_not_finite...` and the `no_stored_reference` case assert that no statement at all is
  CERTIFIED for kind lowest.
- appA §3 says S6 does not use the shift, so S6 may legitimately be CERTIFIED there.
- If S6 runs by default with python-flint installed, these tests fail. If it does not, they pass only because of the
  environment.
- Fix: exclude S6 from the assertion, or pin its status explicitly.

**N-3. Serialisation of +inf is unchecked.**
- The change writes +inf into `model_shift_bound`, into the S3, S4, S7 and S8 evidence (`model_shift`), and into
  `arrays["radius"]`.
- The R-6 disposition relies on the spec hash using `allow_nan=False`. If certificate export uses the same convention,
  every certificate on this path raises at export.
- Fix: add a round-trip test (serialise, reload, `level_interval` refuses).

**N-4. `exact_matrix` may depend on python-flint.**
- S6 treats checker imports as possibly needing python-flint.
- If `checker.exact_matrix` shares that dependency, the S4 branch-1 call raises ImportError, which the S4 loop does
  not catch, on installs without the extra.
- The material does not show which applies.

## Verdict

GAP
- Change 1 (non-finite model shift): AGREES-WITH-REMARKS (R-7, R-11, N-1, N-2, N-3)
- Change 2 (exact commutation test for S4 labels): AGREES-WITH-REMARKS (R-9, N-4; the declared-model case still rests
  on the unenforced R-5 hypothesis)
