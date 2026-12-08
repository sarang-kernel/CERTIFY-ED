# Independent re-derivation, seventeenth round: the answers to the sixteenth round

Fresh context, written from the sixteenth round (`appA_model-shift_r16o.md`), the answer to each of its open points,
the code they name (`_check_model_fidelity`, the status lines of `corroborate`, `checker.exact_matrix`,
`certificate_v2._jsonable`) and the diffs e686152..e3de7c1 of the tests and the text; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with its findings is in the eighteenth round
(`appA_model-shift_r16q.md`) and in `docs/proofs/VERDICTS.md`.

## Items left open or raised by round 16

**R-2 (residual): JUSTIFIED.**
- In the body shown, `_builder_shift` maps nan to +inf, and the `up(...)` sum is formed only on a CERTIFIED return,
  which the wrapper converts with a stored +inf.
- A FAILED S1 sets `model_shift` to 0 in `certify`, so its stored value is read by no statement. `_jsonable` exports
  such a value as the string "nan". That cannot be mistaken for a finite bound.
- `_probe_comparison` is not shown, so its INCONCLUSIVE value rests on the disposition.

**R-5: RESOLVED (as a documented open item).**
- labels_underflow.md now says that `certify` does not test √(1 + η) + δ < 2.5 and that Corollaries S4′ and C12′ for
  the declared model rest on it. appA §1 and 05_open_items.md say the same.
- The "rests on" entries in the status lines (D-62) are deferred to the proofs track, not done in this diff.

**R-7: OPEN.**
- The disposition is right that every *assignment* stores a float. The issue is a missing key.
- The INCONCLUSIVE return "CERTIFY-ED's two reference builders disagree" comes before `ev["model_shift_bound"]` is
  set. So does each FAILED return (sector not Hermitian, leak, bitwise not Hermitian).
- A reader that uses `.get("model_shift_bound")` therefore sees None. For the INCONCLUSIVE case this reaches the
  `elif` in `_certify`, which applies `float(...)` without a None check.
- The `shift is not None` test in the wrapper is not merely defensive. The fix is still one line, in either place.

**R-8 (residual): OPEN (minor).**
- §3 now cites §1 for "S3, S4, S7 and S8 take the shift 0 and concern the producer's sector block".
- §1, rewritten in this very diff, still reads "S2 to S4 and S7" and omits S8. Listing S2 is compatible, since the
  next clause says its test and radii include the lift shift. Adding S8 is a one-word edit.

**R-9: JUSTIFIED.**
- "Can have its exact labels CERTIFIED again, as in 3.3.1" is now an existence statement about the outcome, not a
  claim that the decision is the same. The changelog compares with the 3.3.1 release throughout.
- labels_underflow names the tested commit (8a60887).
- Remark: the 3.3.1 release behaviour itself is not tested in the material.

**R-11: JUSTIFIED.**
- S5: the status lines of `corroborate` set only CORROBORATED or INCONCLUSIVE.
- Matrix-free: the D-02 branch stores `model_shift_bound = 0.0`, as stated.
- Serialisation: `_jsonable` writes "inf" in the body, the arrays go to the npz, and the test saves and reloads the
  certificate.
- Remaining remarks:
  - The test docstring still mentions `Options(matrix_free=True)`, but there is no parametrised case for it.
  - After a load, evidence shifts are the string "inf", not floats. The round trip checks only the arrays.

**N-1: RESOLVED.**
- The claims are now: the singlet (k = 1); the window (2w₀, (w₀ + w₁)/2), whose lower edge lies below w₀ < 0; the full
  spectrum; and the triplet as slice 1:4.
- None of these splits a multiplet.
- NONFINITE_BOUND and "model shift" are asserted per statement: S2 through `s1 == s2`, S3 where a completeness claim
  exists, S4 and S8.

**N-2: RESOLVED.** S6 is subtracted from the set of CERTIFIED statements in both tests, so the result no longer
depends on `exact_recheck` or on python-flint.

**N-3: RESOLVED.**
- The parametrised test saves, loads and checks `radius == inf`, and `level_interval` refuses both the original and
  the loaded certificate.
- The first (kind lowest) test does not round-trip, which is minor.

**N-4: JUSTIFIED.**
- The body of `exact_matrix` uses only `int`, `Fraction`, `math.lcm`, numpy object arrays and `construct`.
- That checker.py has no module-level python-flint import rests on the disposition, since the module header is not
  shown.

## New findings

1. **The test helper loosens the check.**
   - `_code` accepts `reason_code` either at the top level or in the evidence.
   - The earlier assertion pinned `s1["evidence"]["reason_code"]`.
   - The tests no longer fix where the code is stored, so a consumer that reads one location is not covered.

2. **The new limitations bullet understates the sector path with a caller-supplied `H_full_ref`.**
   - On that path `red` is None and `"audit_space"` is not in `ev`, so `_spec_not_hermitian` is never called.
     Hypothesis H is untested there, not only the leak and the provenance.
   - `model_shift_bound` is `_builder_shift(spec, None)`, the shift of CERTIFY-ED's full build, not a bound for the
     caller's matrix.
   - The bullet should name both points.

3. **Hypothesis H is not tested on the paths without a stored reference.**
   - The D-02 matrix-free return and the `reference_max_dim` return both precede any `_spec_not_hermitian` call.
   - labels_underflow (Corollary C12′) says H is tested "exactly up to `Options.exact_max_dim` states and in part
     above". The limitations bullet names only the leak for these paths.
   - Both texts should state that H is not tested there.

4. **E-07_davis_kahan.md still cites line numbers for other modules.**
   - It gives davis_kahan.py 52–72, 191–301 (changed from 191–304) and eigenspace.py 101–123, while dropping them for
     certify.py.
   - The davis_kahan.py change behind 304 → 301 is not in the material, so these numbers cannot be checked here.

## Verdict

AGREES-WITH-REMARKS
- Change 1 (non-finite model shift): AGREES-WITH-REMARKS (R-7 missing key on the INCONCLUSIVE builders-disagree path;
  R-8 one word; no matrix-free test case; findings 1 to 3)
- Change 2 (exact commutation test): AGREES-WITH-REMARKS (the declared-model case rests on the documented, unenforced
  R-5 hypothesis; finding 4)
