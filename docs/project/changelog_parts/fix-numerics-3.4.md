# Changelog part: fix/numerics-3.4

Entries for the 3.4.0 section of `CHANGELOG.md`, one paragraph per bullet (the docs lint allows no list lines under
`docs/project`). Branch `fix/numerics-3.4` from main 8a60887 (3.3.1.dev0). The record changes were measured on the
records that the test suite writes, main 8a60887 against the code of 572e9b2 and, for round 15b of the review, 8be554f
against edc6aba, with `experiments/record_changes/capture_plugin.py` and `experiments/record_changes/compare_records.py`
(summaries in `docs/proofs/runs/record_changes_numerics-3.4.csv` and `record_changes_numerics-3.4_r15b.csv`).

`certify_quantum_numbers` (S4) and `davis_kahan.approximate_symmetry_label` (C-12) decide the labels in exact rational
arithmetic (`docs/proofs/labels_underflow.md`, Lemma X; UNVERIFIED (D-12)). The computed eigenvalues, the bound and the
declared lattice spacing or allowed values are read as the exact numbers they are: a binary64 number as itself, a
Fraction or a Decimal as its value, so a lattice of Fraction(1, 10) is 1/10 and the float 0.1 is the binary64 number
nearest to 1/10. Both comparisons of the decision (the bound below half the lattice spacing or half the least
difference of the allowed values, and every label within the bound of its eigenvalue) are exact, and a decision that
fails names the condition or conditions that failed (the reason of an S4 record, the statement of a C-12 record; 3.3.1
wrote that the bound was not below half the spacing also when the bound was below it and a value lay too far from its
label). A label that is not a binary64 number is recorded in `certified_values` as the nearest binary64 number and in
the new field `certified_values_exact` as a 'p/q' string. No decision is made, with a reason, for a negative bound, an
invalid lattice or set of allowed values, or a label beyond the binary64 range. A label 0 is now recorded as 0.0 where
3.3.1 recorded -0.0 for a slightly negative eigenvalue.

The formation of M = X^H S X in both label functions is covered by Lemma F of `docs/proofs/labels_underflow.md` for
cluster vectors of any magnitude, when every nonzero entry of S has components 0 or at least 2⁻⁹⁰⁰ in modulus and the
computed M is finite (Corollaries S4′ and C12′, with Assumption C there for complex data; UNVERIFIED (D-12)). The
cluster vectors are no longer scanned; S is scanned as before (UNDERFLOW_RISK), and a computed M that is not finite
makes the record INCONCLUSIVE. The reason text of the UNDERFLOW_RISK records cites the scan of S only. The corollaries
in `docs/proofs/s4_quantum-numbers.md` and `docs/proofs/c12_labels.md` are amended accordingly.

`commutator_bound` (Lemma 5 (a) of E-07) holds for entries of any magnitude (Lemma K of
`docs/proofs/labels_underflow.md`; UNVERIFIED (D-12)): every product, sum and constant is taken one step up, and the
additive term `umin_term(2 w_H w_S (κ + 2))` (κ = 1 for real and 6 for complex arithmetic) covers the products that
underflow. The bound is +∞ when H or S is not exactly Hermitian, a product is not finite or the dimension exceeds
`fp.GUARD_RANGE_MAX` = 2^26. The record has the new fields `underflow_term` and `hermitian`, and `guard_range` above
the range. `labels_hook` bounds the commutator of `construct.hermitian_part` of the reference matrix, which is the
matrix itself when it equals its adjoint exactly and otherwise the Hermitian part that `certify` certifies, so a C-12
label through `certify` whose reference matrix differs from its adjoint in the last bit (a specification that writes a
hopping in both orders) keeps its label. A C-12 record whose commutator bound is +∞ names the cause in its reason. New
helper `fp.umin_term`.

The bounds of M1 (`certified_moments`, `moments_from_certificate`) and M5 (`certified_chebyshev_moments`,
`spectral_bounds_from_certificate`) are evaluated one step up per operation, with additive terms for the products that
underflow, and hold for intermediate quantities of any magnitude (Lemmas P, V, W, M1 and M5 of
`docs/proofs/moments_underflow.md`; UNVERIFIED (D-12)); the scan of the bounds h_k on the norm powers is removed and the
assumption string of M1 and M5 is `moments.UNDERFLOW_MODEL`. M2, M3 and M6 keep the no-underflow hypothesis for their
intermediate quantities (open item). A projector term with s = η = 0 is exactly 0, where 3.3.1 recorded +∞ for inputs
near the binary64 maximum (their bounds stay +∞). A declared spectral bound passed to `chebyshev_interval` is converted
outward (`lower_float`, `upper_float`) instead of to the nearest binary64 number, and a value that is not real raises
ValueError. An error bound of the moments that is not a number is recorded as +∞.

The limit n ≤ 2^26 of Lemmas F, K, V, W, M1 and M5 is checked against `fp.GUARD_RANGE_MAX` in the new code: above it the
S4 and C-12 label records and M1 to M3 and M5 are INCONCLUSIVE with reason code FP_GUARD_RANGE and the commutator bound
is +∞ (`docs/SCOPE_MATRIX.md`).

The label statements of S4 refer to the matrix whose clusters S4 describes (`docs/proofs/labels_underflow.md`,
Corollaries S4′ and C12′; UNVERIFIED (D-12)). When S1 certified the operator against the spec outside a sector, S3 and
S4 concern the declared model, which lies within the model shift σ of S1 of the Hermitian part of the reference built
from the spec: `labels_hook` adds the term 2σ‖S‖₂, formed as `mul_up(2σ, s̄)` with s̄ = max(‖S‖₁, ‖S‖_∞) bounded above,
to the commutator bound of a C-12 label and records it in the new field `hypothesis.record.model_shift` (`sigma`,
`S_norm_bound`, `term`, `statement`); a record with σ = 0 is unchanged, and a σ that is not a non-negative number is
taken as +∞. The commutation that an exact label of S4 needs is established for the declared model in addition to the
test of the built matrix: up to `Options.exact_max_dim` states on the exact matrix of the spec
(`checker.exact_matrix`, the contributions summed exactly, so that terms that cancel are allowed: in the Heisenberg
chain written with xx, yy and zz terms, the parts of S^x S^x and S^y S^y that change S^z by ±2 cancel), and above it
by the new `construct.contributions_cross`, which asks that no nonzero contribution join two values of S; a spec that
fails has its exact labels NOT-CERTIFIED (commutation unverified), with the new field `commutation_note`. Above
`Options.exact_max_dim` a model written with terms that cancel (the Heisenberg chain written with xx, yy and zz terms)
therefore keeps its exact labels NOT-CERTIFIED, with σ = 0 as well; below it such a model can have its exact labels
CERTIFIED again, as in 3.3.1. When S1 does not certify a producer matrix, the commutation test and the commutator
bound use that matrix, whose clusters S4 describes; before, both used the reference built from the spec, and a
producer matrix 10⁻⁹ away from a spec that conserves N had both kinds of labels of N CERTIFIED
(`tests/test_labels_underflow.py`). This closes the open item of round 15 on the model shift.

`docs/proofs/verify_C-07b.py` has a new part R that checks the M5 intervals against the exact moments in Fractions for
exact eigenvectors with s = η = 0, where the rounding term alone carries the bound, with a negative control that
removes that term and two graded controls (run record `docs/proofs/runs/verify_C-07b_r15.txt`: 815 cases of part R, 0
violations; without the rounding term the interval misses the exact moment in 717 of 755 moments, with the term halved
in none, so its margin exceeds a factor 2, and at O near 2⁻⁵³⁰ without its additive parts in 186 of 186). New
derivations `docs/proofs/labels_underflow.md` and `docs/proofs/moments_underflow.md` with verify scripts, run records
and independent re-derivations (`docs/proofs/independent/`); corrections in `E-07_davis_kahan.md`, `C-07_moments.md`
and `C-07b_spectral_bounds.md`; `docs/limitations.md`, `docs/schema.md`, the open items and `VERDICTS.md` updated.

Statuses change by design in these cases, which the measurement below does not see because the tests that show them
were rewritten with the code: a label record of S4 or C-12 that was INCONCLUSIVE (UNDERFLOW_RISK) only because an
entry of a cluster vector lay below 2⁻⁹⁰⁰ is now decided; M1, and M2 and M3 under their unchanged hypothesis, are no
longer INCONCLUSIVE because a bound h_k on ‖H‖ᵏ fell below 2⁻⁹⁰⁰ (for example ‖H‖ near 6e-11 with K = 28);
`commutator_bound` returns +∞ (3.3.1 a finite number) when H or S is not exactly Hermitian, so a C-12 record that a
caller builds on it is INCONCLUSIVE; decisions on general lattices or allowed values can change in either direction
(the float lattice 0.1 no longer gives fl(3·0.1) as a label, and a value that 3.3.1 accepted on a rounded distance is
refused); and records above 2^26 are INCONCLUSIVE (FP_GUARD_RANGE).

Record changes measured on the test suite (21 test files; 495 records matched by test, function and call index on both
sides: 84 of S4, 145 of C-12, 137 of `commutator_bound`, 75 of `certified_moments`, 2 of `moments_from_certificate`, 18
of `certified_chebyshev_moments`, 34 of `spectral_bounds_from_certificate`; records of rewritten tests are not
matched): no status changes among them and no change of S4 labels or bounds. In the normal range the bounds are lower:
`commutator_bound` 132 of 137 by 1 to 16 ulps (median 3); the C-12 bound 32 of 145 by 1 to 8 ulps (median 3.5); M1 403
of 459 by 1 to 23 ulps (median 9), and 1 higher by 1 ulp (a bound of 6.4e-291 that the additive term carries);
`moments_from_certificate` 7 of 7 by 3 to 8 ulps; M5 96 of 136 by 2 to 18 ulps and 260 of 260 in
`spectral_bounds_from_certificate` by 4 to 64 ulps (median 12). Where a bound is subnormal it is larger, carried by the
additive terms: 4 commutator bounds (33 ulps), 2 C-12 bounds (63 and 86 ulps), 23 M1 bounds (7 to 1159 ulps; 1.5e-323
becomes 5.74e-321) and 40 M5 bounds (9 to 10 ulps). Texts: 19 C-12 records write a label 0 as 0.0 (their statement with
it), 3 C-12 statements and 1 S4 reason name the failed condition of the decision, and 3 S4 and 3 C-12 UNDERFLOW_RISK
reasons cite the scan of S only. The record hashes of C-12, M1 and M5 records change with these values and with the
assumption strings.

Record changes of round 15b, measured the same way on the same 21 test files (497 records matched): no status change
and no change of a certified label. The 78 C-12 records written through `certify` with a model shift (σ from 3.9e-14
to 6.8e-14) have the field `model_shift`, a commutator bound larger by the term (by 2.3e-13 to 5.8e-13 in the normal
range; in 4 records from 1.07e-314 to 5.54e-313), a label bound D larger by 4.2e-13 to 1.4e-12 (74 records; 2 more in
the subnormal range, 2 stay +∞) and, in 72, the statement that prints the commutator bound with it. The other 68 C-12
records, the 85 S4 records and the 137 records of `commutator_bound` are unchanged bit for bit. The change of the
exact labels and of the matrix used when S1 fails is not seen by these tests (none has a spec with such contributions
or a producer matrix that S1 fails with labels requested); it is shown by the three new tests. A C-12 record through
`certify` can change from CERTIFIED to INCONCLUSIVE where the term brings D to half the lattice spacing.

In the experiment `experiments/m6_spectral_bounds.py` (Heisenberg ring, N = 8, 10, 12, 14, K = 32, 64, 128; main 8a60887
against 6df18b4, whose code is that of 238c4aa) no status, interval or bound of the result file changes except the
largest moment half-width, which is lower in all 12 runs by a relative 1.3e-14 to 6.4e-14.

Round 16, the model shift in any range (`docs/proofs/appA_model-shift.md`, the correction of 2026-12-08).
`_builder_shift` returns the value of 3.3.1 bit for bit where the product of the row and column sums is a normal number
and the additive terms for products that underflow lie within its slack; otherwise it returns γ_W/(1 −
γ_W)·√(r+X)·√(c+X) + E, every operation rounded upward. That value is positive where 3.3.1 gave 0 or too little
(couplings near or below 10⁻¹⁵⁴: a spin-1 pair at 10⁻²⁰⁰ gives 3.37e-215, exact error 2.05e-216, where 3.3.1 gave 0),
and a value below 2⁻⁹⁰⁰ makes S2 and the statements that rest on it INCONCLUSIVE (UNDERFLOW_RISK). A nan shift (3.3.1)
is now +∞; a spec whose couplings are all 0 keeps the shift 0. S1 is FAILED for a spec that is not Hermitian (tested
exactly up to `Options.exact_max_dim` = 4000 states, 0.1 s at 2048 states, and through a necessary condition above;
3.3.1 certified the Hermitian part of the build under the name of the declared model), with the new evidence field
`spec_not_hermitian`, and for a spec with a leaving contribution whose amplitude or its square underflows (the leak is
at least 2⁻¹⁰⁷⁴; 3.3.1 reported 0). A model shift that is not finite (couplings of size about 10¹⁵⁴ and above, where the
product of the row and column sums overflows) now makes S1 INCONCLUSIVE (NONFINITE_BOUND; its summary says that the
model shift is not finite) where 3.3.1 certified it; no statement that rests on S1 is CERTIFIED (3.3.1 certified S2
against a producer accuracy target of +∞), and the exported radii are +∞ where they dropped the shift, also for a sector
lift shift that is not finite, so that `crossings` and the sweep form no interval from them. The variational record of a
spec operator (`certify_variational(spec=...)`) takes the same shift: `operator.model_shift` is 3.37·10⁻²¹⁵ for the
spin-1 pair with couplings of size 10⁻²⁰⁰, where 3.3.1 gave 0 (statuses unchanged). An S1 that is FAILED because the
spec is not Hermitian names, in the new field `spec_not_hermitian.first_pair`, two basis states whose entries are not
complex conjugates, with both values (±inf beyond the binary64 range), and gives a `next_action`: write the conjugate
term with the conjugate coupling.

Record changes of round 16, measured on 25 test files (the 21 above and four that call `_builder_shift` or
`check_model_fidelity`; 1065 records matched, 320 of `_builder_shift` and 248 of `check_model_fidelity` among them):
against 8be554f no status change and no change of a value other than the 78 C-12 records of round 15b; the records of
`_builder_shift` and `check_model_fidelity` are unchanged bit for bit. Against the code of round 15b none of the 497
records matched there changes (`docs/proofs/runs/record_changes_numerics-3.4_r16.csv`). Against c80841e (round 16b;
the same 25 files, 983 records matched) the records of four tests whose model shift is +∞ change, as intended: S1 goes
from CERTIFIED to INCONCLUSIVE (NONFINITE_BOUND), in `tests/test_nonfinite_followups.py` and
`tests/test_small_followups.py`; no other status and no value changes. The 25 files contain no model written with
cancelling terms, whose exact labels round 16b certifies again below `Options.exact_max_dim`
(`docs/proofs/runs/record_changes_numerics-3.4_r16b.csv`).
