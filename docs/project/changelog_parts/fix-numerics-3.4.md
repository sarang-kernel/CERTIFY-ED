# Changelog part: fix/numerics-3.4

Entries for the 3.4.0 section of `CHANGELOG.md`, one paragraph per bullet (the docs lint allows no list lines under
`docs/project`). Branch `fix/numerics-3.4` from main 8a60887 (3.3.1.dev0). The record changes of the last two
paragraphs were measured on the records that the test suite writes, main 8a60887 against the code of 572e9b2, with
`experiments/record_changes/capture_plugin.py` and `experiments/record_changes/compare_records.py` (summary in
`docs/proofs/runs/record_changes_numerics-3.4.csv`).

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

In the experiment `experiments/m6_spectral_bounds.py` (Heisenberg ring, N = 8, 10, 12, 14, K = 32, 64, 128; main 8a60887
against 6df18b4, whose code is that of 238c4aa) no status, interval or bound of the result file changes except the
largest moment half-width, which is lower in all 12 runs by a relative 1.3e-14 to 6.4e-14.
