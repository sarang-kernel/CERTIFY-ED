# Changelog part: fix/numerics-3.4

Entries for the 3.4.0 section of `CHANGELOG.md`, one paragraph per bullet (the docs lint allows no list lines under
`docs/project`). Branch `fix/numerics-3.4` from main 8a60887 (3.3.1.dev0). The record changes of the last paragraph
were measured on the records that the test suite writes, main 8a60887 against the code of 238c4aa.

`certify_quantum_numbers` (S4) and `davis_kahan.approximate_symmetry_label` (C-12) decide the labels in exact rational
arithmetic (`docs/proofs/labels_underflow.md`, Lemma X; UNVERIFIED (D-12)). The computed eigenvalues, the bound and
the declared lattice spacing or allowed values are read as the exact numbers they are: a binary64 number as itself, a
Fraction or a Decimal as its value, so a lattice of Fraction(1, 10) is 1/10 and the float 0.1 is the binary64 number
nearest to 1/10. Both comparisons of the decision (the bound below half the lattice spacing or half the least
difference of the allowed values, and every label within the bound of its eigenvalue) are exact. A label that is not
a binary64 number is recorded in `certified_values` as the nearest binary64 number and in the new field
`certified_values_exact` as a 'p/q' string. No decision is made, with a reason, for a negative bound, an invalid
lattice or set of allowed values, or a label beyond the binary64 range. A label 0 is now recorded as 0.0 where 3.3.1
recorded -0.0 for a slightly negative eigenvalue (19 records of C-12 in the test suite, with their statement text).

The formation of M = X^H S X in both label functions is covered by Lemma F of `docs/proofs/labels_underflow.md` for
cluster vectors of any magnitude, when every nonzero entry of S has components 0 or at least 2⁻⁹⁰⁰ in modulus and the
computed M is finite (Corollaries S4′ and C12′, with Assumption C there for complex data; UNVERIFIED (D-12)). The
cluster vectors are no longer scanned; S is scanned as before (UNDERFLOW_RISK), and a computed M that is not finite
makes the record INCONCLUSIVE. The reason text of the UNDERFLOW_RISK records cites the scan of S only (3 records of S4
and 3 of C-12 in the test suite). The corollaries in `docs/proofs/s4_quantum-numbers.md` and
`docs/proofs/c12_labels.md` are amended accordingly.

`commutator_bound` (Lemma 5 (a) of E-07) holds for entries of any magnitude (Lemma K of
`docs/proofs/labels_underflow.md`; UNVERIFIED (D-12)): every product, sum and constant is taken one step up, and the
additive term `umin_term(2 w_H w_S (κ + 2))` (κ = 1 for real and 6 for complex arithmetic) covers the products that
underflow. The bound is +∞ when H or S is not exactly Hermitian, a product is not finite or the dimension exceeds
2^26. The record has two new fields, `underflow_term` and `hermitian`. New helper `fp.umin_term`.

The bounds of M1 (`certified_moments`, `moments_from_certificate`) and M5 (`certified_chebyshev_moments`,
`spectral_bounds_from_certificate`) are evaluated one step up per operation, with additive terms for the products that
underflow, and hold for intermediate quantities of any magnitude (Lemmas P, V, W, M1 and M5 of
`docs/proofs/moments_underflow.md`; UNVERIFIED (D-12)); the scan of the bounds h_k on the norm powers is removed and the
assumption string of M1 and M5 is `moments.UNDERFLOW_MODEL`. M2, M3 and M6 keep the no-underflow hypothesis for their
intermediate quantities (open item). A projector term with s = η = 0 is exactly 0, where 3.3.1 recorded +∞ for inputs
near the binary64 maximum (the projector terms of 3 records in the test suite; their bounds stay +∞). A declared
spectral bound passed to `chebyshev_interval` is converted outward (`lower_float`, `upper_float`) instead of to the
nearest binary64 number, and a value that is not real raises ValueError. An error bound of the moments that is not a
number is recorded as +∞.

`docs/proofs/verify_C-07b.py` has a new part R that checks the M5 intervals against the exact moments in Fractions for
exact eigenvectors with s = η = 0, where the rounding term alone carries the bound, and a negative control that removes
that term (run record `docs/proofs/runs/verify_C-07b_ffeea15.txt`: 815 cases of part R, 0 violations; without the
rounding term the interval misses the exact moment in 717 of 755 moments). New derivations
`docs/proofs/labels_underflow.md` and `docs/proofs/moments_underflow.md` with verify scripts, run records and
independent re-derivations (`docs/proofs/independent/`); corrections in `E-07_davis_kahan.md`, `C-07_moments.md` and
`C-07b_spectral_bounds.md`; `docs/limitations.md`, the open items and `VERDICTS.md` updated.

Record changes measured on the test suite (495 records present on both sides: 84 of S4, 145 of C-12, 137 of
`commutator_bound`, 75 of `certified_moments`, 2 of `moments_from_certificate`, 18 of `certified_chebyshev_moments`, 34
of `spectral_bounds_from_certificate`): no status changes and no change of S4 labels or bounds. In the normal range the
bounds are lower: `commutator_bound` 132 of 137 by 1 to 16 ulps (median 3); the C-12 bound 32 of 145 by 1 to 8 ulps
(median 3.5); M1 403 of 459 by 1 to 23 ulps (median 9), and 1 higher by 1 ulp (a bound of 6.4e-291 that the additive
term carries); `moments_from_certificate` 7 of 7 by 3 to 8 ulps; M5 96 of 136 by 2 to 18 ulps and 260 of 260 in
`spectral_bounds_from_certificate` by 4 to 64 ulps (median 12). Where a bound is subnormal it is larger, carried by the
additive terms: 4 commutator bounds (33 ulps), 2 C-12 bounds (63 and 86 ulps), 23 M1 bounds (7 to 1159 ulps; 1.5e-323
becomes 5.74e-321) and 40 M5 bounds (9 to 10 ulps). The record hashes of C-12, M1 and M5 records change with these
values and with the assumption strings.

In the experiment `experiments/m6_spectral_bounds.py` (Heisenberg ring, N = 8, 10, 12, 14, K = 32, 64, 128; main 8a60887
against 6df18b4, whose code is that of 238c4aa) no status, interval or bound of the result file changes except the
largest moment half-width, which is lower in all 12 runs by a relative 1.3e-14 to 6.4e-14.
