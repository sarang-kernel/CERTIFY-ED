# E6 verdicts: the mutation survivors that needed inspection

This file gives a verdict, with its reasoning, for every survivor of the E6 mutation runs of 3.1.0, 3.2.1, 3.2.3 and
3.3.0 that `experiments/e6_classify.py` put in the class 'needs inspection' (finding RA-25): 15, 18, 19 and 10
survivors, 62 rows for 54 distinct sites (some sites were sampled by more than one run). The worksheets
(`E6_inspection_worksheet_3.2.0.md` here and `E6_inspection_worksheet.md` of the 3.1.0 run folder) carried
suggested readings; the verdicts below replace them where they differ. The rule-classified survivors of the 3.3.0 run
have verdicts too, in a separate table that `make_numbers_apps.py` does not count. The verdicts were written on branch
`fix/e6-verdicts` and are reviewed with it.

## Classes

A verdict is one of four classes. **equivalent**: no input changes any output of the package; the reading says why.
**benign**: some input changes an output, but no statement status and no certified number (a bound, an interval, a
count, a window) of any statement; only a message, a reason text, a diagnostic field, the time or the memory. A
difference in the last bits of a rigorous floating-point bound that stays valid, caused only by another blocking or
summation order (as another block width or thread count of the original would cause), is benign too. **test gap**:
some input changes a statement status or a certified number, and what the mutant states is shown true by an argument
in the reading (a looser bound, INCONCLUSIVE in place of CERTIFIED or FAILED, a certified field dropped, a bound that
a theorem still covers), or the mutant ends in an exception or a refusal; the reading gives the input.
**soundness-relevant**: some input makes the mutant state something false, or a certified number of the mutant is
neither shown true nor refuted; the reading gives the input and, where one was found, the false statement.

The rule applied to the cases between the classes: a wrong CERTIFIED, a wrong FAILED, a wrong 'not consistent' of a
public check, a CERTIFIED against the documented accuracy target, a false interval in a record's statement text, and a
number recorded as a bound that neither a proof covers nor a counterexample refutes are all soundness-relevant. A
FAILED that is true on one input and false on another is soundness-relevant (the false one is enough).

Every test gap and every soundness-relevant survivor has a test that fails on its mutant, and so has every such
survivor of the rule-classified table of the 3.3.0 run: the tests are in `tests/test_e6_verdicts.py` (and
`tests/test_e6_pins.py` for the eight survivors of the 3.2 sample pinned in 3.2.2). `experiments/e6_pin_check.py`
finds each mutant in the head's code by its module, the text of its source line and its operator, runs the pinning
tests on the unmutated copy first and then on the mutant, and counts a kill only when pytest returns 1 with at least
one of the row's named tests among the FAILED ones; its record, with each failure's message, is
`docs/results/e6_pin_check.json`. One site of the counted rows no longer exists at the head, the S3 memory estimate of
3.1.0 (V12); a new test pins the head's form of that estimate. Where a mutant changes the head's code at a site that
is textually the same as in the run, the input was checked at the head; the site index at the head is given in the
reading.

## How the counts are read

`experiments/make_numbers_apps.py` reads the table of the section whose heading names the record of the E6 run it
processes (when the run folder has no `inspection.json`). The line under the heading states the source hash and the
tests hash of that run; the script checks them against the run's `environment.json` (a missing hash fails the check),
checks that the rows are exactly the survivors that `classification.json` puts in 'needs inspection' (module, line and
mutation), and counts the verdict column. A test gap or soundness-relevant row counts as 'test added, mutant now
killed' when the pin-check record holds an entry for its run and line whose mutant was killed with at least one of the
row's named tests among the FAILED tests. The stamped count (`MutGapsClosedStamped`) is written only when the
pin-check record's source and tests hashes equal those of the tree the script runs in and both of its dirty flags are
false; otherwise the macro is pending.

## How the survivors were reproduced

Each mutant was rebuilt with `experiments/e6_mutation.py` (`apply_mutation` at the recorded site index) on a
worktree of the run's commit, and the diff of the unparsed source against the mutated one was read together with the
function and the proof it touches. The 3.1.0 record is not in this repository; its sample was rebuilt from commit
`e860a83` with the harness seed 12345 and the sampling of `e6_mutation.py` (3051 sites, as recorded). The same
reconstruction gives exactly the recorded 64 mutants of the 3.2.1, 3.2.3 and 3.3.0 runs, and the 15 survivors of the
3.1.0 worksheet are 15 of its sampled mutants with the worksheet's lines and mutations. Inputs for the inspected
behaviour were run against the original and the mutated package side by side.

## Run run_full_20261022 (3.1.0), record e6_mutation_20261022_205005

Source `acbef11af991c860`, tests not recorded here; commit `e860a83`. 64 mutants, 38 killed, 26 survived, 15 classed
'needs inspection'. Verdicts: equivalent 4, benign 0, test gap 9, soundness-relevant 2.

| id | site | site index | function | mutation | verdict | reading | test |
|---|---|---|---|---|---|---|---|
| 310-01 | `basis.py:154` | 26 | `cyclic_isometry` | Mult->Div | soundness-relevant | V01 | `test_cyclic_isometry_with_a_complex_phase_generator` |
| 310-02 | `checker.py:120` | 153 | `residual_inf_norm_exact` | constant 0->1 | test gap | V02 | `test_exact_residual_of_an_exact_factorization_is_zero` |
| 310-03 | `sectors.py:171` | 46 | `restrict_to_u1` | constant 0->1 | test gap | V03 | `test_restrict_to_u1_takes_a_one_sector_support` |
| 310-04 | `compose.py:88` | 50 | `certify_low_energy` | constant 0->1 | equivalent | V04 | none |
| 310-05 | `certify.py:403` | 239 | `_certify_lowest` | constant 16->17 | test gap | V05 | `test_minimal_margin_is_sixteen_radii` |
| 310-06 | `certify.py:1018` | 535 | `certify (S6 gate)` | Mult->Div | test gap | V06 | `test_s6_is_gated_by_its_memory_estimate` |
| 310-07 | `inertia.py:76` | 38 | `_count_block_diagonal` | Or->And | equivalent | V07 | none |
| 310-08 | `spectrum.py:129` | 16 | `enclose_spectrum` | constant 0->1 | equivalent | V08 | none |
| 310-09 | `compose.py:62` | 1 | `certify_low_energy` | constant 0.0->1.0 | test gap | V09 | `test_low_energy_builder_shift_is_the_largest_sector_shift` |
| 310-10 | `certify.py:911` | 181 | `certify (S4 branch)` | Or->And | test gap | V10 | `test_eigenspaces_none_narrows_s4` |
| 310-11 | `sectors.py:64` | 26 | `audit_sector` | constant 1->2 | test gap | V11 | `test_audit_sector_of_an_empty_operator_uses_width_one` |
| 310-12 | `certify.py:809` | 368 | `certify (S3 gate)` | Eq->NotEq | test gap | V12 | `test_s3_gate_uses_the_estimate_of_the_chosen_method` |
| 310-13 | `checker.py:230` | 68 | `exact_matrix` | Mult->Div | equivalent | V13 | none |
| 310-14 | `checker.py:217` | 259 | `exact_matrix` | constant 0->1 | test gap | V14 | `test_exact_matrix_of_a_spec_without_terms_is_empty`<br>`test_exact_recheck_of_a_spec_without_terms_ends_with_a_status` |
| 310-15 | `exact_sectors.py:141` | 91 | `orbit_columns` | Add->Sub | soundness-relevant | V15 | `test_sector_recheck_fails_a_claim_that_omits_the_sector_ground_state` |

## Run run_full_20261105 (3.2.1), record e6_mutation_20261105_154612

Source `cb73dec3e4433a3b`, tests `9da2ba19ca572962`; commit `f3c478b`. 64 mutants, 36 killed, 28 survived, 18 classed
'needs inspection'. Verdicts: equivalent 1, benign 2, test gap 7, soundness-relevant 8.

| id | site | site index | function | mutation | verdict | reading | test |
|---|---|---|---|---|---|---|---|
| 321-01 | `construct.py:220` | 41 | `hermitian_part` | constant 0->1 | soundness-relevant | V16 | `test_hermitian_part_symmetrises_a_single_nonreal_diagonal_entry`<br>`test_low_energy_audit_bounds_the_defect_of_the_hermitian_part` |
| 321-02 | `fp.py:40` | 84 | `<module>` | drop USub | equivalent | V17 | none |
| 321-03 | `certify.py:640` | 41 | `_certify_lowest` | And->Or | test gap | V18 | `test_s3_keeps_the_unclaimed_count_when_the_claim_is_not_distinct` |
| 321-04 | `checker.py:535` | 494 | `certify_by_counts` | Add->Sub | soundness-relevant | V19 | `test_witness_window_meeting_the_top_component_is_not_separated` (test_e6_pins) |
| 321-05 | `checker.py:234` | 164 | `exact_matrix` | constant 0->1 | soundness-relevant | V20 | `test_exact_matrix_keeps_a_unit_imaginary_entry`<br>`test_exact_recheck_refuses_a_non_hermitian_declared_model` |
| 321-06 | `certify.py:519` | 416 | `_probe_comparison` | Mult->Div | test gap | V21 | `test_probe_vectors_are_gaussian_in_both_parts` |
| 321-07 | `sectors.py:57` | 1 | `audit_sector` | Or->And | soundness-relevant | V22 | `test_audit_sector_uses_complex_constants_when_any_input_is_complex` (test_e6_pins) |
| 321-08 | `construct.py:139` | 96 | `_popcount` | constant 1->2 | soundness-relevant | V23 | `test_popcount_fallback_counts_the_set_bits`<br>`test_fermion_signs_do_not_depend_on_the_popcount_path` |
| 321-09 | `certify.py:493` | 521 | `check_model_fidelity` | constant 0->1 | test gap | V24 | `test_model_shift_compares_the_hermitian_part_of_the_producer_matrix` |
| 321-10 | `sectors.py:179` | 16 | `restrict_to_u1` | drop Not | test gap | V25 | `test_restrict_to_u1_takes_a_one_sector_support` |
| 321-11 | `checker.py:443` | 291 | `_plan_points.tight` | constant 4->5 | test gap | V26 | `test_plan_points_bracket_a_multiplet_next_to_a_single_value` |
| 321-12 | `sectors.py:120` | 65 | `trace_moments_check` | Mult->Div | soundness-relevant | V27 | `test_trace_check_tolerance_scales_with_the_frobenius_norm` |
| 321-13 | `enclosure.py:537` | 185 | `nonfinite_columns` | Eq->NotEq | benign | V28 | none |
| 321-14 | `exact_sectors.py:202` | 26 | `_count_sector_below` | FloorDiv->Mult | soundness-relevant | V29 | `test_complex_sector_block_count_through_real_embedding` (test_e6_pins) |
| 321-15 | `certify.py:558` | 301 | `_certify_lowest` | constant 16->17 | test gap | V05 | `test_minimal_margin_is_sixteen_radii` |
| 321-16 | `localops.py:189` | 232 | `LocalSpace.shift_components` | constant 0.0->1.0 | benign | V30 | `test_fermion_letter_amplitudes_are_pinned` (test_e6_pins) |
| 321-17 | `certify.py:1054` | 629 | `certify (S2 record)` | IsNot->Is | test gap | V31 | `test_s2_records_the_sector_lift_shift_of_a_sector_claim` |
| 321-18 | `spectrum.py:103` | 38 | `merge_intervals` | And->Or | soundness-relevant | V32 | `test_merged_interval_is_counted_only_when_both_parts_are` (test_e6_pins) |

## Run run_full_20261112b (3.2.3), record e6_mutation_20261113_083548

Source `bfc115e824386443`, tests `2568eaf5bf36745b`; commit `9f42adc`. 64 mutants, 37 killed, 27 survived, 19 classed
'needs inspection'. Verdicts: equivalent 2, benign 4, test gap 7, soundness-relevant 6.

| id | site | site index | function | mutation | verdict | reading | test |
|---|---|---|---|---|---|---|---|
| 323-01 | `construct.py:220` | 41 | `hermitian_part` | constant 0->1 | soundness-relevant | V16 | `test_hermitian_part_symmetrises_a_single_nonreal_diagonal_entry`<br>`test_low_energy_audit_bounds_the_defect_of_the_hermitian_part` |
| 323-02 | `certify.py:1393` | 833 | `certify (S4 model shift)` | Add->Sub | test gap | V33 | `test_s4_bound_moves_by_the_proven_lipschitz_factor` |
| 323-03 | `fp.py:292` | 229 | `tiny_nonzero` | constant 2->3 | benign | V34 | `test_tiny_nonzero_indices_of_a_chunked_complex_scan` |
| 323-04 | `fp.py:483` | 75 | `<module> (_two_product_split)` | constant 2.0->4.0 | equivalent | V35 | none |
| 323-05 | `eigenspace.py:168` | 97 | `certify_quantum_numbers` | Div->Mult | test gap | V36 | `test_quantum_number_snapped_to_a_half_integer_lattice` |
| 323-06 | `certify.py:1109` | 476 | `certify (S2 accuracy target)` | constant 1.0->2.0 | soundness-relevant | V37 | `test_default_accuracy_target_of_the_zero_operator` |
| 323-07 | `checker.py:112` | 145 | `residual_inf_norm_exact` | constant 0->1 | equivalent | V38 | none |
| 323-08 | `checker.py:403` | 34 | `_weighted_shift_matrix` | constant 0->1 | soundness-relevant | V39 | `test_exact_recheck_fails_a_claim_that_omits_the_lowest_eigenvalue` |
| 323-09 | `certify.py:281` | 397 | `_underflow_operands` | constant 0->1 | benign | V40 | none |
| 323-10 | `eigenspace.py:169` | 110 | `certify_quantum_numbers` | constant 2->3 | test gap | V41 | `test_quantum_number_certified_below_half_the_lattice_spacing` |
| 323-11 | `construct.py:139` | 96 | `_popcount` | constant 1->2 | soundness-relevant | V23 | `test_popcount_fallback_counts_the_set_bits`<br>`test_fermion_signs_do_not_depend_on_the_popcount_path` |
| 323-12 | `certify.py:650` | 172 | `_certify_lowest` | Eq->NotEq | test gap | V18 | `test_s3_keeps_the_unclaimed_count_when_the_claim_is_not_distinct` |
| 323-13 | `certify.py:1407` | 741 | `certify (S4 cluster interval)` | Or->And | test gap | V42 | `test_s4_refuses_a_cluster_whose_interval_meets_another_claimed_pair` |
| 323-14 | `checker.py:438` | 288 | `_plan_points` | Mult->Div | test gap | V43 | `test_plan_points_default_hint_above_the_top` |
| 323-15 | `eigenspace.py:60` | 46 | `commutes_signed_permutation` | Sub->Add | soundness-relevant | V44 | `test_commutes_signed_permutation_on_commuting_and_anticommuting_pairs` |
| 323-16 | `checker.py:458` | 366 | `_plan_points` | constant 2->3 | test gap | V45 | `test_plan_points_bracket_a_multiplet_next_to_a_single_value` |
| 323-17 | `enclosure.py:541` | 185 | `nonfinite_columns` | Eq->NotEq | benign | V28 | none |
| 323-18 | `exact_sectors.py:289` | 113 | `_unit` | drop USub | soundness-relevant | V46 | `test_unit_character_values`<br>`test_full_space_recheck_counts_both_complex_momenta` |
| 323-19 | `certify.py:257` | 610 | `_kt_block` | constant 2->3 | benign | V47 | `test_kato_temple_block_fits_the_memory_budget` |

## Run run_full_20261128 (3.3.0), record e6_mutation_20261128_074815

Source `ba23c806f5b559f2`, tests `99820fa5001e5eb5`; commit `35760b6`. 64 mutants, 45 killed, 19 survived, 10 classed
'needs inspection'. Verdicts: equivalent 2, benign 0, test gap 1, soundness-relevant 7.

| id | site | site index | function | mutation | verdict | reading | test |
|---|---|---|---|---|---|---|---|
| 330-01 | `fp.py:543` | 601 | `probe_float_environment` | constant 3->4 | equivalent | V48 | none |
| 330-02 | `construct.py:222` | 41 | `hermitian_part` | constant 0->1 | soundness-relevant | V16 | `test_hermitian_part_symmetrises_a_single_nonreal_diagonal_entry`<br>`test_low_energy_audit_bounds_the_defect_of_the_hermitian_part` |
| 330-03 | `checker.py:541` | 39 | `certify_by_counts` | And->Or | soundness-relevant | V49 | `test_no_witness_count_below_a_top_multiplet` |
| 330-04 | `certify.py:849` | 212 | `_edge_count_exact` | And->Or | soundness-relevant | V50 | `test_edge_count_needs_both_sides_of_the_collar` |
| 330-05 | `fp.py:597` | 214 | `_two_sum_seq` | Sub->Add | soundness-relevant | V51 | `test_two_sum_sequence_recovers_every_rounding_error`<br>`test_exact_sum_of_negligible_terms_and_two_large_ones` |
| 330-06 | `certify.py:780` | 201 | `_certify_window` | And->Or | test gap | V52 | `test_window_with_an_edge_on_an_eigenvalue_is_inconclusive` |
| 330-07 | `eigenspace.py:65` | 46 | `commutes_signed_permutation` | Sub->Add | soundness-relevant | V44 | `test_commutes_signed_permutation_on_commuting_and_anticommuting_pairs` |
| 330-08 | `inertia.py:100` | 50 | `_count_block_diagonal` | constant 0->1 | equivalent | V53 | none |
| 330-09 | `construct.py:140` | 96 | `_popcount` | constant 1->2 | soundness-relevant | V23 | `test_popcount_fallback_counts_the_set_bits`<br>`test_fermion_signs_do_not_depend_on_the_popcount_path` |
| 330-10 | `exact_sectors.py:349` | 149 | `_exact_recheck_sector_lowest` | Add->Sub | soundness-relevant | V54 | `test_sector_recheck_of_complex_claimed_vectors`<br>`test_sector_recheck_of_an_imaginary_vector_of_the_conjugate_sector` |

## Readings

Each reading names the function, the mutation, where the survivor was sampled (run, line, site index), where the site
is at the head of `fix/e6-verdicts`, the verdict, the reasoning with its input, and the test.

**V01.** `cyclic_isometry`, Mult->Div; 3.1.0 `basis.py:154` (site 26); head `basis.py:155` (site 26). Verdict:
**soundness-relevant**. For the phases of the built-in generators (+1 and -1 for fermion translations, 1 for
reflection and spin flip) p and 1/p are equal (apart from the sign of a zero imaginary part). A user-defined
CyclicSymmetry may carry other unit phases (the dataclass is public); for a unit phase 1/p is the conjugate of p, so
the mutant's columns are eigenvectors of g with the conjugate character: the isometry returned for character j is that
of character -j. Input: two states swapped with phases i and -i (g^2 = 1); the column returned for j = 1 has
eigenvalue +1 under g instead of -1. A sector built with it is another sector than the one it names, so every
statement certified for that sector is labelled with the wrong quantum number, and for a Hamiltonian whose sectors j
and -j have different spectra (complex couplings, as for V39) the statement about sector j is false. No full
certificate was built on such a generator; by the class rule a mislabelled certified sector is soundness-relevant.
Test: `tests/test_e6_verdicts.py::test_cyclic_isometry_with_a_complex_phase_generator`.

**V02.** `residual_inf_norm_exact`, constant 0->1; 3.1.0 `checker.py:120` (site 153); head `checker.py:122` (site
157). Verdict: **test gap**. Each row sum starts at one unit of the grid 2^-(2pL+pD), so the exact residual norm bound
grows by that unit: looser, sound. Input: A = [[2, 1], [1, 2]] with its exact dyadic LDL^T: the original returns 0.0,
the mutant 2^-(2pL+pD). Test: `tests/test_e6_verdicts.py::test_exact_residual_of_an_exact_factorization_is_zero`.

**V03.** `restrict_to_u1`, constant 0->1; 3.1.0 `sectors.py:171` (site 46); head `sectors.py:191` (site 45). Verdict:
**test gap**. rows.size == 1 instead of 0: a support of one row returns None (full-space fallback, as for line 179
above: other audit_space and a builder shift over the full space), and an empty support proceeds to ds[0] and raises
IndexError where the original returns None. Input: the one-state digit-sum sector 0 of the Heisenberg chain N = 4; an
isometry with no nonzero entry. Test: `tests/test_e6_verdicts.py::test_restrict_to_u1_takes_a_one_sector_support`.

**V04.** `certify_low_energy`, constant 0->1; 3.1.0 `compose.py:88` (site 50); head `compose.py:103` (site 76).
Verdict: **equivalent**. 'dim': int(Hs.shape[1]) instead of shape[0]. A block that is not square raises earlier, when
certify_low_energy forms Hs - Hs^H (compose.py:78), before audit_sector and before the record is written; for every
block that reaches the line shape[0] == shape[1]. No test.

**V05.** `_certify_lowest`, constant 16->17; 3.1.0 `certify.py:403` (site 239); 3.2.1 `certify.py:558` (site 301);
head `certify.py:616` (site 346). Verdict: **test gap**. The minimal margin above the claim, max(1e-8 scale, 16 r),
sets the last count shift sigma = hi + margin and the probe below the top claim. A next eigenvalue between hi + 16 r
and hi + 17 r is above the original shift (S3 CERTIFIED, next_eigenvalue_lower_bound near hi + 16 r) and below the
mutant's (S3 INCONCLUSIVE: an unclaimed eigenvalue within the margin). Both are true statements. Input: diag(0,
0.0175, 1), mu = 0 with x = e_0 + (1e-3/0.0175) e_1 (radius 1e-3), gap fractions (0.5,). Test:
`tests/test_e6_verdicts.py::test_minimal_margin_is_sixteen_radii`.

**V06.** `certify (S6 gate)`, Mult->Div; 3.1.0 `certify.py:1018` (site 535); head `certify.py:1759` (site 747).
Verdict: **test gap**. The memory estimate of S6, n^2 x 48 bytes, becomes 48 bytes, so with a budget S6 is no longer
gated: NOT_CHECKED (BUDGET_MEMORY) turns into a run of the exact recheck (and a possible exhaustion of memory for
large n). Input: Heisenberg chain N = 6 (n = 64, estimate 0.1875 MiB) with budget 0.1 MiB. Test:
`tests/test_e6_verdicts.py::test_s6_is_gated_by_its_memory_estimate`.

**V07.** `_count_block_diagonal`, Or->And; 3.1.0 `inertia.py:76` (site 38); head `inertia.py:105` (site 52). Verdict:
**equivalent**. D comes from scipy.linalg.ldl(hermitian=True), which writes each 2 x 2 pivot block with D[i, i+1] =
conj(D[i+1, i]) (scipy's _ldl_get_d_and_l mirrors the stored subdiagonal), so the two entries are zero together and
'or' equals 'and'. Checked on 3000 random symmetric and Hermitian indefinite matrices with 3604 2 x 2 pivots: no block
with one zero entry. No test.

**V08.** `enclose_spectrum`, constant 0->1; 3.1.0 `spectrum.py:129` (site 16); head `spectrum.py:132` (site 16).
Verdict: **equivalent**. n = H.shape[1] instead of shape[0]: equal for a square H; a non-square H raises at the
Hermiticity check (line 135) before n is used, in both versions. No test.

**V09.** `certify_low_energy`, constant 0.0->1.0; 3.1.0 `compose.py:62` (site 1); head `compose.py:193` (site 12).
Verdict: **test gap**. The builder-shift allowance starts at 1.0, so eps = rho + m_build >= 1 and every CERTIFIED
low-energy statement carries radius >= 1 and a next lower bound lowered by 1: looser, sound, but the certified numbers
change by many orders of magnitude. Input: Heisenberg chain N = 4 with its five U(1) sectors and E_cut = -1.5:
builder_shift below 1e-12 in the original, 1.0 in the mutant. Test:
`tests/test_e6_verdicts.py::test_low_energy_builder_shift_is_the_largest_sector_shift`.

**V10.** `certify (S4 branch)`, Or->And; 3.1.0 `certify.py:911` (site 181); head `certify.py:1598` (site 425).
Verdict: **test gap**. With 'and' the option eigenspaces = 'none' no longer narrows S4 when eigenvectors exist (the
eigenspace bounds are computed and S4 can be CERTIFIED), and a claim without eigenvectors falls through to the next
branches (NOT_CHECKED with another reason code). Input: Heisenberg chain N = 6, the four lowest pairs,
Options(eigenspaces='none'): NOT_CHECKED with NARROWED_BY_USER in the original. Test:
`tests/test_e6_verdicts.py::test_eigenspaces_none_narrows_s4`.

**V11.** `audit_sector`, constant 1->2; 3.1.0 `sectors.py:64` (site 26); head `sectors.py:70` (site 27). Verdict:
**test gap**. The row width used for an operator with no rows. The rounding term multiplies norms of empty products,
which fro_upper bounds by a tiny guard (about 1.6e-162), not zero, so the recorded invariance and compression defects
of an empty operator grow by about one ulp: looser, sound, only for 0 x 0 inputs (not reachable from certify, where
every space has dimension at least 1). Test:
`tests/test_e6_verdicts.py::test_audit_sector_of_an_empty_operator_uses_width_one`.

**V12.** `certify (S3 gate)`, Eq->NotEq; 3.1.0 `certify.py:809` (site 368); not at the head (rewritten). Verdict:
**test gap**. In 3.1.0 the dense LDL^T memory estimate of the S3 gate was formed when inertia_method == 'dense' or n
<= 4096; the mutant forms it for n > 4096 exactly when the method is not dense. With a budget, a large sparse claim is
then gated by the dense estimate (NOT_CHECKED instead of a count), and a forced dense method on a large operator is
not gated at all. Input: a diagonal operator of dimension 5000 with a budget of 100 MB (dense estimate 381 MiB). The
head writes the estimate differently (the method the planner chooses selects the dense or the sparse estimate,
certify.py:1394-1399), so the 3.1.0 site no longer exists; the new test pins the head's form with the same comparison
(_meth == 'dense', Eq->NotEq at certify.py:1396, site 265): dimension 5000, budget 300 MB, sparse estimate 251 MiB
fits, dense estimate 381 MiB is gated. Test:
`tests/test_e6_verdicts.py::test_s3_gate_uses_the_estimate_of_the_chosen_method`.

**V13.** `exact_matrix`, Mult->Div; 3.1.0 `checker.py:230` (site 68); head `checker.py:232` (site 71). Verdict:
**equivalent**. key = R / n + C instead of R n + C. The key only marks where (R, C) changes along the (R, C)-sorted
arrays. In exact arithmetic R/n + C is strictly increasing along that order (0 <= R < n); in floating point two
consecutive keys could coincide only if 1/n were below the spacing of the doubles near C < n, i.e. for n > 2^26, a
dimension at which the object arrays of the exact checker (several values per state) cannot be held in memory. For
every processable input the same runs are summed. No test.

**V14.** `exact_matrix`, constant 0->1; 3.1.0 `checker.py:217` (site 259); head `checker.py:219` (site 263). Verdict:
**test gap**. The exact matrix of a spec without terms gets one row index and no column index; the next use raises
ValueError ('array is not broadcastable'), so S6 (and exact_recheck_lowest) end with an exception for the zero
Hamiltonian instead of a status. Input: two spin-1/2 sites with no terms, claim 0 with e_0. Test:
`tests/test_e6_verdicts.py::test_exact_matrix_of_a_spec_without_terms_is_empty`,
`tests/test_e6_verdicts.py::test_exact_recheck_of_a_spec_without_terms_ends_with_a_status`.

**V15.** `orbit_columns`, Add->Sub; 3.1.0 `exact_sectors.py:141` (site 91); head `exact_sectors.py:142` (site 92).
Verdict: **soundness-relevant**. The real part of every accumulated orbit coefficient is negated, so each column w
becomes -conj(w), a column of the conjugate character. For a real H the conjugate block is the complex conjugate of
the true block and has the same spectrum (the worksheet's 'equivalent for real H'); for a complex H the counts of
sector k come from sector -k. Input (demonstrated at the head, where the site is unchanged): four-site ring with
hopping 0.25i S+S- + h.c., next-nearest hopping 0.25, field 0.125; sector k = pi/2 has spectrum (-0.875, -0.125, 0), k
= -pi/2 (-1.125, 0, 0.125). The claim 'lowest in k = pi/2 is -0.125' (omitting -0.875) is FAILED by the original and
CERTIFIED by the mutant. Test:
`tests/test_e6_verdicts.py::test_sector_recheck_fails_a_claim_that_omits_the_sector_ground_state`.

**V16.** `hermitian_part`, constant 0->1; 3.2.1 `construct.py:220` (site 41); 3.2.3 `construct.py:220` (site 41);
3.3.0 `construct.py:222` (site 41); head `construct.py:222` (site 41). Verdict: **soundness-relevant**. asym = H - H^H
has exactly one stored nonzero entry when one diagonal entry of H is not real and the rest is Hermitian; the mutant
then returns H itself instead of (H + H^H)/2. Input: certify_low_energy with H_full = sigma^x + diag(-i, 0) on one
spin-1/2 site and the sectors (1, i)/sqrt(2), (1, -i)/sqrt(2) with blocks [[0]]: the Hermitian part maps each sector
vector to an orthogonal vector of norm 1, so each invariance defect is 1, but the mutant audits H_full itself and
records 0.7071 for the first sector, a bound below the quantity it bounds. The same function prepares the reference
operator of the sector audit of S1 (certify.check_model_fidelity). Test:
`tests/test_e6_verdicts.py::test_hermitian_part_symmetrises_a_single_nonreal_diagonal_entry`,
`tests/test_e6_verdicts.py::test_low_energy_audit_bounds_the_defect_of_the_hermitian_part`.

**V17.** `<module>`, drop USub; 3.2.1 `fp.py:40` (site 84); head `fp.py:45` (site 129). Verdict: **equivalent**. The
constant _SQRT_HALF_2M537 is defined and read nowhere: no module of certify_ed, tests, experiments or docs names it
(it is still unused at the head). Changing its value changes no output. No test.

**V18.** `_certify_lowest`, And->Or (3.2.1); Eq->NotEq (3.2.3); 3.2.1 `certify.py:640` (site 41); 3.2.3
`certify.py:650` (site 172); head `certify.py:700` (site 42 (And->Or), 194 (Eq->NotEq)). Verdict: **test gap**. Both
mutants change the branch that returns INCONCLUSIVE with the reason 'claimed pairs not all certified distinct'. The
status of S3 is INCONCLUSIVE in every case either way (after the loop no count with r.negative != k can give FAILED: a
missing level below the top claim already returned FAILED inside the loop with the same cached count). For claims that
are not distinct with a count above k the original records the inertia finding unclaimed_near_top and its reason; the
mutants drop both. Input: diag(0, 1e-9, 2e-9, 1, 2) with the claim [0, 0] and two copies of e_0: original reason 'at
least one unclaimed eigenvalue lies within 1.00e-08 above the highest claimed one' and unclaimed_near_top = 1, mutants
the generic reason and no count. Test:
`tests/test_e6_verdicts.py::test_s3_keeps_the_unclaimed_count_when_the_claim_is_not_distinct`.

**V19.** `certify_by_counts`, Add->Sub; 3.2.1 `checker.py:535` (site 494); head `checker.py:553` (site 498). Verdict:
**soundness-relevant**. Pinned since 3.2.2 (roadmap N-02). With gd - dd on the right-hand side a witness window that
meets the top component counts as separated, so a count that may include the claimed eigenvalue itself gives FAILED: a
wrong FAILED, never a wrong CERTIFIED. Input (tests/test_e6_pins.py): one component [0, 1], witness at g = -64 with
delta 64 or 100. Test: `tests/test_e6_pins.py::test_witness_window_meeting_the_top_component_is_not_separated`.

**V20.** `exact_matrix`, constant 0->1; 3.2.1 `checker.py:234` (site 164); head `checker.py:236` (site 168). Verdict:
**soundness-relevant**. keep = (RE != 0) | (IM != 1) drops every summed entry whose scaled value is exactly 0 + 1i and
keeps exact zeros. For a Hermitian spec the conjugate entry 0 - 1i stays, so the exact matrix is no longer Hermitian
and S6 reports 'declared model is not Hermitian' (a wrong FAILED): input S^y on one spin-1/2 site (scaled entries -1i
and +1i over the denominator 2). For a declared model that is not Hermitian the dropped entry can be its only
non-Hermitian part: 1j n on one fermion site has the single entry 0 + 1i, the mutant's exact matrix is the zero
matrix, and exact_recheck_lowest certifies the claim 'the two lowest eigenvalues are 0 and 0' (2 x 2 identity) for a
model the original refuses (NOT_CHECKED, complex model). With the claim of one 0 the mutant's result is INCONCLUSIVE,
since the zero matrix has the eigenvalue 0 twice. Test:
`tests/test_e6_verdicts.py::test_exact_matrix_keeps_a_unit_imaginary_entry`,
`tests/test_e6_verdicts.py::test_exact_recheck_refuses_a_non_hermitian_declared_model`.

**V21.** `_probe_comparison`, Mult->Div; 3.2.1 `certify.py:519` (site 416); head `certify.py:577` (site 478). Verdict:
**test gap**. Only for specs that are not real: the imaginary parts of the random S1 probes become reciprocals of
Gaussian numbers. The probe stays continuously distributed, so the probability argument of the probabilistic S1 holds
for both; the recorded max_relative_difference changes for every such input, and the status can change where the
relative difference lies near the tolerance (input: a matrix-free producer differing from the spec by a perturbation
acting on one coordinate). The test pins the documented Gaussian probes with the fixed seed (|Im z| < 8 over the three
probes of dimension 16; the mutant's reciprocals exceed it). Test:
`tests/test_e6_verdicts.py::test_probe_vectors_are_gaussian_in_both_parts`.

**V22.** `audit_sector`, Or->And; 3.2.1 `sectors.py:57` (site 1); head `sectors.py:62` (site 1). Verdict:
**soundness-relevant**. Pinned since 3.2.2 (N-02). With 'and' the real rounding constants are used when only one of V,
H, Hs is complex: the isometry, invariance and compression defects become smaller than the proven bounds (gamma_dot of
complex arithmetic is up to twice the real one). Input: a one-dimensional sector of diag(1, 2, 3) with exactly one
input stored as complex (tests/test_e6_pins.py). Test:
`tests/test_e6_pins.py::test_audit_sector_uses_complex_constants_when_any_input_is_complex`.

**V23.** `_popcount`, constant 1->2; 3.2.1 `construct.py:139` (site 96); 3.2.3 `construct.py:139` (site 96); 3.3.0
`construct.py:140` (site 96); head `construct.py:140` (site 96). Verdict: **soundness-relevant**. The changed line is
the fallback for NumPy without np.bitwise_count (NumPy < 2.0), so it is not reached on the stack of the E6 runs (NumPy
2.4) and survives there; it is reached on the supported floor stacks (NumPy 1.22 and 1.26). With x & 2 the count is
twice the number of set bits above bit 0, always even, so every Jordan-Wigner parity is even: the bitwise builder
(construct.py:168) and the exact checker (checker.py:206) both build a fermion matrix with the wrong signs, and S1 and
S6 then compare a producer against that same wrong matrix. Input: three fermion sites with c+_0 c_2 + h.c.; with the
fallback forced, the matrix differs from the one built with np.bitwise_count in the entries whose sign depends on site
1. Test: `tests/test_e6_verdicts.py::test_popcount_fallback_counts_the_set_bits`,
`tests/test_e6_verdicts.py::test_fermion_signs_do_not_depend_on_the_popcount_path`.

**V24.** `check_model_fidelity`, constant 0->1; 3.2.1 `certify.py:493` (site 521); head `certify.py:551` (site 602).
Verdict: **test gap**. In the branch where the producer matrix equals the reference within the tolerance, its
asymmetry herm is a few ulps, so herm > 1 is never true and the mutant takes D = Hp - Href instead of herm(Hp) - Href.
The shift stays a valid bound: herm(Hp) - H_spec is the Hermitian part of Hp - H_spec, and taking the Hermitian part
does not increase the 2-norm, so max(||Hp - Href||_1, ||Hp - Href||_inf) plus the builder shift still bounds it (Lemma
A2). It is a different and larger number. Input: the Heisenberg chain N = 4 with the (3, 5) entry of the producer
matrix raised by one ulp: model_shift_bound grows from the 1/2-ulp to the 1-ulp row sum. Test:
`tests/test_e6_verdicts.py::test_model_shift_compares_the_hermitian_part_of_the_producer_matrix`.

**V25.** `restrict_to_u1`, drop Not; 3.2.1 `sectors.py:179` (site 16); head `sectors.py:196` (site 16). Verdict:
**test gap**. The mutant returns None for every support inside one digit-sum sector (line 179), and a support across
sectors also gives None later (index_of fails), so the U(1) restriction is never used and every sector audit falls
back to the full space. Statuses do not change, but the records do: S1's audit_space becomes 'full Hilbert space' and
the builder shift is computed over the full space (larger where a sector of larger row sums exists, e.g. a field
term), which enlarges model_shift_bound and the radii of S2 to S4 (sound); the same in compose.certify_low_energy
(m_build). Input: Heisenberg chain N = 4 and a support in the digit-sum sector 2. Test:
`tests/test_e6_verdicts.py::test_restrict_to_u1_takes_a_one_sector_support`.

**V26.** `_plan_points.tight`, constant 4->5; 3.2.1 `checker.py:443` (site 291); head `checker.py:461` (site 295).
Verdict: **test gap**. The bracket points of a multiplet lie at min(max(64 width, scale 1e-11), gap/4) from the
component; with gap/5 they move closer. Every count is exact (or has its delta), so both placements give true
statements; the certified level enclosure of a multiplet (between its bracketing points) changes when gap/4 is the
minimum. Input: a doublet [0, 1/1000] followed by a single value at 1/10 (gap/4 = 0.02475 < 64 x 1/1000). Test:
`tests/test_e6_verdicts.py::test_plan_points_bracket_a_multiplet_next_to_a_single_value`.

**V27.** `trace_moments_check`, Mult->Div; 3.2.1 `sectors.py:120` (site 65); head `sectors.py:137` (site 68). Verdict:
**soundness-relevant**. The trace tolerance becomes rtol/scale with scale = max(1, ||H||_F^2) >= 1, so the public
check of audit_decomposition becomes stricter: consistent (and passed) turn False on correct decompositions whose
trace sums differ by rounding. That 'not consistent' is a false verdict of a public check (class rule). Input: H =
diag(2, 3), blocks [2] and [3 + 1e-11]: a difference of 1e-11 lies within 1e-10 x 13 but not within 1e-10 / 13. Test:
`tests/test_e6_verdicts.py::test_trace_check_tolerance_scales_with_the_frobenius_norm`.

**V28.** `nonfinite_columns`, Eq->NotEq; 3.2.1 `enclosure.py:537` (site 185); 3.2.3 `enclosure.py:541` (site 185);
head `enclosure.py:675` (site 209). Verdict: **benign**. Only the bytes per entry passed to column_blocks change (16
and 8 swapped), hence the width of the column blocks in which the claimed vectors are scanned for non-finite entries.
Every column is scanned once whatever the block width, and the returned list of bad columns is the same; only the
memory of the scan changes. A change of the memory alone is benign by the class definitions. No test.

**V29.** `_count_sector_below`, FloorDiv->Mult; 3.2.1 `exact_sectors.py:202` (site 26); head `exact_sectors.py:203`
(site 27). Verdict: **soundness-relevant**. Pinned since 3.2.2 (N-02). The count of a complex sector block from its
real embedding (every eigenvalue twice) is nu // 2; nu * 2 is four times the true count, so a claim whose count is off
by a factor can be matched (a wrong S6 count). Input (tests/test_e6_pins.py): the Gaussian block [[0, i], [-i, 0]].
Test: `tests/test_e6_pins.py::test_complex_sector_block_count_through_real_embedding`.

**V30.** `LocalSpace.shift_components`, constant 0.0->1.0; 3.2.1 `localops.py:189` (site 232); head `localops.py:189`
(site 232). Verdict: **benign**. Pinned since 3.2.2 (N-02). The amplitude of the fermion lowering letter at the
out-of-range digit k = 0 changes, an entry that every builder (bitwise, SpecOperator, MatrixFreeOperator,
checker.exact_matrix) masks; no matrix and no statement changes, only the value LocalSpace.shift_components returns
(correcting the worksheet's reading 'the built matrix changes'). Test:
`tests/test_e6_pins.py::test_fermion_letter_amplitudes_are_pinned`.

**V31.** `certify (S2 record)`, IsNot->Is; 3.2.1 `certify.py:1054` (site 629); head `certify.py:1310` (site 642).
Verdict: **test gap**. The S2 record field sector_lift_shift (the shift that lifts the sector radii to the full
operator, with which the summary states the full-operator radius) becomes None for sector claims and 0.0 for
full-space claims. Statuses and radii are unchanged; the record no longer carries the number the full-operator
statement needs. Input: a k = 0 sector claim of the Heisenberg chain N = 6 with its sector isometry. Test:
`tests/test_e6_verdicts.py::test_s2_records_the_sector_lift_shift_of_a_sector_claim`.

**V32.** `merge_intervals`, And->Or; 3.2.1 `spectrum.py:103` (site 38); head `spectrum.py:104` (site 38). Verdict:
**soundness-relevant**. Pinned since 3.2.2 (N-02). A merged interval was flagged counted when one part was, so
'complete' could hold for a spectrum with an uncounted sector interval. Input (tests/test_e6_pins.py): a counted and
an existence-only interval that overlap. Test:
`tests/test_e6_pins.py::test_merged_interval_is_counted_only_when_both_parts_are`.

**V33.** `certify (S4 model shift)`, Add->Sub; 3.2.3 `certify.py:1393` (site 833); head `certify.py:1634` (site 931).
Verdict: **test gap**. In the factor that moves the S4 cluster bound from the producer operator to the declared model,
lip = max(3.5, sqrt(r) + r) with r = (1 + eta)/(1 - eta), the mutant uses sqrt(r) + 1. sqrt(r) + r exceeds 3.5 for eta
> 0.347, and the mutant's factor stays 3.5 up to eta = 0.724, so the two differ for every eta > 0.347; the mutant's
factor is smaller than the one the derivation of the model-shift step proves, but it is always at least 3.5. Every
number the factor enters is still true. The factor is used once, in eps = up(eps + lip * shift), so the mutant's eps
is at least eps of the operator used plus 3.5 shift, with shift >= ||H_spec - H_prod||_2. (i) The eigenvalues of the
declared model lie within shift of those of the operator used (Weyl's inequality), so the recorded eigenvalue_bound
and the interval J_c = [a - eps, b + eps] still hold the cluster's eigenvalues of H_spec for every factor c >= 1; the
clash test and the bounds below and above the cluster read from J_c stay valid. (ii) Apart from the enclosure, eps
enters only as sep = dist - eps, where it stands for a bound w on the distance of the Ritz values of range(X) from the
claimed values (the comment at certify.py:1661 states w <= eps); for the declared model those Ritz values differ from
the ones of the operator used by at most shift (the difference of the two operators compressed by an orthonormal basis
has norm at most shift), so w_spec <= w_prod + shift <= eps_prod + shift <= eps, and sep and the sin theta bound built
on it stay valid. The mutant's statements are shown true by these arguments, hence test gap. Input where the value
changes: the Heisenberg chain N = 6, the ground state and the triplet claimed with the basis t1, 0.4 t1 + sqrt(0.84)
t2, t3 (cluster eta 0.566, where the factors are 5.51 and 3.5), model shift of S1 positive. Test:
`tests/test_e6_verdicts.py::test_s4_bound_moves_by_the_proven_lipschitz_factor`.

**V34.** `tiny_nonzero`, constant 2->3; 3.2.3 `fp.py:292` (site 229); head `fp.py:562` (site 338). Verdict:
**benign**. Components per row of complex data in the chunked scan of the no-underflow check: with 3 the chunks have
another length and the flat offsets of later chunks are wrong. count and min_magnitude (what decides UNDERFLOW_RISK)
are unchanged; the diagnostic first_indices of an underflow finding of a complex array larger than the chunk (64 MiB)
are wrong. Input: a complex 200 x 4 array with one tiny entry in row 150, chunk size lowered to 1 KiB. Test:
`tests/test_e6_verdicts.py::test_tiny_nonzero_indices_of_a_chunked_complex_scan`.

**V35.** `<module> (_two_product_split)`, constant 2.0->4.0; 3.2.3 `fp.py:483` (site 75); head `fp.py:838` (site 107).
Verdict: **equivalent**. 4.0 ** -1022 underflows to 0.0, so no factor counts as subnormal and the exact rescaling of a
pair with a subnormal factor (Lemma U2) is skipped. Dekker's TwoProduct is still exact for such a pair: the product is
kept only when |fl(ab)| >= 2^-967, so the other factor has |b| >= 2^54 and ulp(b) >= 4; every intermediate of the
split and of the partial products is a multiple of 2^-1074 ulp(b) with at most 53 significant bits, and the Veltkamp
split is exact also for subnormal inputs (Boldo 2006). The rescaled pair has the same exact product and fl(ab), so p
and e are the same; a pair with a factor above 2^995 is rescaled by the top-of-range branch in either case. No
difference in 2000 random subnormal-times-large pairs against exact rationals (probe of this track). No test.

**V36.** `certify_quantum_numbers`, Div->Mult; 3.2.3 `eigenspace.py:168` (site 97); head `eigenspace.py:257` (site
119). Verdict: **test gap**. round(est * lattice) * lattice is a lattice point, but not the nearest one unless the
lattice is 1. Since the bound is below lattice/2 at most one lattice point lies within it, so the mutant never
certifies a wrong value; it fails to certify (INCONCLUSIVE) wherever the lattice is not 1. Input: S = diag(1.5, 0),
lattice 1/2: est 1.5, mutant snaps to 0.5. Test:
`tests/test_e6_verdicts.py::test_quantum_number_snapped_to_a_half_integer_lattice`.
Since `fix/numerics-3.4` the site is in `_label_decision` (`labels = [round(x / L) * L for x in e]`, eigenspace.py:262
at 3.4.0, site 132); the pin table follows it (`fix/e6-pin-sites`).

**V37.** `certify (S2 accuracy target)`, constant 1.0->2.0; 3.2.3 `certify.py:1109` (site 476); head `certify.py:1337`
(site 538). Verdict: **soundness-relevant**. adapter.norm_upper() or 1.0 is reached when the norm bound is 0.0 (the
zero operator) or None (a black-box operator without a norm bound, whose S2 is INCONCLUSIVE anyway). For the zero
operator the default accuracy target 1e-8 max(1, ||H||) becomes 2e-8, and a claim with radius in (1e-8, 2e-8] turns
from FAILED (accuracy presumption) to CERTIFIED. The enclosure itself is true, but the CERTIFIED is against the
documented accuracy target (the recorded target contradicts its stated formula), which the class rule counts as a
wrong CERTIFIED. Input: the 3 x 3 zero matrix, claim 1.5e-8 with e_0. Test:
`tests/test_e6_verdicts.py::test_default_accuracy_target_of_the_zero_operator`.

**V38.** `residual_inf_norm_exact`, constant 0->1; 3.2.3 `checker.py:112` (site 145); head `checker.py:114` (site
149). Verdict: **equivalent**. At 2 pL + pD = 0 the original takes scale = 2 ** 0 = 1 (int), the mutant Fraction(1, 2
** 0) = Fraction(1); the two are equal and every later operation (products with ints, abs, max, Fraction(worst,
scale)) is exact, so the returned bound is the same. For every other exponent both take the same branch. No test.

**V39.** `_weighted_shift_matrix`, constant 0->1; 3.2.3 `checker.py:403` (site 34); head `checker.py:421` (site 35).
Verdict: **soundness-relevant**. M[:] = 1 adds the all-ones matrix J to the integer shift matrix, so the exact inertia
counts eigenvalues of b H - a + J / (den w w) instead of b H - a; with a point of small denominator the change is of
order n. Input: H = -2 sigma^x_0 - sigma^x_1 (eigenvalues -3, -1, 1, 3; ground state (1, 1, 1, 1)/2), claim 'lowest
eigenvalue -1' with the vector (1, -1, 1, -1), next_hint 1: the count point is 0, H + J has one eigenvalue below it,
and the mutant's S6 recheck is CERTIFIED for a claim that omits -3 (original FAILED). Test:
`tests/test_e6_verdicts.py::test_exact_recheck_fails_a_claim_that_omits_the_lowest_eigenvalue`.

**V40.** `_underflow_operands`, constant 0->1; 3.2.3 `certify.py:281` (site 397); head `certify.py:291` (site 448).
Verdict: **benign**. n = adapter.shape[1] instead of shape[0]: equal for every square operator. A non-square operator
is not a valid input (certify raises on its residuals in both versions: 'dimension mismatch'); the mutant differs only
in which probe vector such an operator receives before that error. No test.

**V41.** `certify_quantum_numbers`, constant 2->3; 3.2.3 `eigenspace.py:169` (site 110); head `eigenspace.py:258`
(site 123). Verdict: **test gap**. The condition bound < lattice/2 (one lattice point within the bound) becomes bound
< lattice/3: values with a bound in [lattice/3, lattice/2) are no longer certified (CERTIFIED to INCONCLUSIVE);
conservative. Input: one vector e_0, S = diag(1, 0, 0), lattice 1, planted sin theta 0.42 (bound 0.3528). Test:
`tests/test_e6_verdicts.py::test_quantum_number_certified_below_half_the_lattice_spacing`.
Since `fix/numerics-3.4` the site is in `_label_decision` (`half = L / 2`, eigenspace.py:261 at 3.4.0, site 88); the
pin table follows it (`fix/e6-pin-sites`).

**V42.** `certify (S4 cluster interval)`, Or->And; 3.2.3 `certify.py:1407` (site 741); head `certify.py:1654` (site
828). Verdict: **test gap**. A cluster whose interval [a - eps, b + eps] meets another claimed pair or the window edge
is refused (INCONCLUSIVE) by the original; the mutant refuses only when both happen. S4 bounds sin theta by two
routes. Theorem 6 needs the separation dist - eps > 0, which a clash makes non-positive, so it records nothing (and
the mutant records a non-positive separation_lower_bound). The Davis-Kahan route (davis_kahan.sin_theta_davis_kahan)
uses dist and the residual widths w', not eps, and the code applies it only when dist > w'; dist is measured to the
other claimed pairs' residual intervals and the S3 bound, which S2 and S3 certify to hold every other eigenvalue. Its
bound is therefore true whenever it is recorded, with or without a clash of the eps-intervals, so the mutant's
CERTIFIED clusters state true bounds. The label bound of C-12 also takes the separation, through gamma_0 = sep + w/2 =
dist + (b - a)/2 with J_c = [a - eps, b + eps]; that stays positive and is at most the distance from the midpoint of
J_c to the rest of the spectrum, which is all the label bound needs, so it is true as well: test gap. Input: two
spin-1/2 sites with z fields 1024 + 13 2^-42 and 1024, the three lowest levels claimed with unit vectors, operator the
built matrix, kind 'lowest', eigenspaces 'all' (S1 CERTIFIED with model shift 9.09e-13, S3 CERTIFIED). Original: the
two middle clusters INCONCLUSIVE (interval overlap), S4 INCONCLUSIVE. Mutant: both certified by the Davis-Kahan bound
(sin theta 0.8), S4 CERTIFIED. Test:
`tests/test_e6_verdicts.py::test_s4_refuses_a_cluster_whose_interval_meets_another_claimed_pair`.

**V43.** `_plan_points`, Mult->Div; 3.2.3 `checker.py:438` (site 288); head `checker.py:456` (site 292). Verdict:
**test gap**. Without a usable next_hint the hint above the top component is top + max(1e-6, 1e-6 |top|); the mutant
uses 1e-6 / |top|. For top = 0 it divides by zero (ZeroDivisionError in exact_recheck_lowest and S6); for 0 < |top| <
1 the top count point and the certified next_lower_bound move; every count is exact (as for V26), so the bound read
from the moved point is still true. Input: a component [0, 0] (claim 0 with radius 0) and next_hint None. Test:
`tests/test_e6_verdicts.py::test_plan_points_default_hint_above_the_top`.

**V44.** `commutes_signed_permutation`, Sub->Add; 3.2.3 `eigenspace.py:60` (site 46); 3.3.0 `eigenspace.py:65` (site
46); head `eigenspace.py:68` (site 51). Verdict: **soundness-relevant**. D = A + P^T A P instead of A - P^T A P: the
public exact check answers True exactly when P anticommutes with A and False for a commuting nonzero A. No statement
of certify calls it (it is a public helper for symmetry labels), but its answer is a certified boolean that is false.
Input: A = diag(1, -1), P the swap of the two states: the mutant reports that they commute. Test:
`tests/test_e6_verdicts.py::test_commutes_signed_permutation_on_commuting_and_anticommuting_pairs`.

**V45.** `_plan_points`, constant 2->3; 3.2.3 `checker.py:458` (site 366); head `checker.py:476` (site 370). Verdict:
**test gap**. Between a multiplet (m = 2) and a following single value the mutant adds the midpoint count to the
bracket point. An extra exact count can only add information: the record's counts change, and an unclaimed eigenvalue
in the gap is then located (FAILED, true) where the original may give INCONCLUSIVE. Input: a doublet [0, 1/1000] and a
single value at 1/10. Test: `tests/test_e6_verdicts.py::test_plan_points_bracket_a_multiplet_next_to_a_single_value`.

**V46.** `_unit`, drop USub; 3.2.3 `exact_sectors.py:289` (site 113); head `exact_sectors.py:290` (site 114). Verdict:
**soundness-relevant**. The Gaussian unit for j/n = 3/4 becomes i instead of -i. A fixed quantum number with that
character projects onto the wrong sector (claims INCONCLUSIVE); when the generator is summed over, the character i
occurs twice and -i never (the dimensions still add up), so the sector k = pi/2 is counted twice and k = -pi/2 not at
all. For a real H the two sectors have the same spectrum; for a complex H the total count is wrong. Input: four-site
ring with hopping 0.5i S+S- + h.c. and field 0.375, all momenta summed: the claim 'the two lowest eigenvalues of H are
-1.4142 and -0.75' omits -1.375 (k = -pi/2); the original is FAILED, the mutant CERTIFIED. Test:
`tests/test_e6_verdicts.py::test_unit_character_values`,
`tests/test_e6_verdicts.py::test_full_space_recheck_counts_both_complex_momenta`.

**V47.** `_kt_block`, constant 2->3; 3.2.3 `certify.py:257` (site 610); head `certify.py:267` (site 680). Verdict:
**benign**. mb * 3 ** 20 instead of mb * 2 ** 20 bytes: the Kato-Temple column blocks are about 3300 times wider than
block_mb allows. Isolated pairs are processed in larger blocks; for sparse and spec operators the products are
bit-identical, for a dense operator BLAS may round a column differently in a wider gemm, which changes the last bits
of a Kato-Temple interval that is still rigorous (the same happens with another block width or thread count of the
original). That case is benign by the class rule; the memory budget block_mb is exceeded, and no statement status
changes. Test: `tests/test_e6_verdicts.py::test_kato_temple_block_fits_the_memory_budget`.

**V48.** `probe_float_environment`, constant 3->4; 3.3.0 `fp.py:543` (site 601); head `fp.py:640` (site 646). Verdict:
**equivalent**. (t[2:4] + t[3:4])[0]: the slice of two elements plus a slice of one broadcasts to two sums, whose
first element is t[2] + t[3], the same value the original compares with 1.0. No test.

**V49.** `certify_by_counts`, And->Or; 3.3.0 `checker.py:541` (site 39); head `checker.py:541` (site 39). Verdict:
**soundness-relevant**. With 'or' the witness count just below the top component is taken whenever the status is
INCONCLUSIVE, not only when the excess lies above a single top component. Two inputs decide the class. With an exact
count model (count_at(g) = number of eigenvalues below g, delta 1e-14), components [-5, -5] x 1 and [-3, -3] x 2 and
eigenvalues -5, -3 - 4e-11, -3, -3 + 3e-11, 1: the original is INCONCLUSIVE; the mutant's witness at -3.00000000003
counts 2 eigenvalues against 1 claimed below and returns FAILED. The same claim without the eigenvalue -3 + 3e-11 is
CERTIFIED by both (the multiplet's brackets, at scale / 1e11, hold -3 - 4e-11), so the three lowest eigenvalues match
the claim and an eigenvalue above them cannot make it false: the FAILED is false. On a second input the mutant's
FAILED is true: two spin-1/2 sites with z fields 1.0 and 0.75 (levels -0.875, -0.125, 0.125, 0.875),
exact_recheck_lowest with the claim [-0.875, 0.125], next_hint 1.625 (the count point 0.875 lies on an eigenvalue and
gives no count): original INCONCLUSIVE, mutant FAILED, and the claim does omit -0.125. The first input shows a wrong
FAILED, hence soundness-relevant. Test: `tests/test_e6_verdicts.py::test_no_witness_count_below_a_top_multiplet`.

**V50.** `_edge_count_exact`, And->Or; 3.3.0 `certify.py:849` (site 212); head `certify.py:851` (site 212). Verdict:
**soundness-relevant**. The edge count is exact only when both sides of the collar [e - beta_e, e + beta_e] lie inside
(sigma_1 + beta_1, sigma_2 - beta_2); with 'or' one side suffices, and an eigenvalue in the uncovered part of the
collar is missed. Input in the count model of Lemma 4 (each count the smallest value the lemma allows): one eigenvalue
at -5e-4, edge e = 0 with beta_e = 1e-3, count below the edge with beta 1e-3 and above it with beta 1e-2. In the first
round sigma_2 - beta_2 = -2e-3 lies below the collar; the counts at sigma_1 and sigma_2 are both 0, and the mutant
reports EXACT with nu = 0 although one eigenvalue lies below e (the original widens delta and finds the eigenvalue:
INCONCLUSIVE). The vectorless window count of S3 then rests on a wrong edge count. Test:
`tests/test_e6_verdicts.py::test_edge_count_needs_both_sides_of_the_collar`.

**V51.** `_two_sum_seq`, Sub->Add; 3.3.0 `fp.py:597` (site 214); head `fp.py:694` (site 232). Verdict:
**soundness-relevant**. The recovered TwoSum errors become (a + (s - bb)) + (T - bb), not the rounding errors. When
the remainder is large exact_sum falls back to math.fsum, but when every partial sum before the last two terms is
negligible the wrong errors stay negligible except one term equal to twice the second-to-last term, and the interval
test passes. Input: 4998 terms 1e-200 followed by 0.25 and 1.0: exact_sum returns 1.75 under the mutant, 1.25 under
the original and math.fsum (136 of 200 random sums of this shape are wrong under the mutant, none under the original).
exact_dot inherits it: for x = (2^-150, ..., 2^-150, 2^-10, 1) of dimension 5000 the mutant's exact_dot(x, x) is
1.0000028610229492 with an error bound of 2.2e-16, the true value 1.0000009536743164. A wrong result of an exact
routine: soundness-relevant. Test: `tests/test_e6_verdicts.py::test_two_sum_sequence_recovers_every_rounding_error`,
`tests/test_e6_verdicts.py::test_exact_sum_of_negligible_terms_and_two_large_ones`.

**V52.** `_certify_window`, And->Or; 3.3.0 `certify.py:780` (site 201); head `certify.py:782` (site 201). Verdict:
**test gap**. With 'or' the window statement proceeds when exactly one edge count is conclusive. An inconclusive
InertiaResult always has negative None, so rb.negative - ra.negative raises TypeError: certify ends with an exception
instead of S3 INCONCLUSIVE. No wrong count is used. Input: diag(0, 1, 2, 3), window (1, 2.5) with the claim 2 and e_2:
the dense factorization at the edge 1 has a zero pivot. Test:
`tests/test_e6_verdicts.py::test_window_with_an_edge_on_an_eigenvalue_is_inconclusive`.

**V53.** `_count_block_diagonal`, constant 0->1; 3.3.0 `inertia.py:100` (site 50); head `inertia.py:100` (site 50).
Verdict: **equivalent**. The branch returns (count, ambiguous=True) for a D with a non-finite entry. Its only caller,
inertia_dense, returns earlier when the stored factors are not finite (inertia.py:142), and stores no count when the
result is ambiguous (negative None at line 163), so the returned count is never read. No test.

**V54.** `_exact_recheck_sector_lowest`, Add->Sub; 3.3.0 `exact_sectors.py:349` (site 149); head
`exact_sectors.py:349` (site 149). Verdict: **soundness-relevant**. The mutant's exact sector projection of a claimed
vector x = xr + i xi is P_chi xr - i P_chi-bar xi: for a real claimed vector (xi = 0) nothing changes, for a complex
one part of the vector is projected on the conjugate sector. Input: the four-site ring with (t1, hz, t2) = (0.25i,
0.125, 0.25); v the lowest eigenvector of the k = -pi/2 sector (eigenvalue -1.125), x = i Re(v), declared in k = pi/2
(whose lowest eigenvalue is -0.875) with the claim -1.125 and next_hint -0.5. Original: INCONCLUSIVE, radius 1.0.
Mutant: CERTIFIED, radius 0, enclosure [-1.1250000000000002, -1.1249999999999998] in a sector that has no eigenvalue
there: a wrong CERTIFIED. For the true lowest pair of k = pi/2 of the ring with hopping 0.5i the original certifies
(radius about 0) and the mutant does not (radius 1.414). Test:
`tests/test_e6_verdicts.py::test_sector_recheck_of_complex_claimed_vectors`,
`tests/test_e6_verdicts.py::test_sector_recheck_of_an_imaginary_vector_of_the_conjugate_sector`.

## The rule-classified survivors of the 3.3.0 run

These nine survivors were classed by the rules of `e6_classify.py` and do not await a verdict for
`make_numbers_apps.py`; they are read here because 3.3.0 is the cited version. A rule class is not a verdict. The
rules misread four of these lines (two f-string lines that are not messages, eigenspace.py:142 and spec.py:201, and
two rounding terms that the mutant makes smaller, compose.py:235 and fp.py:329), and four of the nine rows are
soundness-relevant (compose.py:235, fp.py:329, eigenspace.py:142 and spec.py:201). The class 'rounding allowance in a
worst-case bound' does not tell the direction of a change: two of its five members here make the allowance smaller.
The rule-classified survivors of the 3.2.1 run (10) and the 3.2.3 run (8) have not been read; until they are, their
rule classes are not verdicts.

| site (3.3.0) | site index | function | mutation | rule class | verdict | test |
|---|---|---|---|---|---|---|
| `certify.py:233` | 580 | `_Progress.append` | Sub->Add | no effect on statements | benign | none |
| `fp.py:32` | 118 | `<module>` | constant 8->9 | rounding allowance in a worst-case bound | equivalent | none |
| `fp.py:330` | 404 | `residual_entry_count` | constant 1->2 | rounding allowance in a worst-case bound | test gap | `test_residual_entry_count_formula` |
| `eigenspace.py:142` | 74 | `certify_observable` | Sub->Add | no effect on statements | soundness-relevant | `test_observable_statement_text_names_the_certified_interval` |
| `inertia.py:217` | 114 | `inertia_sparse` | constant 2->3 | rounding allowance in a worst-case bound | test gap | `test_apriori_backward_error_of_the_sparse_inertia` |
| `certify.py:664` | 488 | `_certify_lowest` | GtE->Gt | strict vs non-strict comparison | test gap | `test_final_probe_widens_when_the_backward_error_reaches_half_the_margin` |
| `compose.py:235` | 91 | `certify_low_energy` | Pow->Mult | rounding allowance in a worst-case bound | soundness-relevant | `tests/test_cluster_square.py::test_the_eta_of_certify_low_energy_pins_the_product` |
| `spec.py:201` | 59 | `local_space_from_quspin_basis` | constant 2->3 | no effect on statements | soundness-relevant | `test_quspin_spin_three_halves_basis_is_spin_three_halves` |
| `fp.py:329` | 285 | `residual_entry_count` | Add->Sub | rounding allowance in a worst-case bound | soundness-relevant | `test_residual_entry_count_formula` |

**`certify.py:233`** (head certify.py:235 (site 580)). The elapsed time printed in the progress line becomes time() +
t0; only the progress output changes.

**`fp.py:32`** (head fp.py:35 (site 125)). 1 + 9u is not a binary64 number: 9u is 4.5 units in the last place of 1,
and the sum rounds to the even neighbour 1 + 8u. _GUARD is the same number, so no output changes.

**`fp.py:330`** (head fp.py:427 (site 438)). The last term 2 (1 + 4u) of the entry count c_w becomes 2 (2 + 4u): the
additive underflow term grows by 2 u_min per entry (looser, sound).

**`eigenspace.py:142`** (head eigenspace.py:145 (site 77)). The record's statement text names the interval [value +
bound, value + bound]; the numeric fields value and bound are unchanged, but the statement text of the observable
names a false interval, which the class rule counts as soundness-relevant. The rule classed the line by its f-string.

**`inertia.py:217`** (head inertia.py:217 (site 114)). The diagonal term u max|S_ii| 2 of the a-priori backward error
of the sparse path (method 'sparse-apriori', residual='apriori') becomes 3 u max|S_ii|: a larger beta, a looser bound
and true (counts may turn inconclusive near an eigenvalue). The test replicates beta from SuperLU's factors of diag(1,
2, 4, 8) - 3 I, so the unsafe change of the same constant (2 -> 1) is caught as well.

**`certify.py:664`** (head certify.py:666 (site 488)). Only when beta + shift equals (sigma - hi)/2 exactly: the
original widens the last shift to hi + 4 (beta + shift), the mutant keeps it; both give true statements with another
certified next lower bound (test gap). The test plants the equality with a replaced inertia count (beta = 5e-9 at
sigma = 1e-8).

**`compose.py:235`** (head compose.py:236 (site 91, the product)). fro_upper(W) * 2 instead of fro_upper(W) ** 2 in
the rounding term of eta: for a decomposition of dimension n > 4 (||W||_F^2 = n) the term is smaller than the proven
one, so eta and the decomposition shift can be below their bounds. The head computes the square as wf * wf
(fix/cluster-square, 3.3.1.dev0); its mutant Mult->Div (compose.py:236, site 91) is killed by the existing value test.

**`spec.py:201`** (head spec.py:201 (site 59)). (sps - 1) % 3 instead of % 2 decides whether 2S is odd: for sps = 4
the QuSpin importer reads S = 1 (q = 3) instead of 3/2, so the declared model it returns is not the user's. A correct
producer matrix of the spin-3/2 model then gets S1 FAILED against that spec (the dimensions disagree), where the right
spec gives CERTIFIED: a wrong FAILED, soundness-relevant by the class rule. The rule classed the line by its f-string.

**`fp.py:329`** (head fp.py:426 (site 314)). The term 2 g w (1 + gamma_w)(1 + 4u) of the entry count is subtracted:
c_w falls below the count of Lemma U4 (int05_underflow.md), so the additive underflow term of the Theorem 1 radius is
smaller than the proven one (tighter, below the resolution of value tests: decision D-35).

## The survivor of the 3.4.1 run

Run `run_full_20261216` (3.4.1), record `e6_mutation_20261216_115233`: source `c22105411c89cfb0`, tests
`798a7706f947992b`, commit `eab8969`. 64 mutants, 63 killed, 1 survived, none classed 'needs inspection', so
`make_numbers_apps.py` awaits no verdict for this run. The survivor is read here because 3.4.1 is the cited version. A
rule class is not a verdict. For 26 of the 63 kills the first failing test was the check of the pin table's source text
(`tests/test_e6_pin_table.py`), which fails for every mutant of a module with a pinned site; re-run without it, 12 of
the 26 survive (`docs/results/e6_recheck_pin_20261216.json`, `RESULT_evidence_run_3.4.1.md`). Their verdicts are in
the next section.

| site (3.4.1) | site index | function | mutation | rule class | verdict | test |
|---|---|---|---|---|---|---|
| `sectors.py:175` | 124 | `lift_radius` | Add->Sub | rounding allowance in a worst-case bound | soundness-relevant | `test_lift_radius_covers_a_residual_that_the_isometry_defect_stretches` |

**`sectors.py:175`** (site 124; the same line at the head). The factor sqrt(1 + iso) of the lifted radius (sqrt(1 + iso)
r + inv) / sqrt(1 - iso) becomes sqrt(1 - iso). The factor bounds how much V stretches the sector residual, while
sqrt(1 - iso) bounds how much it shrinks the sector vector; the mutant bounds both by the shrinking factor. With H =
diag(0, 1), V = diag(sqrt(1 + e), sqrt(1 - e)), Hs = diag(0, 1) (so H V = V Hs) and the sector vector (s, 1) at mu = 1,
the residual (-s, 0) lies where V stretches and the vector where it shrinks: the full-space radius is about s sqrt((1 +
e) / (1 - e)), and the mutant's radius about s, below it. For an audit that passes (iso at most 1e-10) the mutant's
radius falls short by a relative amount up to about iso, far below the resolution of the value tests, but it is a
number recorded as a bound that a counterexample refutes, so the verdict is soundness-relevant; the rule class does not
tell the direction of the change, and here it misnames the factor, which is not a rounding allowance. The test builds
this example with e = s = 1e-3; it passes at the head and fails on the mutant.

## The 12 survivors of the re-run

The 12 mutants of the re-run that no behavioural test killed, read at the head of 3.5.0.dev0 (the modules of `certify_ed/` are those of the
3.4.1 tag).
Five are not equivalent: two are soundness-relevant and three are test gaps; each now has a test in
`tests/test_e6_verdicts.py` that kills its mutant (`run_mutant` of `experiments/e6_pin_check.py`, outcome `killed`).
Four of them are entries of `PINNED` in that script; `fp.py:437` is not, because its source line also ends
`gram_additive_term` and the pin table names only lines that occur once, so its test is named here. The record
`docs/results/e6_pin_check.json` was made again with the four entries: 58 of 58 pinned mutants killed. Seven are equivalent or benign (they change only resources or record wording).

| site (3.4.1) | site index | function | mutation | verdict | test |
|---|---|---|---|---|---|
| `fp.py:579` | 615 | `tiny_nonzero` | Add->Sub | soundness-relevant | `test_tiny_nonzero_finds_an_entry_in_the_last_row_chunk` |
| `fp.py:437` | 56 | `residual_additive_term` | Add->Sub | soundness-relevant | `test_residual_additive_term_covers_the_lemma_u4_bound` |
| `fp.py:436` | 187 | `residual_additive_term` | Mult->Div | test gap | `test_residual_additive_term_keeps_its_guard_factors` |
| `spectrum.py:70` | 25 | `_sector_blocks` | constant 0->1 | test gap | `test_sector_blocks_group_values_within_atol` |
| `checker.py:398` | 519 | `inertia_exact` | drop USub | test gap | `test_inertia_exact_of_huge_negative_entries_is_tight` |
| `checker.py:590` | 393 | `_status` | constant 0->1 | equivalent | none |
| `fp.py:516` | 331 | `inf_norm_upper` | constant 1->2 | equivalent | none |
| `fp.py:598` | 74 | `min_nonzero_magnitude` | Or->And | equivalent | none |
| `certify.py:1777` | 629 | `certify` (S2 block loop) | constant 1->2 | equivalent | none |
| `certify.py:2319` | 133 | `certify` (device copy) | IsNot->Is | benign (resources) | none |
| `certify.py:2299` | 650 | `certify` (record scope) | IsNot->Is | benign (record wording) | none |
| `compose.py:169` | 32 | `_sector_predicted_mb` | Pow->Mult | benign (resources) | none |

**`fp.py:579`.** The row chunk `src[r:r + step]` becomes `src[r:r - step]`: the first chunk reads rows 0 to n - step - 1
and every later chunk is empty, so an entry below the underflow threshold in the last `step` rows of a chunked array
(larger than 64 MiB in memory, a memmap or a streamed source) is not reported. The no-underflow hypothesis of the
residual and label bounds is then recorded as checked when it does not hold. The test scans a 200 x 4 array in chunks
of 32 rows with one entry of 1e-310 in the last row.

**`fp.py:437`.** `ldexp(t, -1075) + ULP_MIN` becomes `- ULP_MIN`: the additive term A_{n,w} of the residual bound falls
below sqrt(n) c_w u_min, the bound of Lemma U4 (`docs/proofs/int05_underflow.md`), by up to about 1.5 ULP_MIN; for n = 1
and w = 1 it is 1 ULP_MIN against the bound's 2 ULP_MIN (the unmutated term is 3 ULP_MIN).
The term is about 1e-320, so it changes a computed radius only when the residual is itself in the subnormal range,
which is why no value test saw it (decision D-35, as for `fp.py:329` above). The test checks the term against
sqrt(n) c_w 2^-1075 in exact rationals for perfect squares n.

**`fp.py:436`.** `* _GUARD` becomes `/ _GUARD`, which cancels the guard factors (1 + 8u)^2 that cover the three
roundings of sqrt(n) c_w. In the subnormal range the slack of ULP_MIN absorbs the loss, so the bound stays valid
there; the guard shows only where ldexp is exact (t at least 2^53). The test evaluates that range and checks the
margin of more than 12u that the guards give (the unmutated term has at least (1 + 8u)^2 (1 - u)^3 > 1 + 12u).

**`spectrum.py:70`.** `if atol > 0` becomes `if atol > 1`: for 0 < atol <= 1 the values of S are compared unrounded,
values within atol of each other form different sectors, and a matrix that couples them is refused as not conserving
S. A wrong refusal, never a wrong enclosure. The test groups S = (0.5 + 1e-12, 0.5, -0.5) with atol = 1e-6.

**`checker.py:398`.** Dropping the minus of `-int(x)` gives negative entries above 2^900 the wrong sign in the
floating-point proposal of `inertia_exact`. The exact residual beta is computed against the true matrix, so the counts
stay valid (Sylvester and Weyl), but beta is of the size of the entries and the check is useless. The test factors
((2^950, -2^949), (-2^949, 2^950)) and requires beta < 2^910.

**`checker.py:590`.** `max(c[0] ...)` becomes `max(c[1] ...)`: the top claimed component is located by its upper end
instead of its lower end. The comparison `point < top` is made only for separated points, and a separated point meets
no component (`checker.py:535`), so it is below the lower end of the top component exactly when it is below its upper
end. Equivalent.

**`fp.py:516`.** The width of an empty sparse matrix becomes 2 instead of 1; its norm is 0 and the width only scales
it. Equivalent.

**`fp.py:598`.** `min_nonzero_magnitude` has no caller in `certify_ed`, the tests or the experiments. Equivalent; the
function can be removed in a later version.

**`certify.py:1777`.** The chunk of isolated pairs becomes at least 2 wide while the loop step stays at least 1: when the
memory budget allows one column per block, consecutive chunks overlap and a pair's interval is computed twice from the
same product and written twice with the same value. Equivalent.

**`certify.py:2319`.** The device copy of H is not closed after the certificate (D-05); it is freed when the adapter is
collected. Resources only.

**`certify.py:2299`.** The `scope` sentence of the record names a sector block when the audit is absent and the whole
operator when it is present: a wrong sentence in the record, no statement or bound changes. Record wording.

**`compose.py:169`.** The advisory memory estimate of a sector uses 2 * 20 = 40 instead of 2^20 bytes per MiB in its
vector term, which is then about 26 000 times too large and the scheduler runs the sectors one at a time. Resources only.

With these verdicts the behavioural score of the 3.4.1 run is unchanged (51 of 64 killed): the verdicts classify the
survivors, they do not re-run E6. Of the 13 survivors, three are soundness-relevant (`sectors.py:175`, `fp.py:579`,
`fp.py:437`), three are test gaps and seven are equivalent or change only resources or record wording; all six that are
not equivalent are now killed by a test.

## The run of version 3.5.0 (`run_full_20261224`, commit `422b0ee`)

E6 drew 400 mutants of 4713 sites in 17 modules; 275 were killed and 125 survived. All survivors were read, whatever
class the rules give them: 32 are equivalent, 42 benign, 31 test gaps and 20 soundness-relevant. Each survivor of the last two
classes has a test in `tests/test_e6_verdicts_350.py`, named in the last column, that fails on its mutant.

| Site | Function | Mutation | Verdict | Effect of the mutant, or reason | Test |
|---|---|---|---|---|---|
| `basis.py:46` | `u1_state_set` | And->Or | test gap | the list of combinations is used for three or more states per site, where it gives wrong states, for more than 24 sites | `test_u1_state_set_takes_combinations_for_qubits_only` |
| `basis.py:46` | `u1_state_set` | constant 2->3 | test gap | the list of combinations is used for three states per site, where it gives wrong states, for more than 24 sites | `test_u1_state_set_takes_combinations_for_qubits_only` |
| `certify.py:162` | `Options` | constant 14->15 | benign | a default size limit of an additional cross-check |  |
| `certify.py:163` | `Options` | constant 22->23 | benign | the default size limit of the comparison with a reference matrix |  |
| `certify.py:166` | `Options` | constant 60000->60001 | benign | the default size limit of S3 is one larger |  |
| `certify.py:316` | `_underflow_operands` | constant 0->1 | equivalent | the operator is square |  |
| `certify.py:463` | `_builder_underflow_terms` | constant 0.0->1.0 | test gap | one more unit in the count of underflowing products: a larger additive term | `test_builder_underflow_terms_against_their_exact_expressions` |
| `certify.py:469` | `_builder_underflow_terms` | Add->Sub | benign | the last digit of an additive term; the upward steps of its other operations cover the change for every row of fewer than 2^51 terms |  |
| `certify.py:470` | `_builder_underflow_terms` | constant 1.0->2.0 | soundness-relevant | nu / (2 - nu) is about half of gamma: the additive term falls below the expression of its lemma, by a relative amount of the order of the unit roundoff | `test_builder_underflow_terms_against_their_exact_expressions` |
| `certify.py:513` | `_builder_shift` | LtE->Lt | test gap | at equality the longer evaluation is used, which gives a larger shift | `test_builder_shift_covers_underflow_terms_equal_to_the_allowance` |
| `certify.py:743` | `_check_model_fidelity` | constant 400->401 | benign | a diagnostic comparison of invariants is made at 401 terms |  |
| `certify.py:743` | `_check_model_fidelity` | LtE->Lt | benign | a diagnostic comparison of invariants is left out at exactly 400 terms |  |
| `certify.py:769` | `_check_model_fidelity` | Gt->GtE | benign | a matrix that is exactly Hermitian is replaced by the mean of itself and its adjoint, which has the same entries below 2^1023 |  |
| `certify.py:802` | `_probe_comparison` | Add->Sub | benign | the random probe vector is replaced by its complex conjugate, which has the same distribution |  |
| `certify.py:854` | `_certify_lowest` | Add->Sub | benign | the shifts of an estimate this close to the claim are removed by the next test for fractions up to 1; larger fractions add a count |  |
| `certify.py:876` | `_below_top` | Lt->LtE | test gap | a backward error equal to the distance ends the search below the claim: INCONCLUSIVE in place of FAILED | `test_probe_below_the_claim_moves_when_the_backward_error_equals_the_distance` |
| `certify.py:878` | `_below_top` | Add->Sub | test gap | the retry moves by the difference of backward error and model shift and can end INCONCLUSIVE in place of FAILED | `test_probe_below_the_claim_moves_by_the_sum_of_backward_error_and_model_shift` |
| `certify.py:949` | `_certify_lowest` | constant 0->1 | equivalent | the same count, from the same cache, has already ended the function with FAILED in the loop above when it is positive |  |
| `certify.py:991` | `_estimate_next` | Add->Sub | test gap | the estimate of the next eigenvalue of a large sparse matrix is lost, and S3 certifies a smaller gap | `test_estimate_of_the_next_eigenvalue_of_a_large_sparse_matrix` |
| `certify.py:1056` | `_refute_window` | constant 1.0->2.0 | benign | the first distance of the inner shifts from the edges |  |
| `certify.py:1057` | `_refute_window` | Mult->Div | benign | another first distance of the inner shifts from the edges; the counts at the shifts are tested against the edges in every case, and a retry widens the distance |  |
| `certify.py:1075` | `_refute_window` | constant 0->1 | soundness-relevant | the record states at least one eigenvalue inside the window when the counts show none | `test_refuted_window_records_no_eigenvalue_inside_when_there_is_none` |
| `certify.py:1111` | `_edge_count_exact` | constant 32.0->64.0 | benign | the first distance of the two collar shifts; the collar is tested against the counts at the shifts in every case |  |
| `certify.py:1228` | `_exact_statement` | Sub->Add | soundness-relevant | the summary of S6 names a wrong number of values that lie within their residual radii | `test_exact_summary_counts_the_values_outside_multiplets` |
| `certify.py:1538` | `certify` | constant 0.0->1.0 | equivalent | both defaults are finite, and only that is tested |  |
| `certify.py:1670` | `certify` | Sub->Add | soundness-relevant | the rounding allowance is added to the residual instead of subtracted, so that the value is not a lower bound: FAILED against an accuracy target that the pair may meet | `test_a_target_below_the_residual_allowances_is_not_reported_as_failed` |
| `certify.py:1670` | `certify` | constant 0.0->1.0 | equivalent | the replaced value is multiplied by the relative residual, which is 0 where the computed residual is 0 |  |
| `certify.py:1766` | `certify` | Sub->Add | benign | the recorded time of S3 |  |
| `certify.py:1783` | `certify` | constant 0->1 | equivalent | the operator is square |  |
| `certify.py:1785` | `certify` | Eq->NotEq | test gap | the refusal for underflow risk goes to the wrong kind of claim | `test_vectorless_window_claim_with_underflow_risk_names_the_reason` |
| `certify.py:1908` | `certify` | Mult->Div | test gap | Kato-Temple intervals wider than the residual interval are listed as well | `test_a_kato_temple_interval_wider_than_the_residual_interval_is_left_out` |
| `certify.py:2000` | `certify` | Gt->GtE | benign | an enclosure that ends exactly at the window has distance zero to it, and the next test gives the same status with another reason |  |
| `certify.py:2005` | `certify` | Lt->LtE | equivalent | the test only guards an empty maximum; a value equal to the end of a cluster belongs to the cluster |  |
| `certify.py:2006` | `certify` | Gt->GtE | equivalent | the test only guards an empty minimum; a value equal to the end of a cluster belongs to the cluster |  |
| `certify.py:2187` | `certify` | Sub->Add | benign | the recorded time of S7 |  |
| `certify.py:2290` | `certify` | Eq->NotEq | soundness-relevant | the summary of S8 names a wrong number of exactly degenerate clusters | `test_s8_summary_counts_the_exactly_degenerate_clusters` |
| `certify.py:2357` | `certify` | Eq->NotEq | soundness-relevant | the list of what is not verified names completeness for claims whose completeness is certified and leaves it out for the subset claims | `test_the_missing_completeness_statement_is_named_for_subset_claims_only` |
| `certify.py:2512` | `_correlations` | Eq->NotEq | test gap | the reason of an open pair is looked up in a certified pair and the request ends in an exception record | `test_correlation_reason_is_the_one_of_the_open_pair` |
| `certify.py:2520` | `_correlations` | drop Not | benign | the wording of the reason of an unreadable request |  |
| `checker.py:45` | `negative_count_exact` | Lt->LtE | equivalent | a zero pivot has ended the function before |  |
| `checker.py:101` | `residual_inf_norm_exact` | constant 0->1 | equivalent | the matrix is square |  |
| `checker.py:105` | `residual_inf_norm_exact` | Pow->Mult | test gap | factor entries above 20 are refused | `test_exact_residual_accepts_factor_entries_up_to_the_grid_limit` |
| `checker.py:110` | `residual_inf_norm_exact` | constant 53->54 | equivalent | the test before it bounds the entries by 2^52 |  |
| `checker.py:110` | `residual_inf_norm_exact` | constant 2->3 | equivalent | the test before it bounds the entries by 2^52 |  |
| `checker.py:207` | `exact_matrix` | Eq->NotEq | test gap | every fermion sign is reversed: no change for an even number of fermion operators; for an odd number the matrix of the model with the sign of these terms reversed, so that correct vectors are refused | `test_exact_matrix_of_a_term_with_one_fermion_operator` |
| `checker.py:221` | `exact_matrix` | constant 1->2 | benign | numerators and common denominator are both twice as large; the matrix is the same |  |
| `checker.py:380` | `inertia_exact` | constant 256->257 | benign | the number of rows per block of an exact product |  |
| `checker.py:394` | `inertia_exact` | constant 0->1 | equivalent | the matrix is square |  |
| `checker.py:415` | `inertia_exact` | drop USub | equivalent | only the signs of the scaled entries are read, and the scale is positive |  |
| `checker.py:432` | `inertia_exact` | GtE->Gt | equivalent | at zero both branches give 1 |  |
| `checker.py:524` | `_plan_points` | constant 2->3 | test gap | a pair at the top of the claim loses the count next to it, and its enclosure is wider | `test_plan_points_brackets_a_multiplet_at_the_top_tightly` |
| `checker.py:585` | `_decide` | Sub->Add | soundness-relevant | the lower bound of S6 on the next eigenvalue lies above the count point by the backward error instead of below it | `test_next_eigenvalue_bound_of_the_exact_check_is_below_the_point` |
| `compose.py:83` | `_sector_record` | And->Or | benign | a note on an asymmetry of size zero |  |
| `compose.py:120` | `_sector_record` | constant 8->9 | benign | the number of listed values |  |
| `compose.py:169` | `_sector_predicted_mb` | Mult->Div | benign | an advisory memory estimate |  |
| `construct.py:195` | `build_bitwise` | constant 0->1 | test gap | a term with coupling zero counts as leaving the state set, and the model is refused | `test_a_term_with_coupling_zero_does_not_leave_the_state_set` |
| `construct.py:353` | `product_tolerance` | constant 2->3 | test gap | a larger tolerance of the entrywise comparison in S1; the difference it admits is in the model shift of every radius | `test_product_tolerance_follows_its_formula` |
| `declared.py:59` | `_expand` | Add->Sub | equivalent | the diagonal entries of every local operator are real |  |
| `declared.py:126` | `_formal_difference` | Add->Sub | soundness-relevant | the products of single-site matrices are rescaled by a wrong factor where their first entry is not real; in the elimination for terms of many letters an operator that is not Hermitian passes as Hermitian | `test_a_product_of_letters_on_one_site_is_compared_with_its_sum_by_value` |
| `declared.py:127` | `_formal_difference` | drop USub | soundness-relevant | as for line 126: a wrong factor where the first entry of a product is not real | `test_a_product_of_letters_on_one_site_is_compared_with_its_sum_by_value` |
| `eigenspace.py:198` | `quantum_number_bound` | GtE->Gt | test gap | the zero operator gets no label | `test_label_bound_of_the_zero_operator_is_zero_and_finite` |
| `eigenspace.py:223` | `_is_hermitian` | constant 0->1 | equivalent | an array that is not square is not equal to its transpose, whose shape differs |  |
| `eigenspace.py:289` | `_label_decision` | Gt->GtE | test gap | a list with one allowed value ends in an exception | `test_label_decision_with_one_allowed_value` |
| `enclosure.py:72` | `_device_error_text` | LtE->Lt | benign | the length of a message |  |
| `enclosure.py:72` | `_device_error_text` | Sub->Add | benign | the length of a message |  |
| `enclosure.py:110` | `OperatorAdapter` | Eq->NotEq | soundness-relevant | the constants of real arithmetic are used for the operator of a complex specification | `test_spec_operator_adapter_is_complex_for_complex_specs_only` |
| `enclosure.py:127` | `OperatorAdapter` | constant 2->3 | test gap | one more rounding in the norm of an operator applied term by term: a looser bound | `test_norm_of_a_term_by_term_operator_uses_the_roundings_of_its_rows` |
| `enclosure.py:153` | `OperatorAdapter` | Eq->NotEq | benign | the wording of a reason |  |
| `enclosure.py:316` | `column_blocks` | constant 1->2 | benign | the block width of an operator of dimension 1 |  |
| `enclosure.py:456` | `residuals` | drop Not | benign | a dataset that fits in one block is converted to an array by the products instead of before them, with the same values |  |
| `enclosure.py:498` | `residuals` | Add->Sub | soundness-relevant | the additive underflow term is subtracted from the residual bound | `test_residual_bound_contains_the_additive_term` |
| `enclosure.py:632` | `nonfinite_columns` | constant 0->1 | benign | the block width of a scan |  |
| `enclosure.py:634` | `nonfinite_columns` | Eq->NotEq | benign | the block width of a scan |  |
| `enclosure.py:634` | `nonfinite_columns` | constant 2->3 | benign | the block width of a scan |  |
| `enclosure.py:837` | `kato_temple` | Add->Sub | soundness-relevant | the residual of the Rayleigh quotient is bounded without the width of its interval | `test_kato_temple_adds_the_width_of_the_quotient_to_the_residual` |
| `exact_sectors.py:34` | `site_permutation` | constant 1->2 | test gap | the order of a cycle of odd length is doubled | `test_order_of_a_cyclic_site_permutation` |
| `exact_sectors.py:71` | `FiniteGroup` | drop USub | test gap | a symmetry with the phase -1 is refused | `test_finite_group_accepts_the_phase_minus_one` |
| `exact_sectors.py:196` | `_count_sector_below` | Or->And | soundness-relevant | a missing count ends in an exception, and an odd count of the doubled matrix, which only a fault can give, is accepted | `test_exact_sector_count_without_a_count_or_with_an_odd_one` |
| `fp.py:46` | `module` | constant 537->538 | equivalent | the constant has no user |  |
| `fp.py:46` | `module` | Pow->Mult | equivalent | the constant has no user |  |
| `fp.py:199` | `upper_float` | drop USub | equivalent | 0.0 and -0.0 compare equal and enter every later operation with the same result |  |
| `fp.py:244` | `module` | constant 500->501 | benign | scaling by powers of two starts one power later, inside the range where the squares neither overflow nor underflow |  |
| `fp.py:244` | `module` | constant 500->501 | benign | scaling by powers of two starts one power later, inside the range where the squares neither overflow nor underflow |  |
| `fp.py:302` | `modulus_up` | Pow->Mult | test gap | the modulus of an integer above 106 is one step too large: a looser bound | `test_modulus_of_small_integers_is_exact` |
| `fp.py:324` | `_modulus_up_into` | Gt->GtE | equivalent | one-dimensional arrays take the branch that works in rows, with the same values |  |
| `fp.py:335` | `_modulus_up_into` | Gt->GtE | equivalent | a one-dimensional array takes the branch for small arrays of more dimensions, with the same values |  |
| `fp.py:410` | `norm_underflow_term` | constant 1.0->2.0 | test gap | the term is twice as large: a looser bound | `test_norm_underflow_term_against_its_exact_expression` |
| `fp.py:427` | `residual_entry_count` | Mult->Div | benign | for widths up to 2^26 the change is below 2^-52, inside the guard factors of the term |  |
| `fp.py:428` | `residual_entry_count` | Add->Sub | benign | the change is below 1e-29 against a sum of at least 2, far below its rounding, which the guard factors of the term cover |  |
| `fp.py:428` | `residual_entry_count` | Mult->Div | benign | the change is below 1e-29 against a sum of at least 2, far below its rounding, which the guard factors of the term cover |  |
| `fp.py:447` | `gram_additive_term` | constant 1->2 | test gap | the term of a single vector is twice as large: a looser bound | `test_gram_additive_term_against_its_exact_expression` |
| `fp.py:449` | `gram_additive_term` | constant 1075->1076 | soundness-relevant | the term is half of what its lemma requires | `test_gram_additive_term_against_its_exact_expression` |
| `fp.py:546` | `module` | constant 64->65 | benign | the chunk size of the underflow scan |  |
| `fp.py:568` | `tiny_nonzero` | LtE->Lt | benign | an array of exactly the chunk size is scanned in chunks |  |
| `fp.py:584` | `tiny_nonzero` | Sub->Add | benign | more indices of tiny entries are listed; their number is unchanged |  |
| `fp.py:660` | `probe_float_environment` | constant 5->6 | equivalent | a second sum is formed and not read |  |
| `fp.py:666` | `probe_float_environment` | constant 4->5 | benign | the shape of a test matrix; the product tests the same entry |  |
| `fp.py:850` | `exact_sum` | Lt->LtE | equivalent | both paths return the correctly rounded sum |  |
| `fp.py:871` | `exact_sum` | Mult->Div | soundness-relevant | the allowance is a quarter of the derived one and below the rounding errors it covers, so that a wrongly rounded sum can be accepted | `test_exact_sum_slack_bounds_the_error_of_its_compensation` |
| `fp.py:876` | `exact_sum` | Or->And | equivalent | for a zero or non-finite leading part the interval test that follows is false, except for an exact zero, and the same fallback is taken |  |
| `fp.py:891` | `_inside_rounding_interval` | Lt->LtE | equivalent | the compared number is already one step above the exact one, so equality still means strictly inside |  |
| `fp.py:901` | `module` | constant 966->967 | soundness-relevant | the bound on a product that is left out is short by the smallest rounding unit | `test_tiny_bound_covers_the_largest_product_left_out` |
| `fp.py:910` | `module` | constant 64->65 | equivalent | another exact scaling by a power of two |  |
| `fp.py:939` | `_two_product_split` | GtE->Gt | equivalent | a factor of exactly 2^995 is split without overflow |  |
| `fp.py:947` | `_two_product_split` | And->Or | equivalent | the scaled products are scaled back through a mask that is empty in the other case |  |
| `fp.py:980` | `exact_dot` | constant 2->3 | test gap | a larger error bound where the sum of both parts overflows | `test_exact_dot_error_where_the_sum_of_the_parts_overflows` |
| `inertia.py:105` | `_count_block_diagonal` | Add->Sub | equivalent | D is symmetric and block diagonal: the other entry of the test is zero, or a repetition of the first |  |
| `inertia.py:194` | `inertia_sparse` | Or->And | soundness-relevant | a factor that is not unit lower triangular would be used for a count; SuperLU has not returned one | `test_sparse_factor_without_unit_diagonal_gives_no_count` |
| `inertia.py:203` | `inertia_sparse` | constant 0->1 | equivalent | a sign below 1 is -1 or 0, and zero pivots are refused before |  |
| `inertia.py:220` | `inertia_sparse` | Sub->Add | benign | the recorded time of a count |  |
| `inertia.py:308` | `count_bounds` | Sub->Add | soundness-relevant | the text of a count bounds the number of eigenvalues below sigma + beta by nu, which is false in general | `test_text_of_a_count_has_the_lower_end_first` |
| `localops.py:40` | `_parse_spin` | drop Not | equivalent | both branches are the same expression |  |
| `outward.py:24` | `_outward` | constant 4->5 | benign | the number of attempts before the longest decimal is taken |  |
| `outward.py:33` | `_outward` | GtE->Gt | equivalent | a decimal of this length that equals the number is returned by the first test |  |
| `outward.py:44` | `text_up` | constant 15->16 | benign | one more digit in a printed bound, which is still on the same side |  |
| `outward.py:49` | `text_toward` | constant 15->16 | benign | one more digit in a printed end, which is still on the same side |  |
| `sectors.py:93` | `audit_orthogonality` | Mult->Div | soundness-relevant | the rounding allowance of the products is divided by the norms | `test_orthogonality_audit_allows_for_the_rounding_of_the_products` |
| `sectors.py:289` | `audit_label` | Sub->Add | test gap | for isometries of more than 4e7 entries the defects of the wrong roots of unity are compared; the bound that follows then refuses the label | `test_label_audit_of_a_large_isometry` |
| `sectors.py:296` | `audit_label` | Mult->Div | soundness-relevant | the error of the computed root of unity enters the defect divided by the norm of the isometry instead of multiplied by it | `test_label_defect_contains_the_error_of_the_root` |
| `sectors.py:301` | `audit_label` | Lt->LtE | test gap | the symmetry of order one gets its label, which holds for every isometry, also at a defect of exactly 1 | `test_label_audit_refuses_an_isometry_defect_of_one` |
| `sectors.py:301` | `audit_label` | constant 0.0->1.0 | test gap | the label of a symmetry of order one is refused | `test_label_audit_of_a_symmetry_of_order_one` |
| `spec.py:290` | `heisenberg_square` | Mult->Div | test gap | the +- terms of the square lattice get the coupling 1/(2J) while the -+ terms keep J/2; the model is not Hermitian and is refused | `test_square_lattice_couplings_scale_with_the_exchange` |
| `spectrum.py:70` | `_sector_blocks` | Gt->GtE | test gap | the tolerance zero ends in a division by zero | `test_sector_blocks_with_zero_tolerance` |
| `su2.py:66` | `su2_structural` | Mult->Div | test gap | the imaginary part of a coupling is converted with the inverse of the factor; imaginary parts that cancel between the xx and the +- couplings no longer do, and an SU(2)-invariant model is not recognised | `test_su2_structural_converts_real_and_imaginary_parts_with_the_same_factor` |
| `su2.py:106` | `allowed_casimir_values` | LtE->Lt | test gap | the value of the fully polarised multiplet is missing from the allowed list, so its label is refused | `test_allowed_casimir_values_end_with_the_fully_polarised_multiplet` |

## What the verdicts change

None of the survivors changes a statement of an evidence run: the records were produced by the unmutated code. The
soundness-relevant survivors are places where the test suite did not pin a value whose change can make a statement
false; each of them now has a test that kills its mutant at the head. No defect of the code was found: each survivor
is a change the suite did not detect, not a fault of the code that ran.
