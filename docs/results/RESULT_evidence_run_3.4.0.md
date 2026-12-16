# RESULT: the 3.4.0 evidence run (results/run_full_20261215) and its comparison with 3.3.0

Date: 2026-12-15. Machine: the shared Linux host of the 3.3.0 run (16 pinned cores of 208, cores 192 to 207, nice 10,
one BLAS thread per experiment; load average 89 at the start; these figures, the state of git after the run and the
run of `verify_C-07b.py` are in the job's logs and script, `docs/results/run_full_20261215_joblogs.txt`, not in the
run archive). Stack: Python 3.11.16 with NumPy 2.4.4, SciPy 1.17.1, python-flint 0.9.0 / FLINT 3.6.0, QuSpin 1.0.1,
h5py 3.16.0, mpmath 1.4.1, threadpoolctl 3.8.0 and matplotlib 3.11.2 (the stack of the 3.3.0 run except matplotlib,
3.10.9 there). Command: `python run.py --full --with-mutation --jobs 4 --out results/run_full_20261215` from a clean
clone of tag `v3.4.0` = 76dbe64 (detached); computational source `96b5fcbce3f36ee2` at every step (`source_dirty =
False`), tests fingerprint `63996d2b9d90f959`. The run went from 19:22:09 to 23:25:42 UTC by the manifest (14 613 s;
the job log gives driver exit status 1 after 14 614 s); `git status` showed no change afterwards. Floating-point
standard-model probe: holds. `python docs/proofs/verify_C-07b.py` (its defaults, `--cases 60 --seed 20261124`) was run
at the tag after the driver: 1698 random and 1414 adversarial cases, no violation (103 s); the stored record of the
document was made with another seed (20261208) and has other counts.

The run is not a complete evidence run of 3.4.0 (D-44): E6 aborted before its first mutant, and the numbers step
failed with it. Version 3.4.1 repairs the cause (CHANGELOG [3.4.1]); the evidence run of 3.4 is to be made from its
tag.

## Steps

| step | status | seconds | records |
|---|---|---|---|
| tests | ok | 581.0 | 2793 passed, 77 skipped, 37 warnings in 576.95s (0:09:36) |
| E7 | ok | 561.4 | e7_exact_benchmarks_20261215_193152 |
| E9 | ok | 872.3 | e9_pyrochlore_20261215_193152 |
| E0 | ok | 240.1 | e0_verifier_validation_20261215_194624 |
| E1 | ok | 14.5 | e1_failure_matrix_20261215_195025 |
| E3 | ok | 62.6 | e3_tightness_20261215_195039 |
| E4 | ok | 739.1 | e4_workflows_W1W2W3W4_20261215_194114 |
| E10 | ok | 2226.0 | e10_aklt_20261215_193152 |
| E5 | ok | 12407.2 | e5_arpack_multiplet_20261215_193153 |
| E2 | ok | 1390.2 | e2_cost_20261215_225839 |
| E6 | failed | 97.0 | e6_mutation_20261215_232149: the baseline failed in the copy, no mutant was run |
| E8 | ok | 131.2 | e8_symveig_comparison_20261215_232326 |
| make_numbers_apps.py | failed | | KeyError 'summary': the E6 record of an aborted step has no summary |
| make_numbers.py | ok | | 44/44 checks pass |

## Comparison with the 3.3.0 run (results/run_full_20261128, same host and stack)

`python experiments/compare_runs.py <3.3.0 run> results/run_full_20261215 <csv>` at the tag, 3878 leaves. Leaves per
class:

| experiment | same | float-differs | stack-dependent | text-numbers | sample-dependent | explained | timing | missing | MISMATCH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 80 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| E1 | 132 | 1 | 0 | 1 | 0 | 0 | 30 | 0 | 0 |
| E2 | 316 | 0 | 0 | 0 | 0 | 4 | 110 | 0 | 4 |
| E3 | 212 | 18 | 9 | 0 | 0 | 0 | 13 | 0 | 0 |
| E4 | 185 | 8 | 0 | 0 | 0 | 0 | 17 | 7 | 1 |
| E5 | 350 | 0 | 0 | 0 | 36 | 0 | 2 | 0 | 0 |
| E6 | 9 | 0 | 0 | 0 | 0 | 8 | 2 | 454 | 2 |
| E7 | 336 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| E8 | 244 | 0 | 0 | 0 | 0 | 0 | 35 | 0 | 0 |
| E9 | 893 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| E10 | 333 | 0 | 0 | 0 | 0 | 0 | 11 | 0 | 0 |

The classes fp-statistic and extended are empty and left out. Outside E6, every status leaf of the two runs is the
same (183 leaves), and so are the headline numbers: E7 the four ground energies and their exact radii, E9 the
certified S = 1/2 bound −0.5501582988212038 and the S = 1 all-singlet upper bound −1.6380246425131773 (bit-identical),
E10 the pivot counts, η and β of the six lattices and the square-octagon combination 0.8481546964, E8 completeness and
the counted claims of the 17 models. In E3 the radius and the Kato–Temple interval contain the exact value in 9 of 9
cases in both runs; every lower Kato–Temple end is lower and every upper end higher in 3.4.0, by at most 7.2e-16
relative, and the half-widths grow by at most 3.1e-15 absolute. This is the change of 3.4.0 by which the corners of
`enclosure.rayleigh_interval` step outward by 8u instead of 4u (CHANGELOG [3.4.0], for Lemma 3 of
`E-05_variational.md`); the two runs share the stack. The float-differs leaf of E1 is the bound of F12
(8.953331269391889e-13 in 3.3.0, 8.953331269391894e-13 in 3.4.0, the last digits). The 36 sample-dependent leaves of
E5 are the times of the twelve rows.

The text-numbers leaf of E1 is the radius printed in the reason of F8 at P3: 1.09e-04 in 3.3.0 against 8.21e-05 in
3.4.0, FAILED in both runs (the statement: the radius exceeds the claimed accuracy 1e-10). It follows the `eigsh`
result that F8 certifies, which varies between processes, and no change of the version is needed to explain it. F8
certifies the result of `scipy.sparse.linalg.eigsh` with `tol=1e-4` from a fixed start vector, and that result is not
reproducible from one process to the next at fixed code: on the Windows workstation (NumPy 2.4.4 and SciPy 1.17.1 with
OpenBLAS limited to one thread), the matrix built as E1 builds it has the same bytes at 3.3.0 and 3.4.0 (SHA-256 of the
dense array beginning 232673d3663629f8), three runs of the same call at 3.3.0 gave fourth eigenvalues
−4.56937441080217, −4.569374410804698 and −4.569374348894383, and a full E1 run there gave the F8 radius 1.28e-04 at
3.3.0 and 2.13e-04 at 3.4.0. The radius of an under-converged claim follows where the iteration stopped;
`compare_runs.py` does not yet class this leaf as sample-dependent (open item).

The MISMATCH and missing leaves:

- E2 (4 MISMATCH, 4 explained): the summaries of S8 and S3 for the three rows whose sparse LU the memory gate refuses
  name the memory in use under the cap (282 MB against 284 MB, 793 against 795, 430 against 431); the estimates
  (18 714, 8 167 and 100 733 MB against the cap of 4 608 MB) and the statuses are the same. The script explains the S3
  summaries and not the S8 summaries, which carry the same text (open item: extend its rule to S8).
- E4 (1 MISMATCH, 7 missing): changes of 3.4.0 documented in its CHANGELOG. The S4 cluster record of W2 holds ε and J
  rounded outward (`eigenvalue_bound`, `eigenvalue_enclosure`) and the record of the quantum number (`S_hermitian`,
  `S_norm_bound`, `S_inf_norm_bound`, `S_norm_given`); these seven leaves are new in 3.4.0, and the bound of that
  quantum number is 1.7642776128940894e-11 in 3.3.0 and 1.7640820086435742e-11 in 3.4.0 (the rounding term of 3.4.0;
  a float-differs leaf, the label is the same). The statement text of the Davis–Kahan record names the spectral-norm
  form of Lemma 1′ of E-07 with the model shift instead of the Frobenius form (E-07,
  `davis_kahan.sin_theta_davis_kahan`); the bound differs in the last digit (5.402655739674766e-13 and
  5.402655739674767e-13), as do the other six float-differs leaves of E4 (the bounds of two observables, of the
  projector and of sin Θ, and the residual term and w′ of the Davis–Kahan record).
- E6 (2 MISMATCH, 454 missing, 8 explained): `baseline.status` is `killed` (3.3.0: `survived`), so no mutant was run;
  of the missing leaves, 448 (the mutants) and 5 (the summary) are missing in 3.4.0 and one (`_aborted`) is new in
  3.4.0; `copy.files` is 1807 (3.3.0: 1534), the tracked files of the tag; the eight explained leaves are the counts of
  mutation sites per module, which belong to the code.

## E6: the baseline failed in the copy

E6 copies the tracked files (`git ls-files`) into a directory next to the repository and requires the unmutated suite
to pass there (`pytest -x`). The baseline ended after 95 s with a failed test; the 3.4.0 record does not name it. A
copy of the tracked files of the tag made in the same way on the same host (in the run's temporary directory) stops
with `-x` after 96 s at the first test of the list below, 387 tests having passed; the whole suite without `-x` gives
9 failed, 2778 passed, 83 skipped. The nine tests need a git checkout, which the copy is not:

- eight tests of `tests/test_d62_records.py` (`test_the_phrase_of_d62_stands_only_in_status_lines_that_pass_the_check`,
  `test_each_document_of_the_track_states_its_d62_form`, `test_the_gate_reads_the_result_of_the_record`,
  `test_the_gate_compares_the_verdict_and_the_re_derivations_with_the_row`,
  `test_the_gate_ties_the_record_to_the_content_and_the_mapped_functions`,
  `test_the_full_status_line_needs_a_listed_round_with_three_approvals_covering_the_document`,
  `test_the_rests_on_field_is_checked`, `test_the_rests_on_field_sees_statements_cited_by_label`), which read the
  commits named in the Status lines of the derivation documents;
- `tests/test_envcapture.py::test_certificate_carries_capture_and_package_hash`, which expects the package hash of a
  checkout, while a copy without git and without an installed distribution has none (kind None).

Both test files are new in 3.4.0; in the 3.3.0 run the baseline passed in a copy made the same way. The test step of
the driver, which runs in the clone, passed (2793 passed). The rehearsal of this run on 12 December, at a development
commit, aborted in E6 in the same way; that abort was taken for one of the failures expected at that commit and was
not traced, so the release went ahead without the cause being known.

## Consequences: 3.4.1

`fix/3.4.1` (from main at `v3.4.0`, CHANGELOG [3.4.1]) skips the eight tests unless the repository is the top level of
a git checkout with its full history (with `CERTIFY_ED_REQUIRE_HISTORY=1`, set in CI, they run and fail instead), lets
the envcapture test accept the empty package hash of a copy without git, makes `make_numbers_apps.py` report an E6
record without a summary as a failed check, and makes E6 record and name the first failing test of a failed baseline.
The release checklist gains a step that runs the suite in a copy without git before the tag. `certify_ed/` is
unchanged apart from the version string, so no statement of E0 to E5 and E7 to E10 depends on the version difference;
the 3.4.1 run repeats every step from its tag (D-44).

## Status

What the 3.4.0 run shows: at the computational source of the tag, every step except E6 is ok, and no status of E0 to
E5 and E7 to E10 differs from the 3.3.0 run on the same host and stack; the differences are the documented changes of
3.4.0, the memory in use printed in three summaries, last digits of bounds in E1, E3 and E4, and the radius of F8 in
E1, which follows an eigsh result that varies between processes. What it does not show: the mutation score of 3.4.0,
and the numbers of `make_numbers_apps.py`.
