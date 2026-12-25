# RESULT: the 3.5.0 evidence run (results/run_full_20261224) and its comparison with 3.4.1

Date: 24 and 25 December 2026. Machine: the shared Linux host of the 3.3.0, 3.4.0 and 3.4.1 runs (cores 192 to 207 of 208, one BLAS thread per
experiment; load average 167 at the start). Stack: that of the 3.4.1 run (Python 3.11.16, NumPy 2.4.4, SciPy 1.17.1, python-flint 0.9.0 / FLINT 3.6.0,
QuSpin 1.0.1). Command: `python run.py --full --with-mutation --jobs 4 --out results/run_full_20261224` from a clean clone at commit
`422b0eed875c3faf2dca81cc499d16d5c7681462`; computational source `de04d4e137bbbaf8` at every step, tests fingerprint `c5a405534498b307`, no uncommitted change.
Before the driver, the tests of the status records (with the git history required), of the derivation documents and of the figures passed in the
clone. The run took 47,706 s by the manifest, and `git status` showed no change to a tracked file afterwards. The probe of the floating-point environment
holds with all 11 checks. The release differs from this source in one function of `certify_ed/`, `checker.residual_inf_norm_upper`, which no
certificate and no experiment calls (see the changelog).

The public copy of the run directory is `run_full_20261224_public.tgz`, an asset of the release, SHA-256
`569abcd68e24d06085d29a23d27a1fe6b963bd0663328e2fe61f2438292f8a22`. In it the user-specific path components of the logs are replaced
(`PATHS_REPLACED.txt`).

## Steps

| step | status | seconds | records |
|---|---|---|---|
| tests | ok | 885.6 | 2946 passed, 77 skipped, 39 warnings in 880.27s (0:14:40) |
| E0 | ok | 3145.1 | e0_verifier_validation_20261224_171309 |
| E10 | ok | 3169.8 | e10_aklt_20261224_171309 |
| E11 | ok | 4101.5 | e11_matrixfree_solver_20261224_171309 |
| E12 | ok | 1009.3 | e12_practices_20261224_180559 |
| E9 | ok | 1606.4 | e9_pyrochlore_20261224_180534 |
| E1 | ok | 22.5 | e1_failure_matrix_20261224_183221 |
| E3 | ok | 111.5 | e3_tightness_20261224_183243 |
| E7 | ok | 1042.1 | e7_exact_benchmarks_20261224_182130 |
| E4 | ok | 1125.4 | e4_workflows_W1W2W3W4_20261224_182249 |
| E5 | ok | 20131.6 | e5_arpack_multiplet_20261224_171310 |
| E2 | ok | 10650.7 | e2_cost_20261224_224840 |
| E6 | ok | 15861.6 | e6_mutation_20261225_014611 |
| E8 | ok | 164.8 | e8_symveig_comparison_20261225_061036 |
| make_numbers.py | ok | | 52 of 52 checks pass |
| make_numbers_apps.py | ok | | 62 of 62 checks pass |

## Comparison with the 3.4.1 run (results/run_full_20261216, same host and stack)

`python experiments/compare_runs.py <3.4.1 run> results/run_full_20261224 <csv>`, 6,775 leaves. Version 3.5.0 changes bounds, texts and
three experiments, so the runs are not expected to agree in every leaf.

| experiment | same | float-differs | stack-dependent | fp-statistic | text-numbers | sample-dependent | explained | timing | missing | MISMATCH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 71 | 0 | 0 | 4 | 0 | 0 | 0 | 4 | 441 | 3 |
| E1 | 132 | 1 | 0 | 0 | 0 | 0 | 0 | 30 | 0 | 1 |
| E2 | 258 | 0 | 15 | 0 | 13 | 0 | 12 | 107 | 102 | 6 |
| E3 | 189 | 18 | 23 | 0 | 1 | 0 | 0 | 13 | 29 | 4 |
| E4 | 175 | 8 | 4 | 1 | 5 | 0 | 0 | 17 | 8 | 1 |
| E5 | 336 | 0 | 0 | 0 | 0 | 50 | 0 | 2 | 0 | 0 |
| E6 | 69 | 0 | 0 | 0 | 0 | 386 | 15 | 2 | 2354 | 2 |
| E7 | 336 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| E8 | 210 | 0 | 23 | 11 | 0 | 0 | 0 | 35 | 0 | 0 |
| E9 | 893 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| E10 | 333 | 0 | 0 | 0 | 0 | 0 | 0 | 11 | 0 | 0 |

E11 and E12 are new. Outside E6 the 178 status leaves that both runs contain are all the same, and every leaf of E7, E9 and E10 other than the times is the
same bit for bit. The other differences:

- E0: the references are now counts in ball arithmetic, which exist for every matrix, so 300 matrices and 7758 pairs count instead of 273 and 6391 (3 MISMATCH), and the 42 counts on
  many-body blocks are new (missing in 3.4.1). No violation in either run.
- E1 (1 MISMATCH): the reason of F8 names the residual norm, 4.20e-04, where it named the radius; FAILED in both runs.
- E2 (6 MISMATCH, 12 explained): the summaries of S8 and S3 name the memory in use at the points that the memory gate refuses, and some summaries round
  the end of the certified window to another last digit, because the radii are smaller. The certifier limit is 7200 s instead of 900 s, so the J1-J2 square, which had reached the limit, has a complete
  certificate; the diagonalization by LAPACK and the point with 64 GiB are new (missing).
- E3 (4 MISMATCH): the lower ends of the Kato-Temple intervals at the two loosest tolerances. The separator is now the bound that S3 certifies instead of a computed eigenvalue,
  and the intervals are wider by 6e-4 and 6e-9. The radius of part (d) is 2.2e-12 instead of 1.2e-10 (Theorem 8).
- E4 (1 MISMATCH): the summary of S1 for the matrix-free producer names the operator that the bounds use. The radii of W1 and of the chains of W4 are smaller by factors of 70 to
  280 (Theorem 8), and the record of S4 has the fields of the present Theorem 6 (missing).
- E5 (sample-dependent): the times, and the number of shifts of the narrower claims (4 instead of 3).
- E6: 400 mutants of other code; see below.
- E8: the widths of twelve configurations are smaller, by up to a quarter, with the sharper radius of Theorem 2; completeness, counted claims and every value of symveig are the same.

## E6

E6 drew 400 mutants of 4713 sites in 17 modules: 275 killed, 125 survived, no time-out, score 0.6875. The score of the 3.4.1 run is 0.796875 on 64 mutants of
15 modules; the 95 % intervals are 0.64 to 0.73 and 0.68 to 0.88. Every survivor was read (`E6_verdicts.md`): 32 are equivalent, 42 benign, 31 test
gaps and 20 soundness-relevant. The 51 of the last two classes are killed by the tests of `tests/test_e6_verdicts_350.py`, added after the run with
`certify_ed/` unchanged; `e6_pin_check.json` holds the check of 105 pinned mutants, all killed. No reading found a fault of the code that ran.
