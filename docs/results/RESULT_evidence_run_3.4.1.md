# RESULT: the 3.4.1 evidence run (results/run_full_20261216) and its comparison with 3.4.0 and 3.3.0

Date: 2026-12-16. Machine: the shared Linux host of the 3.3.0 and 3.4.0 runs (16 pinned cores of 208, cores 192 to 207,
nice 10, one BLAS thread per experiment; load average 87.7 at the start; these figures, the history gate, the state of
git after the run and the run of `verify_C-07b.py` are in the job's logs and script,
`docs/results/run_full_20261216_joblogs.txt`, not in the run archive). Stack: that of the 3.4.0 run (Python 3.11.16 with
NumPy 2.4.4, SciPy 1.17.1, python-flint 0.9.0 / FLINT 3.6.0, QuSpin 1.0.1, h5py 3.16.0, mpmath 1.4.1, threadpoolctl
3.8.0 and matplotlib 3.11.2): `certify-ed env --check` of the environment record of the 3.4.0 run, in the run's
environment with its thread settings, names only the version and the package hash of the certifying code (3.4.0 ->
3.4.1, `96b5fcbce3f36ee2` -> `c22105411c89cfb0`), and of the record of this run, the same environment. Command: `python
run.py --full --with-mutation --jobs 4 --out results/run_full_20261216` from a clean clone of tag `v3.4.1` = eab8969
(detached); computational source `c22105411c89cfb0` at every step (`source_dirty = False`), tests fingerprint
`798a7706f947992b`. Before the driver, `tests/test_d62_records.py` ran in the clone with `CERTIFY_ED_REQUIRE_HISTORY=1`
(19 passed; the release checklist's history gate). The run went from 07:51:33 to 12:52:54 UTC by the manifest (18 081 s,
driver exit status 0); `git status` showed no change afterwards. Floating-point standard-model probe: holds. `python
docs/proofs/verify_C-07b.py` (its defaults, `--cases 60 --seed 20261124`) was run at the tag after the driver: 1698
random and 1414 adversarial cases, no violation (107 s), the counts of the 3.4.0 run.

This is the evidence run of 3.4 (D-44): every step is ok, and the numbers steps pass their checks.

## Steps

| step | status | seconds | records |
|---|---|---|---|
| tests | ok | 604.3 | 2794 passed, 77 skipped, 37 warnings in 600.72s (0:10:00) |
| E7 | ok | 569.7 | e7_exact_benchmarks_20261216_080140 |
| E9 | ok | 985.0 | e9_pyrochlore_20261216_080140 |
| E0 | ok | 246.4 | e0_verifier_validation_20261216_081805 |
| E1 | ok | 15.2 | e1_failure_matrix_20261216_082212 |
| E4 | ok | 740.6 | e4_workflows_W1W2W3W4_20261216_081110 |
| E3 | ok | 66.2 | e3_tightness_20261216_082227 |
| E10 | ok | 2349.5 | e10_aklt_20261216_080140 |
| E5 | ok | 12449.6 | e5_arpack_multiplet_20261216_080141 |
| E2 | ok | 1403.5 | e2_cost_20261216_112910 |
| E6 | ok | 3474.9 | e6_mutation_20261216_115233: 64 mutants, 63 killed, 1 survived |
| E8 | ok | 140.7 | e8_symveig_comparison_20261216_125029 |
| make_numbers_apps.py | ok | | 62/62 checks pass |
| make_numbers.py | ok | | 44/44 checks pass |

The test step has one passed test more than the 3.4.0 run (2793 passed, 77 skipped) and the same number of skips.

## Comparison with the 3.4.0 run (results/run_full_20261215, same host and stack)

`python experiments/compare_runs.py <3.4.0 run> results/run_full_20261216 <csv>` at the tag, 3878 leaves. Leaves per
class:

| experiment | same | text-numbers | sample-dependent | explained | timing | missing | MISMATCH |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 80 | 0 | 0 | 0 | 4 | 0 | 0 |
| E1 | 133 | 1 | 0 | 0 | 30 | 0 | 0 |
| E2 | 315 | 0 | 0 | 4 | 111 | 0 | 4 |
| E3 | 239 | 0 | 0 | 0 | 13 | 0 | 0 |
| E4 | 201 | 0 | 0 | 0 | 17 | 0 | 0 |
| E5 | 350 | 0 | 36 | 0 | 2 | 0 | 0 |
| E6 | 17 | 0 | 0 | 0 | 2 | 454 | 2 |
| E7 | 336 | 0 | 0 | 0 | 9 | 0 | 0 |
| E8 | 244 | 0 | 0 | 0 | 35 | 0 | 0 |
| E9 | 893 | 0 | 0 | 0 | 2 | 0 | 0 |
| E10 | 333 | 0 | 0 | 0 | 11 | 0 | 0 |

The classes float-differs, stack-dependent, fp-statistic and extended are empty and left out. `certify_ed/` of 3.4.1
differs from that of 3.4.0 only in its version string, and outside E6 the two runs agree: every status leaf is the same
(183 leaves), and every leaf of E0, E3, E4, E7, E8, E9 and E10 other than the times is the same, bit for bit. The
headline numbers are therefore those of the 3.4.0 and 3.3.0 runs: E7 the four ground energies and their exact radii, E9
the certified S = 1/2 bound −0.5501582988212038 and the S = 1 all-singlet upper bound −1.6380246425131773, E10 the pivot
counts, η and β of the six lattices and the square-octagon combination 0.8481546964, E8 completeness and the counted
claims of the 17 models. The remaining differences:

- E1 (1 text-numbers): the radius printed in the reason of F8 at P3, 8.21e-05 in 3.4.0 and 7.39e-05 in 3.4.1, FAILED in
  both runs. It follows the `eigsh` result (`tol=1e-4`) that F8 certifies, which varies from one process to the next at
  fixed code (`RESULT_evidence_run_3.4.0.md`); with the same code in both runs, this run confirms that reading.
  `compare_runs.py` does not yet class this leaf as sample-dependent (open item).
- E2 (4 MISMATCH, 4 explained): the summaries of S8 and S3 for the three rows whose sparse LU the memory gate refuses
  name the memory in use under the cap (284 MB against 283, 795 against 794, 431 against 430); the estimates and the
  statuses are the same. The script explains the S3 summaries and not the S8 summaries, which carry the same text (open
  item).
- E5 (36 sample-dependent): the times of the twelve rows.
- E6 (2 MISMATCH, 454 missing): E6 of 3.4.0 aborted before its first mutant (`baseline.status` `killed` there,
  `survived` here), so its mutants and summary are missing; `copy.files` is 1807 against 1809, the tracked files of the
  two tags. E6 is compared with the 3.3.0 run below.

## E6 and the comparison with the 3.3.0 run (results/run_full_20261128)

E6 copied the 1809 tracked files of the tag into a directory without git, and the unmutated suite passed there (494 s);
the release of 3.4.1 repaired the abort of 3.4.0 in this way. Of 4314 mutation sites in 15 modules it sampled 64
mutants: 63 killed, no timeout, 1 survived (score 0.984375).

That score overstates the suite. For 26 of the 63 kills the first failing test was
`tests/test_e6_pin_table.py::test_every_pinned_site_resolves_on_this_tree`, which checks that the sites named in the pin
table of `experiments/e6_pin_check.py` are found in the source text. E6 writes a mutant back with `ast.unparse`, which
reformats the whole module, so that check fails for every mutant of a module with a pinned site, whatever the mutation
does. The test file is new in 3.4.0, so no earlier E6 run counted such kills. The 26 mutants were run again the same
day, each in a copy of the tracked files of the tag with that file left out (`pytest -x`, the timeout rule of E6, the
unmutated suite passing first in 511 s; record `docs/results/e6_recheck_pin_20261216.json`): 14 were killed by another
test and 12 survived. With the text check left out the score of the run is 51 of 64 (0.796875), with 13 survivors.
`experiments/e6_mutation.py` now leaves that file out of every test run, and its baseline runs on the target modules
written through `ast.unparse`, as a mutant's module is written, so that a test that depends on the formatting of the
source aborts the baseline instead of killing mutants (after the tag; CHANGELOG [Unreleased]). The re-run can be
repeated with `experiments/e6_recheck_first_failure.py`: run again on the checkout of the tag, it gave the same status
for all 26 mutants and named the test that kills `fp.py:111` (constant 4->5 in `gamma_dot`), for which the first re-run
named none:
`tests/test_proofs_props.py::test_the_label_verify_scripts_pass_at_reduced_size[verify_s4_quantum-numbers-4000]`. E6
with no mutant at 264c516 of this branch, whose baseline runs on the target modules written through `ast.unparse`,
passed its baseline in 508 s, so at that commit no other test of the suite depends on the formatting of the 15 target
modules. The numbers step of the run read the recorded score: its outputs `paper/numbers_apps.tex` and
`paper/tables/apps_e6.tex` in the run directory carry 0.98 with 63 killed and 1 survived, and its E6 checks (among the
62 of 62) did not see the 12 survivors; the paper takes 51 of 64 and the 13 survivors from the re-run record.

The survivor of the run, `sectors.py:175` (`lift_radius`, Add->Sub, site 124), is classed by the rules of
`e6_classify.py` as 'rounding allowance in a worst-case bound', so no survivor awaits a verdict for
`make_numbers_apps.py`. Read by hand it is soundness-relevant: the mutant bounds the stretch of the sector residual by
sqrt(1 - iso) in place of sqrt(1 + iso), and the lifted radius falls below the true one by a relative amount up to about
the isometry defect (at most 1e-10 for an audit that passes), below the resolution of the value tests. Its verdict and
reading are in `docs/results/E6_verdicts.md`, and
`test_lift_radius_covers_a_residual_that_the_isometry_defect_stretches` (after the tag, `certify_ed/` unchanged) kills
the mutant. The 12 survivors of the re-run have not been read and have no verdict (open item): `checker.py:398` drop
USub, `checker.py:590` constant 0->1, `certify.py:1777` constant 1->2, `certify.py:2299` IsNot->Is, `certify.py:2319`
IsNot->Is, `compose.py:169` Pow->Mult, `fp.py:436` Mult->Div, `fp.py:437` Add->Sub, `fp.py:516` constant 1->2,
`fp.py:579` Add->Sub, `fp.py:598` Or->And and `spectrum.py:70` constant 0->1 (lines of the tag). From their source lines
some of them may be soundness-relevant (reviewer B, F25b-B-2): `fp.py:436` and `fp.py:437` make the additive underflow
term of `residual_additive_term` smaller, the shape of `fp.py:329` of the 3.3.0 run, which was soundness-relevant;
`fp.py:579` narrows a chunk of the scan for underflow in `tiny_nonzero`; `checker.py:398` and `checker.py:590` are in
the exact checker. Until they are read, 51 of 64 is a count of kills, and nothing is stated about the effect of the 13.

`compare_runs.py <3.3.0 run> results/run_full_20261216`, 3877 leaves: outside E6 the counts per class are those of the
comparison of the 3.4.0 run with 3.3.0 (`RESULT_evidence_run_3.4.0.md`: the documented changes of 3.4.0 in E1, E3 and
E4, the radius of F8, 1.09e-04 in 3.3.0, and the times of E5), except in E2, where one of the three rows now names the
same memory in use as in 3.3.0 (430 MB), leaving 3 MISMATCH and 3 explained (282 against 283 and 793 against 794 MB);
every status leaf outside E6 is the same (183 leaves). In E6, 62 leaves are the same, 398 sample-dependent (the mutants
sampled from another set of sites), 11 explained (the counts of sites per module and the killed, survived and score of
the summary, which belong to the code: 45 killed and 19 survived, score 0.703125, in 3.3.0) and 1 MISMATCH
(`copy.files`, 1534 in 3.3.0, 1809 in 3.4.1, the tracked files of the two tags). The two scores do not measure the same
thing: the sampled sites differ, the 3.4.1 score counts the text check, and the pinning tests added since 3.3.0
(`E6_verdicts.md`, `e6_pin_check.json`) kill mutants at the sites the earlier runs left alive.

## The benchmark page

`docs/results/BENCHMARKS.md` (G-10) was regenerated for 3.4.1 on the same host with the stack of this run, with
`--arb-eig-max-dim 256` as on 8 December and its record `docs/results/g10_benchmarks_20261216.json`. It ran from 11:11
to 11:17 UTC on cores 176 to 191, disjoint from the 16 cores of the run (E5 was running), with the BLAS thread count
left at its default; its times are for orientation, as the page says.

## Status

What the 3.4.1 run shows: at the computational source of the tag, every step is ok, the numbers steps pass 44/44 and
62/62 checks, no status of E0 to E5 and E7 to E10 differs from the 3.4.0 and 3.3.0 runs on the same host and stack, and
E6 runs to its end: 63 of 64 mutants killed as recorded, 51 of 64 when the check of the pin table's source text is left
out. What it does not show: verdicts for the 12 survivors that the text check hid. The run archive that goes with the
release assets is a copy of the run directory in which the user-specific path components of the logs are replaced
(`PATHS_REPLACED.txt` in it; the records do not hash the logs): `run_full_20261216_public.tgz`, SHA-256
0461e67be363b050250007256961475f29ca9c17882c189ee8ecc4cb315845bd. The Zenodo record of 3.4.1 (10.5281/zenodo.25282937,
concept DOI 10.5281/zenodo.20066565, version 3.4.1) holds the source archive of the tag: Zenodo made it from the GitHub
release of the tag, published before the run began, so it cannot hold the run archive. The run archive is to be attached
to the GitHub release of 3.4.1 by the maintainer, with the distributions. It has no signature. Section 6 of the release
checklist lists the distributions and the run directory for Zenodo as well; the integration with GitHub archives the
source of the tag only, so the Zenodo record holds neither (reviewer C, F25b-C-4).
