# Changelog part: fix/integration-nits

Entries for the section of the next version in `CHANGELOG.md`, in its bullet style. They are in a code block so that
the house-style check of `docs/project` (no list lines) passes; the bullets are copied as they stand.

```markdown
- `certify-ed reproduce` in its quick mode (`python run.py` without `--full`) no longer reports a correct run as
  FAILED: `make_numbers_apps.py` reads the mode from the run's `manifest.json`, leaves the steps of the full mode
  (E2, E4, E5, skipped with the reason "full mode only") out of the manifest checks, and skips the statements about
  the largest class of the E9 landscape, which the quick mode does not compute (its macros go to
  `numbers_todo.tex`). A full run is checked as before. Found in a dry run of the 3.4.0 evidence job at c2af9f1 on
  the reference stack (tests 2673 passed, 77 skipped; the three failed checks were these).
- The record of the Lean second checks of 3.4.0 (`lean/results/records_3_4.json`) gives the git tree ids of
  `lean/CertifyCore`, `lean/CertifyMathlib` and `lean/CertifyApps` on the tree the replays ran on (947047b, a merge
  that is not in the history); they equal those of the build commit d00921f, the report row names the tree, and a
  test compares the recorded ids with the build commit's (reviewers A, B and C, round 19e).
- Test and wording corrections: the fake threadpoolctl module of the D-04 test is removed from `sys.modules` after
  the test; the not-Hermitian test pins the two named basis states (62 and 59 in the spec encoding); the memory
  limits of the Linux baseline run are given for both baselines (185 to 356 MB, 164 to 320 MB against the Windows
  baseline) in `docs/results/RESULT_perf_baseline_3.4.md`.
```
