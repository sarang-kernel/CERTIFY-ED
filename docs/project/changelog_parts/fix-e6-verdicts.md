# Changelog part: fix/e6-verdicts

Entries for the section of the next version in `CHANGELOG.md`, in its bullet style. They are in a code block so that
the house-style check of `docs/project` (no list lines) passes; the bullets are copied as they stand.

```markdown
- `docs/results/E6_verdicts.md` gives a verdict with its reasoning for every E6 survivor that `e6_classify.py` put in
  'needs inspection' (finding RA-25): 15 of the 3.1.0 run, 18 of 3.2.1, 19 of 3.2.3 and 10 of 3.3.0, 62 rows for 54
  distinct sites. A verdict is one of equivalent (no input changes an output), benign (an output changes, but no
  status and no certified number; last-bit differences of a bound that stays valid, caused only by another blocking or
  summation order, count here), test gap (a status or a certified number changes and what the mutant states is shown
  true by an argument in the reading, or it ends in an exception or a refusal) and soundness-relevant (a shown false
  statement, or a certified number neither shown true nor refuted; a wrong FAILED, a wrong 'not consistent' of a
  public check, a CERTIFIED against the documented accuracy target and a false interval in a record's statement text
  count here). Over the 62 rows: equivalent 11, benign 4, test gap 24, soundness-relevant 23; for the cited 3.3.0 run:
  equivalent 2, benign 0, test gap 1, soundness-relevant 7. The 9 rule-classified survivors of 3.3.0 have verdicts in
  a separate table that is not counted (three soundness-relevant); a rule class is not a verdict. The verdicts replace
  the suggested readings of the worksheets where they differ. No defect of the code was found and no statement of an
  evidence run changes: the records were produced by the unmutated code.
- `tests/test_e6_verdicts.py` pins every test gap and soundness-relevant survivor, counted or rule-classified, with
  the input of its reading (for example the two-site chain on which the mutant of `checker.py:403` of 3.2.3 certifies
  a lowest eigenvalue that is not the lowest, the sum on which the mutant of `fp.py:597` of 3.3.0 makes `exact_sum`
  return 1.75 for 1.25, and the imaginary vector of the conjugate sector that the mutant of `exact_sectors.py:349`
  certifies). The S3 memory estimate of 3.1.0, rewritten since, is pinned in its current form.
- `experiments/e6_pin_check.py` checks, by default, 54 mutants in the current code: those of the test gap and
  soundness-relevant survivors and of the benign and rule-classified survivors that have tests (table `PINNED`). Each
  entry names the module, the text of the source line, the operator and the tests that pin it, so a site is found by
  its line rather than by an index that moves when the module changes; a line that is gone is reported as 'site
  moved'. The test files first run on an unmutated copy; a mutant counts as killed only when pytest returns 1 with at
  least one of the entry's named tests among the FAILED tests, and the record `docs/results/e6_pin_check.json` keeps
  each failure's message and the source and test fingerprints of the tree. All 54 mutants are killed. `--set 3.2` runs
  the eight of 3.2.2.
- `make_numbers_apps.py` reads the verdicts of an E6 run without `inspection.json` from its section of
  `docs/results/E6_verdicts.md`, checks the source and tests hashes stated there against the run's `environment.json`
  (a missing hash fails) and the rows against the survivors of `classification.json`, and counts the verdicts (new
  macros `MutVerdictEquivalent`, `MutVerdictBenign`, `MutVerdictTestGap`, `MutVerdictSoundness`). A test gap or
  soundness-relevant row counts in `MutGapsClosed` when the pin-check record shows its mutant killed with one of the
  row's tests failing; `MutGapsClosedStamped` is written only when the pin-check record was made on a clean tree with
  the same source and tests hashes as the tree the script runs in, otherwise it is pending.
```
