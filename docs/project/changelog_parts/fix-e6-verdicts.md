# Changelog part: fix/e6-verdicts

Entries for the section of the next version in `CHANGELOG.md`, in its bullet style. They are in a code block so that
the house-style check of `docs/project` (no list lines) passes; the bullets are copied as they stand.

```markdown
- `docs/results/E6_verdicts.md` gives a verdict with its reasoning for every E6 survivor that `e6_classify.py` put in
  'needs inspection' (finding RA-25): 15 of the 3.1.0 run, 18 of 3.2.1, 19 of 3.2.3 and 10 of 3.3.0, 62 rows for 54
  distinct sites. A verdict is one of equivalent (no input changes an output), benign (an output changes, but no
  status and no certified number), test gap (a status or a certified number changes and stays true) and
  soundness-relevant (an input on which the mutant states something false, given in the reading). Over the 62 rows:
  equivalent 11, benign 7, test gap 27, soundness-relevant 17. The 9 rule-classified survivors of 3.3.0 have
  verdicts in a separate table that is not counted. The verdicts replace the suggested readings of the worksheets
  where they differ (`construct.py:220` of 3.2.1 is soundness-relevant, not equivalent). No defect of the code was
  found and no statement of an evidence run changes: the records were produced by the unmutated code.
- `tests/test_e6_verdicts.py` pins every test gap and soundness-relevant survivor whose site exists at the head, with
  the input of its reading (for example the two-site chain on which the mutant of `checker.py:403` of 3.2.3 certifies
  a lowest eigenvalue that is not the lowest, and the complex four-site ring on which that of `exact_sectors.py:141`
  of 3.1.0 does). The S3 memory estimate of 3.1.0, rewritten since, is pinned in its current form.
- `experiments/e6_pin_check.py` checks, by default, 48 mutants at their sites in the current code: those of the test
  gap and soundness-relevant survivors (38, at 37 sites), of four benign survivors that have tests and of six
  rule-classified ones (table `PINNED`, with the test files that pin each and the runs and lines of its survivors);
  `--set 3.2` runs the eight of 3.2.2. Its record `docs/results/e6_pin_check.json` carries the source and test
  fingerprints of the tree. All 48 mutants fail their tests.
- `make_numbers_apps.py` reads the verdicts of an E6 run without `inspection.json` from its section of
  `docs/results/E6_verdicts.md`, checks the source and tests hashes stated there against the run's
  `environment.json` and the rows against the survivors of `classification.json`, and counts the verdicts (new macros
  `MutVerdictEquivalent`, `MutVerdictBenign`, `MutVerdictTestGap`, `MutVerdictSoundness`). A test gap or
  soundness-relevant row counts in `MutGapsClosed` when the pin-check record shows its mutant killed, and
  `MutGapsClosedStamped` is emitted when the pin-check record carries its provenance.
```
