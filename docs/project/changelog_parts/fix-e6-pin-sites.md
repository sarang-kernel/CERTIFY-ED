# Changelog part: fix/e6-pin-sites

Entries for the section of the next version in `CHANGELOG.md`, in its bullet style. They are in a code block so that
the house-style check of `docs/project` (no list lines) passes; the bullets are copied as they stand.

```markdown
- `experiments/e6_pin_check.py`: the two pins of the 3.2.3 label survivors in `eigenspace.py` (lines 168 and 169 of
  3.2.3, Div->Mult in the lattice rounding and constant 2->3 in half the spacing) named source lines that the move of
  the label decision into `_label_decision` (`fix/numerics-3.4`) removed, so the check reported them as "site moved" and
  did not run them. They now name the same mutations in `_label_decision` (`labels = [round(x / L) * L for x in e]` and
  `half = L / 2`), and the tests that pinned them kill them there. A new test, `tests/test_e6_pin_table.py`, requires
  every entry of the pin table to resolve to a site of the tree, every test it names to be a module-level function of
  its file, and every pinned line to occur once in its module (a copy inserted before it would move the n-th site), so a
  moved site now fails the suite. Found in a trial of the pin check on a preview of 3.4.0 (52 of 54 killed, 2 "site
  moved"). Five mutants of the new `_label_decision` survive the label tests in a reviewer's probe (a bound or lattice
  of exactly 0, one allowed value, the wording of a reason); they are new sites, not 3.2.3 survivors, and are left to
  the E6 run of 3.4.0.
```
