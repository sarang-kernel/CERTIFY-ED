# The combined paper

This folder holds the LaTeX source of the combined paper on CERTIFY-ED (`certify_ed_paper.tex`), its bibliography
(`certify_ed_refs.bib`), the numbers it reads (`numbers_run.tex`, `numbers_manual.tex`, `numbers_hand.tex`), the scripts
that write the run-dependent numbers (`make_paper_numbers.py`, `regenerate_numbers.py`), the list of those numbers
(`NUMBERS.md`), the two figures that are not in `docs/figures/` (`m6_spectral_bounds.png`, the Heisenberg ring of 25
November 2026, and `m6_square_lattice.png`, the J1-J2 model on the 4 x 4 torus at J2 = 0.5 of 26 November 2026, both
drawn from the records of the M5 and M6 experiments in `docs/results/RESULT_m6_spectral_bounds.md`) and the compiled
PDF.

Every number in the text is copied from a record of this repository or of the cited evidence run, which the text names
where the number is used. The numbers of the evidence run are macros of `numbers_run.tex`, whose first lines name the
run they come from. The paper cites the 3.4.1 run `results/run_full_20261216`. The previous run is that of 3.4.0
(`results/run_full_20261215`), except for E6, which aborted there; E6 is compared with the 3.3.0 run
(`results/run_full_20261128`). One command regenerates `numbers_run.tex`, the comparison sentence in
`numbers_manual.tex` and `NUMBERS.md`, and rebuilds the PDF:

```
python paper/regenerate_numbers.py results/run_full_20261216 --prev results/run_full_20261215 \
    --prev-e6 results/run_full_20261128 --result-doc docs/results/RESULT_evidence_run_3.4.1.md --build
```

It runs `make_paper_numbers.py` on the run, `experiments/compare_runs.py` against the two previous runs (CSV files in
`results/run_full_20261216_paper/`), writes the three files and, with `--build`, runs pdflatex, bibtex and pdflatex
twice in this folder (`--tex-bin` puts a TeX bin folder first on the PATH). It exits with code 1 when a check of
`make_paper_numbers.py` fails (printed as `CHECK FAILED`; the sentence it names must then be reworded by hand), when a
macro of the text is defined by neither number file, when the comparison has a MISMATCH leaf and neither a result
document named with `--result-doc` nor sentences given with `--note` read it, or when the build fails; the files are
written in every case. `NUMBERS.md` lists every macro with its record, which is the note of the cited run's number file
wherever it has one. For the 3.4.1 run the result document `docs/results/RESULT_evidence_run_3.4.1.md` reads the four
mismatches of E2 and the one of E6. `numbers_hand.tex` holds the values that the command cannot read from the run
directory, the counts of the E6 re-run without the check of the pin table, made after the tag; they are kept by hand,
and the command checks them against the E6 record of the run and against the re-run record that the file names
(`docs/results/e6_recheck_pin_20261216.json`): its commit, its mutants, its counts, its survivors, the first failing
test of each kill and its repetition (printed as `HAND CHECK FAILED` when one does not hold). The behavioural kills are
the recorded kills less the kills by the pin-table check plus the kills and time-outs of the re-run, since E6 counts a
time-out as killed; the behavioural survivors are the remaining mutants. `numbers_manual.tex` also names the modules of
the re-run's survivors (`\MutRecheckSurvivorModules`), which the command reads from that record.

The other eight figures are read from `../docs/figures/`. The packages used are amsmath, amssymb, amsthm, mathtools,
graphicx, booktabs, multirow, array, geometry, xcolor, hyperref, url, natbib and lmodern; the bibliography style is
unsrtnat, which prints the DOIs.

The source has three switches near the top: `\showSone` for the spin 1 crown finding and `\showCrownComparison` for the
comparison of the nine-coupling enclosure with the printed digits of arXiv:2601.07800, both on, and `\showDsixtytwo`, on
since rule D-62 was adopted (final wording of 8 December 2026), which replaces the wording of the verification rule D-12
by that of rule D-62 in four places. The other sentences on the status of the results describe the 3.4.1 tree without a
switch, so switching it off no longer gives the earlier text. A copy for a publisher is a single folder with the source,
the bibliography, the three number files and the ten figure files, with the comment lines and the switch definitions
removed and each switched block resolved as the switch is set.
