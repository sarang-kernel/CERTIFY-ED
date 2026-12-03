# The combined paper

This folder holds the LaTeX source of the combined paper on CERTIFY-ED (`certify_ed_paper.tex`), its bibliography
(`certify_ed_refs.bib`), the numbers it reads (`numbers_run.tex`, `numbers_manual.tex`), the script that writes the
run-dependent numbers (`make_paper_numbers.py`), the list of those numbers (`NUMBERS.md`), the two figures that are
not in `docs/figures/` (`m6_spectral_bounds.png`, the Heisenberg ring of 25 November 2026, and `m6_square_lattice.png`,
the J1-J2 model on the 4 x 4 torus at J2 = 0.5 of 26 November 2026, both drawn from the records of the M5 and M6
experiments in `docs/results/RESULT_m6_spectral_bounds.md`) and the compiled PDF.

Every number in the text is copied from a record of this repository or of the cited evidence run, which the text names
where the number is used. The numbers of the evidence run are macros of `numbers_run.tex`. The committed file was
generated from the 3.3.0 run `results/run_full_20261128`; the paper is to be submitted with the numbers of the 3.4.0
run. After that run, regenerate the file and rebuild:

```
python paper/make_paper_numbers.py results/run_full_<date>
cd paper
pdflatex certify_ed_paper
bibtex certify_ed_paper
pdflatex certify_ed_paper
pdflatex certify_ed_paper
```

The script prints a line starting with `CHECK FAILED` for every statement of the text that the records of the run do
not support and then exits with code 1; `NUMBERS.md` says what to do with such a line and lists every macro with its
record. `numbers_manual.tex` holds the one sentence that no run writes (the comparison with the previous evidence run).

The other eight figures are read from `../docs/figures/`. The packages used are amsmath, amssymb, amsthm, mathtools,
graphicx, booktabs, multirow, array, geometry, xcolor, hyperref, url, natbib and lmodern; the bibliography style is
unsrtnat, which prints the DOIs.

The source has three switches near the top: `\showSone` for the spin 1 crown finding and `\showCrownComparison` for
the comparison of the nine-coupling enclosure with the printed digits of arXiv:2601.07800, both on, and
`\showDsixtytwo`, off, which replaces the wording of the verification rule D-12 by that of rule D-62 once D-62 is
adopted. A copy for a publisher is a single folder with the source, the bibliography, the two number files and the ten
figure files, with the comment lines and the switch definitions removed and each switched block resolved as the switch
is set.
