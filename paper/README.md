# Scripts that write the numbers of a manuscript from a run directory

This folder holds the scripts that turn the records of an evidence run into LaTeX number files and check them against
the run: `make_paper_numbers.py` writes one macro per number from a run directory, with outward rounding of printed
bounds, and `regenerate_numbers.py` runs it together with `experiments/compare_runs.py` against earlier runs. The
manuscripts themselves are kept outside this repository.
