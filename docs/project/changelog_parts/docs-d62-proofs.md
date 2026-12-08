# Changelog part: branch docs/d62-proofs (proof gaps, for 3.4.0)

`certify_ed/sweep.py` (E-04). `h1_norm_bound` bounds the norm of a built H1 by the larger of its row and column sums,
since the build need not be exactly Hermitian (before, the row sums alone). A sector scan builds its family from the
Hermitian parts of the stored blocks, which are the matrices its certificates concern, for B and for the affinity
defects; the record's `family` says so. `tube_at` intersects the tubes of the two grid points of a segment only when
both ranks are certified and otherwise uses one grid point's tube. `certified_crossing_interval` labels a sample
interval that ends at an interior grid point of a scan without certified ranks at both neighbouring points 'not
separated', and every crossing interval carries `defect_points`, the grid points with a nonzero affinity defect where
the order of the two levels can change without a crossing (named in the statement). Scan records and crossing records
change accordingly; for exactly affine scans with certified ranks only the new key appears (`tests/test_sweep_e04.py`).

`certify_ed/ozaki.py` (the D-03 draft, not used by `certify()`): the stored `upper` of `ozaki_residual` is the sum of
the two norm bounds rounded up, no longer rounded to nearest (`tests/test_ozaki_upper.py`). The docstring of
`variational._temple` names the proof route of the model shift; no change in behaviour.

Documents: the ten GAP and ERROR rows of `docs/proofs/VERDICTS.md` are completed and re-derived (C-04, E-04, E-07,
int05, thm1, E-05, D-02, fp_modulus-up, s4_quantum-numbers, c12_labels); `C-07b_spectral_bounds.md` and
`D-03_ozaki_draft.md` are independently re-derived; the verify scripts of C-04, thm1, D-02, int05, E-07, E-05 and E-04
have new parts with negative controls and run records in `docs/proofs/runs/`; `tests/test_d62_records.py` pins the rows
and the files. Every new statement is UNVERIFIED (D-12) until Sarang's check.
