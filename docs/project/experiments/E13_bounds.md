# E13: what the proved bounds add to checks in floating point

## Why this experiment

E12 shows that the checks of the certificate, made in floating point with the matrix of a second code, find the same faults as the
certificate. The faults are thus found by the checks. E13 asks two questions that a check without error bounds leaves open: how
large is the error of a reported value, and is a level degenerate?

## Design

The script is `experiments/e13_bounds.py`; the records are in `results/e13_350/`. It was run on 25 December 2026 at commit `379b740`, after
the evidence run of 3.5.0, on its host and in its environment; the files of `certify_ed/` are those of that run.

(a) Error bars. The five model families of E12 are drawn 200 times in all, at dimensions 31 to 126. The lowest eigenvalue comes from LAPACK and
from ARPACK at three tolerances. Three error bars are compared with the true error: the residual norm evaluated in floating point with
QuSpin's matrix, the difference to the value that LAPACK finds for QuSpin's matrix, and the certified radius (S2). An error bar
fails when the true error exceeds it.

(b) Degeneracy. In rings of spins and of fermions, levels with momenta k and -k are equal by symmetry. In half of the cases one coupling
is changed by 2^-m, 7 <= m <= 46, which splits the level. The practice in floating point calls the level degenerate when its two
values from the second code differ by less than a tolerance. The certificate counts the eigenvalues of the declared model exactly
(S8 with C-16).

## How the instrument is checked

The truth comes from eigenvalues in 300-bit arithmetic. FLINT's QR iteration can stop at a wrong value when eigenvalues coincide, so
its result is compared with LAPACK and repeated with reordered rows when one value differs by more than 1e-11. The couplings of (b) are dyadic
numbers for which every matrix element is a binary64 number, so that the stored matrix is the model. A split below 1e-60 counts as
degenerate; the splits found are either below 1e-85 or at least 3.6e-16.

Two earlier runs of the script were stopped and are not used. The first ended on a wrong value of the 300-bit QR, before the reordering of
the rows was added. The second read the record of a neighbouring pair of levels when two pairs lay close together, which showed as a
disagreement between the certificate and the truth; the script now takes the record whose members are the two levels.

## Results

| Solver | Results | Median true error | Residual norm: fails | median | Difference: fails | median | Certified radius: fails | median |
|---|---|---|---|---|---|---|---|---|
| LAPACK | 200 | 3.8e-15 | 0 | 6.5e-15 | 76 | 5.1e-15 | 0 | 2.3e-14 |
| ARPACK, tol 0 | 200 | 2.0e-15 | 5 | 3.6e-15 | 48 | 4.7e-15 | 0 | 1.5e-14 |
| ARPACK, tol 1e-10 | 200 | 1.4e-15 | 0 | 4.9e-13 | 39 | 4.0e-15 | 0 | 5.0e-13 |
| ARPACK, tol 1e-6 | 200 | 1.2e-14 | 0 | 2.3e-7 | 52 | 1.7e-14 | 0 | 2.3e-7 |

| Rule | Right | Split level called degenerate | Degenerate level called split |
|---|---|---|---|
| tolerance 1e-06 | 156 | 84 | 0 |
| tolerance 1e-08 | 178 | 62 | 0 |
| tolerance 1e-10 | 196 | 44 | 0 |
| tolerance 1e-12 | 208 | 32 | 0 |
| tolerance 1e-13 | 221 | 19 | 0 |
| tolerance 1e-14 | 230 | 8 | 2 |
| tolerance 1e-15 | 154 | 1 | 85 |
| certificate | 240 | 0 | 0 |

The first table counts results of (a), the second the 240 levels of (b): 120 degenerate and 120 split by 3.6e-16 to 1.4e-3. The median
time of a certificate in (b) was 0.5 s.

## What the result shows and does not show

The difference of two codes is not an error bar: both values carry rounding errors of the same size and can agree by chance. The residual
norm is a bound in exact arithmetic (Theorem 1); it fails only for results converged to the level of rounding, where the evaluation of
the residual has an error of its own size. The certified radius includes that error. The excesses are small, of the order 1e-15 to
1e-14.

No tolerance decides degeneracy: a large one merges split levels, a small one separates equal levels because of rounding. The exact
count needs no tolerance; it is limited by its cost, a characteristic polynomial of dimension at most 600. The levels are doublets in
three families of small rings.
