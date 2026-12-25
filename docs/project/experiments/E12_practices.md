# E12: four practices against random faults on five models

## Why this experiment

E1 shows one instance of each failure on one spin chain, chosen by hand. That leaves two questions: whether the outcome depends on
the instance, and whether a careful user with a second code finds the same faults without a certifier. E12 answers both.

## Design

The script is `experiments/e12_practices.py`. Five models (spin-1/2 XXZ chain, frustrated spin-1/2 J1-J2 chain, spin-1 chain, spinless
fermions, soft-core bosons) are drawn with random couplings, 20 times each, and every fault is injected at a random place and size:
800 cases. Four practices judge each reported list at the relative tolerance 1e-08:

* **P1** the residual with the producer's own matrix;
* **P2** comparison of the reported values with all eigenvalues of QuSpin's matrix of the intended model, computed by LAPACK;
* **P2+** the checks by hand that QuSpin's matrix allows: equality of the entries, the residual of the reported vectors, their
  orthonormality, and one count of negative pivots above the highest reported value;
* **P3** `certify()` with the accuracy target set to the same tolerance.

## How the instrument is checked

The truth is the full diagonalization of the intended matrix. The effect of a fault is the largest of the error of the eigenvalues,
the residual with that matrix and the defect of orthonormality; a fault whose effect is below the tolerance is counted apart, because
no practice with this tolerance has to report it. Every list is cut at a gap of the producer's spectrum, so that no correct list ends
inside a level. The 100 results without a fault measure false alarms.

## Results

Run `run_full_20261224` (version 3.5.0). The columns P1 to P3 count the results that the practice reports; the last column counts those that P3 reports
only as INCONCLUSIVE.

| Fault | Effect above the tolerance | Results | P1 | P2 | P2+ | P3 | of these INCONCLUSIVE |
|---|---|---|---|---|---|---|---|
| no fault | no | 100 | 0 | 0 | 0 | 0 | 0 |
| one coupling changed | yes | 58 | 0 | 56 | 58 | 58 | 0 |
| one coupling changed | no | 42 | 0 | 0 | 34 | 41 | 0 |
| one operator type rescaled | yes | 100 | 0 | 100 | 100 | 100 | 0 |
| one level left out | yes | 100 | 0 | 100 | 100 | 100 | 0 |
| one pair reported twice | yes | 100 | 0 | 62 | 100 | 100 | 100 |
| vectors of two levels exchanged | yes | 100 | 100 | 0 | 100 | 100 | 0 |
| vectors with an error | yes | 75 | 75 | 28 | 75 | 75 | 0 |
| vectors with an error | no | 25 | 0 | 0 | 0 | 0 | 0 |
| start vector without a symmetry | yes | 29 | 0 | 29 | 29 | 29 | 0 |
| start vector without a symmetry | no | 71 | 0 | 0 | 0 | 0 | 0 |

Of the 562 faults with an effect above the tolerance, P1 reports 175, P2 375, P2+ 562 and P3 562. Of the 100 results without a fault, P1 rejects 0, P2 0,
P2+ 0 and P3 0. 
The median times are 0.0003 s, 0.08 s, 0.04 s and 0.5 s.

## What the result shows and does not show

The residual with the producer's matrix misses every fault of the matrix and of completeness. The checks by hand find the same faults
as the certifier. What the certifier adds is not a higher detection rate: its answer has error bounds with proofs, covers degenerate levels and
sectors with stated hypotheses, and is a record that another person can check. The faults are of the listed kinds, on five
one-dimensional models of dimension at most 924.
