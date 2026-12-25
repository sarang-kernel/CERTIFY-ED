# E11: ground states of a solver that never stores a matrix

## Why this experiment

The largest exact-diagonalization runs do not store the Hamiltonian; they apply it term by term. A certificate that needs the
stored matrix would stop far below them. S1 and S2 need only products with the operator, and `docs/proofs/D-02_matrix-free.md`
derives the rounding bound of a product from the specification alone. E11 measures how far this reaches when the claim comes from
another code, and what it costs next to the solver.

## Design

The script is `experiments/d02_matrixfree_scale.py`, run by `run.py` as step E11. The model is the periodic Heisenberg chain of
N = 16, 20, 22, 24 sites in the full space of dimension 2^N. ARPACK (`eigsh`, one eigenvalue, tolerance 1e-10, seeded start vector) works on
QuSpin's product, which applies the operator list without storing a matrix. Its eigenvalue and vector go to `certify()` unchanged,
with `Options(matrix_free=True, only=("S1", "S2"))`. S2 forms the residual with the operator of the declared model, applied term by
term, and bounds its rounding from the number of terms per row and the norms of the local operators. Each size runs in a process of
its own, and the record holds the times, the radius and the peak memory of the process, solver included.

## How the instrument is checked

S1 applies QuSpin's product and the declared operator to three random vectors and compares the results; the largest relative
difference over all sizes is 0.0e+00. This corroborates the producer's operator and bounds nothing: S2 does not rest on it, because its
residual is formed with the declared operator. With `--vector magnon` the script certifies a one-magnon state whose exact
eigenvalue J(N/4 − 2) is known.

## Results

Run `run_full_20261224` (version 3.5.0):

| N | Dimension | Products of the solver | Solver (s) | `certify()` (s) | S1 | S2 | S2 radius | Peak memory (GiB) |
|---|---|---|---|---|---|---|---|---|
| 16 | 65,536 | 61 | 5 | 2 | CERTIFIED | CERTIFIED | 3.7e-11 | 0.2 |
| 20 | 1,048,576 | 81 | 117 | 47 | CERTIFIED | CERTIFIED | 6.8e-12 | 0.4 |
| 22 | 4,194,304 | 81 | 338 | 191 | CERTIFIED | CERTIFIED | 6.8e-11 | 1.1 |
| 24 | 16,777,216 | 91 | 1994 | 1061 | CERTIFIED | CERTIFIED | 2.8e-11 | 3.8 |

At N = 24 the ground-state energy -10.6700145165 is certified within 2.8e-11; the certificate takes 18 minutes and the solver 33 minutes.

## What the result shows and does not show

E11 shows that S1 and S2 follow a solver that stores no matrix up to dimension 16,777,216. S2 says that an eigenvalue of the declared model
lies within the radius of the reported value. It does not say that this eigenvalue is the lowest: S3 needs a factorization of the
matrix, which does not exist at this size, and the record marks S3 NOT_CHECKED.
