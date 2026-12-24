# M5/M6: certified bounds on the dynamical structure factor from a certified ground state

Code `certify_ed/spectral_bounds.py` (statements M5 and M6 of the moments record family), derivation
`docs/proofs/C-07b_spectral_bounds.md`, machine check `docs/proofs/verify_C-07b.py`, tests
`tests/test_spectral_bounds.py`, experiments `experiments/m6_spectral_bounds.py` and `experiments/m6_square_lattice.py`, data
`results/m6_350/` (version 3.5.0, commit 1fbe8c2, 24 December 2026). Earlier runs are kept in `results/m6_spectral_20261125/`,
`results/m6_square_20261126/` and `results/m6_341/`; their operator is √(2/N) Σ_j cos(q · r_j) S^z_j, so that their weights are twice
the ones given here.

## What is certified

For a certified cluster of the stored Hermitian H (projector P, g vectors, sin θ bound s, Gram defect η) and a stored
Hermitian O, the measure μ(S) = tr(P O E(S) O)/g is the spectral weight of O on the level; for a ground state and
O = O_q it is the dynamical structure factor, F(E) = μ((−∞, E]) its integrated weight.

* **M5** encloses the Chebyshev moments τ_j = tr(P O T_j(A) O)/g, j = 0..K, of A = (H − cI)s. The spectrum of H lies
  in [lo, hi]: Gershgorin's discs, the lower end narrowed by the lowest eigenvalue of the certificate (S2 and S3
  CERTIFIED, 'lowest' claim); c and s are binary64 numbers with (lo − c)s ≥ −1 and (hi − c)s ≤ 1, checked in exact
  rationals. The recurrence runs on the vectors O x_i, with every rounding propagated through the Chebyshev
  polynomials of the second kind; the projector term is (2gs + gη)‖O‖².
* **M6** bounds F(E) at given energies by ∫ p dμ for polynomials p on either side of the step 1_{(−∞, ξ]},
  ξ = (E − c)s. The sign conditions of every polynomial are proved in exact integer arithmetic (Bernstein
  coefficients, de Casteljau subdivision rounded downwards), the sum over the moment intervals is exact and rounded
  outward, and a monotone envelope combines the energies. Which polynomial is used is a heuristic that the bound does
  not rest on: Hermite step polynomials at the Gauss–Radau nodes of the moments (several orders), at the Gauss nodes of a measure with few atoms, or at Chebyshev points
  of the first kind (Hermite–Fejér type), ranked by an estimate; a linear program as the fallback (not needed in any
  run below).

## Machine check

`python docs/proofs/verify_C-07b.py --cases 60` (seed 20261124):

```
A exact tau_j = tr(P O T_j(A) O)/g inside the M5 intervals; spectral interval holds the spectrum: 755 random + 393 adversarial cases, 0 skipped (hypothesis not met), 0 violations
B exact F(xi) between the M6 bounds (default candidates, Chebyshev-Hermite alone, linear program alone; atoms at the query point): 480 random + 520 adversarial cases, 0 skipped (hypothesis not met), 0 violations
C Bernstein proofs: no sign violation where proved; one-unit dips never proved: 53 random + 96 adversarial cases, 0 skipped (hypothesis not met), 0 violations
   negative control: s = eta = 0 claimed for tilted vectors breaks the M5 enclosure in 33/962 moments; a spectral lower bound 20% of the span too high breaks it in 442/962 moments
   negative control: one moment interval shifted beyond its width moves the M6 bound in 221/260 queries and puts the exact F outside in 17
TOTAL: 1288 random + 1009 adversarial cases; violations: 0
```

The negative controls show that the checks can fail: claiming s = η = 0 for tilted vectors, or a spectral lower bound
20 % of the span too high, breaks the M5 enclosure, and shifting one moment interval beyond its width moves the M6
bound (in some queries off the exact F). The first run of this script found an edge case: for a spectrum far from 0
(a shift of about 10⁵) the scale search stepped down one ulp at a time and gave up. The scale is now 1/max(c − lo,
hi − c), rounded down in exact rationals; `tests/test_spectral_bounds.py` holds the case.

## Experiment: S^zz(π, ω) of the Heisenberg ring

H = Σ_j S_j · S_{j+1} (J = 1, periodic) on N sites, O = N^(−1/2) Σ_j cos(πj) S^z_j, both restricted to the S^z = 0
block (an exact submatrix: the script checks that no entry couples the block to the rest). The ground state comes from
a dense diagonalization of the block (dimension ≤ 4000) or ARPACK, and is certified with a 'lowest' claim
(`Options(store_eigenvectors=True, eigenspaces='all')`). F(E₀ + ω) is bounded on 81 energies ω ∈ [−0.25, 5] plus the two
edges of the window around the lowest excitation that carries weight. The reference F is exact (dense diagonalization
of the block) for N ≤ 14 and, for N = 16, a floating-point Lanczos run with full reorthogonalization from O|0⟩ (a
reference, not a certified quantity). A violation is a reference value outside [lower, upper] by more than 10⁻¹² (exact)
or 10⁻⁹ (Lanczos). Linux host shared with other users (Python 3.11), one thread; the times depend on its load.

| N | dim | reference | S2 / S3 / S4 | certify (s) | spectral interval | S(pi) certified (K = max) | S(pi) reference |
|---|---|---|---|---|---|---|---|
| 8 | 70 | exact | CERTIFIED / CERTIFIED / CERTIFIED | 0.51 | [-3.6510934090, 2.0000000001] | [0.860452663142, 0.860452663143] | 0.860452663143 |
| 10 | 252 | exact | CERTIFIED / CERTIFIED / CERTIFIED | 0.08 | [-4.5154463545, 2.5000000001] | [0.927133317441, 0.927133317442] | 0.927133317442 |
| 12 | 924 | exact | CERTIFIED / CERTIFIED / CERTIFIED | 0.98 | [-5.3873909175, 3.0000000001] | [0.982908636749, 0.982908636751] | 0.982908636750 |
| 14 | 3432 | exact | CERTIFIED / CERTIFIED / CERTIFIED | 6.86 | [-6.2635495336, 3.5000000001] | [1.030907487148, 1.030907487150] | 1.030907487149 |
| 16 | 12870 | floating point | CERTIFIED / CERTIFIED / CERTIFIED | 150.19 | [-7.1422963607, 4.0000000001] | [1.073075877068, 1.073075877072] | 1.073075877070 |

| N | K | M6 (s) | energies | violations | mean width | median width | max width | lowest window, certified | reference | polynomials (radau / chebyshev / LP) |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 32 | 14.41 | 83 | 0 | 8.22e-07 | 1.33e-08 | 5.63e-05 | [0.778046, 0.778047] | 0.778046 | 158 / 0 / 0 |
| 8 | 64 | 27.22 | 83 | 0 | 8.22e-07 | 1.33e-08 | 5.63e-05 | [0.778046, 0.778047] | 0.778046 | 158 / 0 / 0 |
| 8 | 128 | 63.87 | 83 | 0 | 8.22e-07 | 1.33e-08 | 5.63e-05 | [0.778046, 0.778047] | 0.778046 | 158 / 0 / 0 |
| 8 | 256 | 148.47 | 83 | 0 | 8.22e-07 | 1.33e-08 | 5.63e-05 | [0.778046, 0.778047] | 0.778046 | 158 / 0 / 0 |
| 10 | 32 | 19.63 | 83 | 0 | 3.61e-04 | 2.93e-06 | 8.65e-03 | [0.806540, 0.806541] | 0.806540 | 158 / 0 / 0 |
| 10 | 64 | 36.56 | 83 | 0 | 3.61e-04 | 2.93e-06 | 8.65e-03 | [0.806540, 0.806541] | 0.806540 | 158 / 0 / 0 |
| 10 | 128 | 84.79 | 83 | 0 | 3.32e-04 | 2.93e-06 | 8.65e-03 | [0.806540, 0.806541] | 0.806540 | 153 / 5 / 0 |
| 10 | 256 | 206.88 | 83 | 0 | 2.56e-04 | 2.93e-06 | 8.55e-03 | [0.806540, 0.806541] | 0.806540 | 146 / 12 / 0 |
| 12 | 32 | 23.85 | 83 | 0 | 3.87e-03 | 1.38e-05 | 9.25e-02 | [0.828138, 0.828140] | 0.828139 | 158 / 0 / 0 |
| 12 | 64 | 45.48 | 83 | 0 | 3.31e-03 | 1.38e-05 | 9.25e-02 | [0.828138, 0.828140] | 0.828139 | 149 / 9 / 0 |
| 12 | 128 | 105.54 | 83 | 0 | 2.20e-03 | 1.38e-05 | 9.25e-02 | [0.828138, 0.828140] | 0.828139 | 131 / 27 / 0 |
| 12 | 256 | 246.75 | 83 | 0 | 2.10e-03 | 1.38e-05 | 9.25e-02 | [0.828138, 0.828140] | 0.828139 | 124 / 34 / 0 |
| 14 | 32 | 34.84 | 83 | 0 | 5.40e-03 | 1.01e-04 | 4.04e-02 | [0.845466, 0.845468] | 0.845466 | 158 / 0 / 0 |
| 14 | 64 | 56.77 | 83 | 0 | 3.07e-03 | 2.45e-05 | 4.15e-02 | [0.845466, 0.845467] | 0.845466 | 149 / 9 / 0 |
| 14 | 128 | 118.36 | 83 | 0 | 1.87e-03 | 2.45e-05 | 4.02e-02 | [0.845466, 0.845467] | 0.845466 | 141 / 17 / 0 |
| 14 | 256 | 268.52 | 83 | 0 | 1.05e-03 | 1.32e-05 | 3.95e-02 | [0.845466, 0.845467] | 0.845466 | 125 / 33 / 0 |
| 16 | 32 | 30.76 | 83 | 0 | 5.13e-02 | 2.11e-02 | 8.59e-01 | [0.813427, 0.896245] | 0.859904 | 121 / 37 / 0 |
| 16 | 64 | 49.7 | 83 | 0 | 4.05e-02 | 9.89e-03 | 8.59e-01 | [0.813427, 0.865161] | 0.859904 | 98 / 60 / 0 |
| 16 | 128 | 108.61 | 83 | 0 | 2.13e-02 | 1.50e-03 | 7.98e-01 | [0.857562, 0.860390] | 0.859904 | 84 / 74 / 0 |
| 16 | 256 | 260.72 | 83 | 0 | 1.17e-02 | 4.47e-04 | 5.05e-01 | [0.858447, 0.860061] | 0.859904 | 73 / 85 / 0 |

![Certified bounds on the integrated structure factor](../../results/m6_350/ring/m6_spectral_bounds.png)

The tables are printed by `--table` from the record, with every certified end rounded outward (lower ends down, upper
ends up) at the printed digit; certified fractions are computed in exact rationals from the certified ends and rounded
outward.

## Reading

* **No violation.** 1660 (sizes × K × energies) certified bounds against the reference, none violated.
* **S(π) to eleven or twelve digits.** τ₀ = ⟨0|O²|0⟩ = S(π) is certified to an interval of width at most 2.4e-12 at
  every size (M5 alone).
* **The weight of the lowest excitation.** The lowest level that carries weight (the lowest triplet at q = π) holds
  the fraction W₁/S(π) of the sum rule; certified at the largest K: N = 8: [0.9042, 0.9043]; N = 10: [0.8699, 0.8700]; N = 12: [0.8425, 0.8426]; N = 14: [0.8201, 0.8202]; N = 16: [0.7999, 0.8015]. The fraction decreases with N, as the
  weight spreads over the two-spinon continuum.
* **Resolution against K.** For N = 8 the moments determine the measure (few levels carry weight) and K = 32 gives the mean width
  8.2e-07. For N = 14 and 16 the mean width falls from 5.4e-03 and 5.1e-02 at K = 32 to 1.0e-03 and 1.2e-02 at
  K = 256, and the share of Chebyshev–Hermite polynomials grows with K.
* **Where K stops helping the Radau polynomials.** The structure factor fills only a third of the certified interval
  [E₀, N/4], and from moments known to about 10⁻¹¹ the modified Chebyshev algorithm recovers about 20 recurrence
  coefficients whatever K is; full-order Radau polynomials grow by orders of magnitude where the measure has no mass.
  The Chebyshev–Hermite polynomials use all K degrees with coefficients of order one, at a resolution of one node
  spacing (about π/K times the half-width of the interval in the bulk, finer near its ends).
* **Cost.** M5 takes about a second at most; M6 takes seconds per energy, spent in the exact proofs on Python integers (columns
  above). The certificate of the N = 16 ground state, S3 included, is the largest single cost.

## Experiment: S^zz(q, ω) of the J1–J2 model on the 4 × 4 torus

`experiments/m6_square_lattice.py` applies the same construction to H = Σ⟨ij⟩ S_i · S_j + J2 Σ⟨⟨ij⟩⟩ S_i · S_j on the
periodic 4 × 4 lattice (sites y·4 + x), with O_q = N^(−1/2) Σ_j cos(q · r_j) S^z_j for q = (π, π) and (π, 0), in the
S^z = 0 block (dimension 12870), at J2 = 0 and at the frustrated point J2 = 0.5. The reference F is a floating-point
Lanczos run with full reorthogonalization (800 steps) from O_q|0⟩ for the same ground-state vector, with the tolerance
10⁻⁹ used above. The run used eight BLAS threads.

| lattice | J2 | dim | S2 / S3 / S4 | certify (s) | E0 (reference) | gap in the block (reference) |
|---|---|---|---|---|---|---|
| 4x4 | 0 | 12870 | CERTIFIED / CERTIFIED / CERTIFIED | 510.34 | -11.2284832084 | 0.578598 |
| 4x4 | 0.5 | 12870 | CERTIFIED / CERTIFIED / CERTIFIED | 1635.66 | -8.4579233514 | 0.318934 |

| J2 | q | K | M6 (s) | violations | mean width | median width | S(q) certified | S(q) reference | lowest window, certified | reference | fraction of S(q) | polynomials (radau / chebyshev / LP) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | (pi, pi) | 32 | 22.63 | 0 | 4.95e-04 | 3.45e-08 | [1.474811392602, 1.474811392606] | 1.474811392604 | [1.455463, 1.455464] | 1.455464 | [0.9868, 0.9869] | 158 / 0 / 0 |
| 0 | (pi, pi) | 64 | 44.21 | 0 | 4.93e-04 | 3.45e-08 | [1.474811392602, 1.474811392606] | 1.474811392604 | [1.455463, 1.455464] | 1.455464 | [0.9868, 0.9869] | 156 / 2 / 0 |
| 0 | (pi, pi) | 128 | 103.25 | 0 | 4.93e-04 | 3.45e-08 | [1.474811392602, 1.474811392606] | 1.474811392604 | [1.455463, 1.455464] | 1.455464 | [0.9868, 0.9869] | 156 / 2 / 0 |
| 0 | (pi, pi) | 256 | 226.15 | 0 | 4.08e-04 | 3.45e-08 | [1.474811392602, 1.474811392606] | 1.474811392604 | [1.455463, 1.455464] | 1.455464 | [0.9868, 0.9869] | 148 / 10 / 0 |
| 0 | (pi, 0) | 32 | 30.37 | 0 | 6.78e-03 | 1.58e-03 | [0.167364935235, 0.167364935239] | 0.167364935237 | [0.159850, 0.163775] | 0.160907 | [0.9551, 0.9786] | 158 / 0 / 0 |
| 0 | (pi, 0) | 64 | 55.92 | 0 | 6.59e-03 | 1.58e-03 | [0.167364935235, 0.167364935239] | 0.167364935237 | [0.159850, 0.162402] | 0.160907 | [0.9551, 0.9704] | 149 / 9 / 0 |
| 0 | (pi, 0) | 128 | 120.47 | 0 | 4.81e-03 | 4.65e-04 | [0.167364935235, 0.167364935239] | 0.167364935237 | [0.160343, 0.161080] | 0.160907 | [0.9580, 0.9625] | 123 / 35 / 0 |
| 0 | (pi, 0) | 256 | 295.9 | 0 | 3.24e-03 | 6.15e-05 | [0.167364935235, 0.167364935239] | 0.167364935237 | [0.160838, 0.160931] | 0.160907 | [0.9610, 0.9616] | 92 / 66 / 0 |
| 0.5 | (pi, pi) | 32 | 21.42 | 0 | 6.33e-02 | 1.75e-02 | [0.854146100815, 0.854146100823] | 0.854146100819 | [0.680828, 0.835349] | 0.823536 | [0.7970, 0.9780] | 157 / 1 / 0 |
| 0.5 | (pi, pi) | 64 | 53.39 | 0 | 5.50e-02 | 1.23e-02 | [0.854146100815, 0.854146100823] | 0.854146100819 | [0.680828, 0.835349] | 0.823536 | [0.7970, 0.9780] | 106 / 52 / 0 |
| 0.5 | (pi, pi) | 128 | 118.79 | 0 | 1.46e-02 | 2.00e-03 | [0.854146100815, 0.854146100823] | 0.854146100819 | [0.821512, 0.823990] | 0.823536 | [0.9617, 0.9647] | 53 / 105 / 0 |
| 0.5 | (pi, pi) | 256 | 258.38 | 0 | 1.35e-02 | 1.36e-03 | [0.854146100815, 0.854146100823] | 0.854146100819 | [0.821512, 0.823990] | 0.823536 | [0.9617, 0.9647] | 45 / 113 / 0 |
| 0.5 | (pi, 0) | 32 | 26.82 | 0 | 2.62e-02 | 9.00e-03 | [0.222544887807, 0.222544887815] | 0.222544887811 | [0.071845, 0.208082] | 0.158147 | [0.3228, 0.9351] | 133 / 25 / 0 |
| 0.5 | (pi, 0) | 64 | 44.21 | 0 | 2.01e-02 | 4.29e-03 | [0.222544887807, 0.222544887815] | 0.222544887811 | [0.112976, 0.188299] | 0.158147 | [0.5076, 0.8462] | 89 / 69 / 0 |
| 0.5 | (pi, 0) | 128 | 115.72 | 0 | 8.70e-03 | 8.16e-04 | [0.222544887807, 0.222544887815] | 0.222544887811 | [0.154691, 0.161038] | 0.158147 | [0.6951, 0.7237] | 57 / 101 / 0 |
| 0.5 | (pi, 0) | 256 | 301.75 | 0 | 5.04e-03 | 3.35e-04 | [0.222544887807, 0.222544887815] | 0.222544887811 | [0.155156, 0.159825] | 0.158147 | [0.6971, 0.7182] | 46 / 112 / 0 |

![Certified bounds on the integrated structure factor, 4 × 4 torus, J2 = 0.5](../../results/m6_350/sq05/m6_square_lattice.png)

The figure for J2 = 0 is `results/m6_350/sq0/m6_square_lattice.png`.

* **No violation.** 1328 certified bounds (2 values of J2, 2 wavevectors, 4 values of K, 83 energies each), none
  violated by the reference. S2, S3, S4 and S8 are CERTIFIED for both ground states, and S(q) = τ₀ is certified to an
  interval of width at most 8.1e-12 (M5 alone).
* **One level carries S(π, π).** At K = 256 the lowest excitation that carries weight at (π, π) holds
  [0.9868, 0.9869] of S(π, π) at J2 = 0 and [0.9617, 0.9647] at J2 = 0.5.
* **Frustration spreads the weight at (π, 0).** The lowest excitation at (π, 0) holds [0.9610, 0.9616] of
  S(π, 0) at J2 = 0 and [0.6971, 0.7182] at J2 = 0.5; at the frustrated point 28.1 % to 30.3 % of the weight
  lies above it. These are statements about the 4 × 4 cluster only.
* **Resolution against K.** At J2 = 0.5 the mean width falls from 6.33e-02 (K = 32) to
  1.35e-02 (K = 256) at (π, π) and from 2.62e-02 to 5.04e-03 at (π, 0); the share of
  Chebyshev–Hermite polynomials grows with K, as for the ring. At J2 = 0 the measure is dominated by a few levels and
  the widths are smaller (4.08e-04 and 3.24e-03 at K = 256).
* **Cost.** Certifying the ground state took 510 s (J2 = 0) and 1636 s (J2 = 0.5) on eight threads of the shared host; M6 took
  21 to 302 s per run of 83 energies.

## Limits

* The polynomials are not the optimal Chebyshev–Markov–Stieltjes ones for the given moment intervals; nothing is
  claimed about the distance to them.
* The window edges for the lowest excitation are taken from the reference spectrum; they are query points only, and
  the bracket [L(b) − U(a), U(b) − L(a)] holds for any a < b.
* The N = 16 reference and the 4 × 4 references are not exact. The bounds hold with or without them; they only
  measure their width.
* The spectral density itself (a line shape) is not bounded; only integrated weights are. M4 (the continued fraction)
  stays NOT_IMPLEMENTED.
