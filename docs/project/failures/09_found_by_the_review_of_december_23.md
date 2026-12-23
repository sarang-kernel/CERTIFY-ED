# Found by the independent readings of 23 December 2026

Nine independent readers (three re-derivations, six reviews) read the branch `fix/review-dec22` at 70c7a02. They found
the faults below. The first group could make a false statement CERTIFIED for an input of the stated kind. Each is
corrected and has a test in `tests/test_statement_hypotheses.py` that fails on the code before the correction.

| Where | Input that showed the fault | Correction |
|---|---|---|
| `checker` and `exact_sectors`, exact re-check | claimed vectors and values of different lengths | the shapes are checked before any arithmetic |
| `eigenspace.certify_observable` | an operator O that is not Hermitian, or an invalid bound on its norm | refused |
| `compose.certify_low_energy` | a spec that is not Hermitian | FAILED |
| `compose.certify_low_energy` | a full matrix of the caller that is not the build of the spec | its distance from the build enters the shift |
| `nonhermitian.matrix_norm2_upper` | a matrix whose column and row sums have an underflowing product | the roots are taken before the product |
| `generalized` | an overflow in the denominator of the radius | the denominator is formed from roots; a quotient is rounded up |
| `correlations.structure_factor` | letters that are not adjoint to each other (S+ S+) | all ordered pairs are computed; C_ji = conj(C_ij) only for adjoint letters |
| `degeneracy`, completeness below the top | the shift reported was the one asked for, not the one counted | the counted shift is reported and used |
| `certify`, matrix-free paths of S1 | a spec that is not Hermitian or that leaves the basis | both are tested from the terms of the spec (`certify_ed/declared.py`) |
| `entanglement` | vectors whose number of rows is not the dimension of the state set | refused |

The second group changes a correct claim to FAILED, the last digit of a printed bound, or a step of a proof.

| Where | Fault | Correction |
|---|---|---|
| `exact_degeneracy` | a count above the claim on a bracket that is not certified was FAILED | INCONCLUSIVE |
| printed statements | a printed end of an interval was rounded to nearest | rounded outward (`certify_ed/outward.py`) |
| `correlations`, `sectors` | phases and roots of unity in binary64 without a stated error | exact roots, or phases enclosed at 256 bits |
| `certify`, a failed arithmetic probe | records formed before the probe failed stayed in the certificate | withdrawn, with the reason |
| `thm6_projector.md` | the growth of the S4 bounds with the model shift had no proof | Lemma S |
| `D-01_sparse-residual.md` | products that underflow in the triangular factors | Lemma U |
| `P15_summed_bounds.md` | the pairs a structure factor needs, the phases | Lemmas C and D |
| `C06`, `int05_underflow.md`, `thm8_rho.md`, `cor5_pairing.md` | hypotheses that were used and not stated | stated and tested |

A second reading of the corrected text, at bb87e0a, found two more faults of the first group, both when S1 is skipped or
FAILED, and one endless recursion. Their tests are in the same file.

| Where | Input that showed the fault | Correction |
|---|---|---|
| `certify`, S2 on the matrix-free paths | a spec that is not Hermitian: S1 was FAILED or skipped and S2 still CERTIFIED | the operator of the spec is tested whenever S1 is not CERTIFIED; no bound is formed when it fails |
| `sweep.certified_sweep` | grid points whose S1 is skipped or FAILED: the tube was stated for the declared model | such a grid point carries no enclosure |
| `correlations.certify_observable_lifted` | an operator with an entry that is not finite: no certificate | refused |

The same reading corrected statements and proofs: the radius of a pencil near the ends of the exponent range (E-03,
Proposition 2 and Lemma 4, which removes a hypothesis on underflow that the document had not stated), the norm bound of
Proposition 6 of E-02, and controls that could not fail or did not run (`verify_L17.py`, `verify_exact_layer.py`,
`verify_aklt_kernel.py`). `tools/run_record.py run` returned 0 when the recorded script had failed; it returns 1 now.

A third reading, at 968ffa9, found the following. Tests are in the same file.

| Where | Input that showed the fault | Correction |
|---|---|---|
| `generalized`, residual radius and count | a subnormal value or shift with a large B: a product of two small numbers was formed first | the product with the small factor is formed last; A and B are scanned for entries below 2^-900 |
| `fp.tiny_nonzero` | a sparse matrix in the `lil` format was not scanned, and a label could be CERTIFIED | every sparse format is scanned |
| `correlations.structure_factor` | a permuted list of all sites: the positions were taken in the order of the list | the position with the number of a site belongs to it; another number of sites or dimension is refused |
| `moments.moments_from_certificate` | a certificate without a matrix hash accepted any matrix | refused |
| `variational.state_from_mps` | tensors whose products underflow: the recorded contraction error was too small | a proved underflow term (Lemma 4) |
| `sectors.audit_label` | the recorded isometry defect was 0 when the computed difference had no stored entry | the rounding term is always added |

A fourth reading, at 8ba080c, found the following. Tests are in the same file; the last row is part F of `verify_C-04.py`.

| Where | Input that showed the fault | Correction |
|---|---|---|
| `certify`, total spin | an operator of the caller that is not the declared model, S1 FAILED or skipped: S was CERTIFIED for a vector that mixes S = 0 and S = 2 | total spin needs S1 CERTIFIED |
| `certify`, default positions | an unordered list of all sites and no positions, after the correction of the third reading | the default positions go by site number and are recorded |
| `correlations.compress_operator` | subnormal entries of the operator between large and small rows of the isometry: the rounding bound was too small | an underflow term (Lemma 1 of `C-04_correlation_lift.md`) |

A fifth reading, at 9941aa8, by three readers of the changes only. Tests are in the same file.

| Where | Input that showed the fault | Correction |
|---|---|---|
| `certify`, total spin | a state set that the Hamiltonian preserves and S^2 does not: S was CERTIFIED for a vector that mixes several S | the state set must be closed under S^2 |
| `su2.su2_structural` | a coupling written as three numbers whose binary64 sum is not their sum | the couplings of a pair are summed as rational numbers |
| S8 with the exact bracket | a stored matrix that is not the declared model: a correct count was FAILED | the exact count is made only when S1 is CERTIFIED or no matrix is stored |
| `correlations`, names of pairs | an observable of the caller named like a pair was replaced | the name `C[i,j]`, never one that is taken |
| `certify`, sites of a correlation | site numbers outside the model were read as another operator | refused, like unknown keys |
| `davis_kahan.approximate_symmetry_label` | a complex matrix in the `lil` format was read as real | `precision.summed` returns the CSR form of such matrices for every entry point |

The exact test of Hermiticity that the first corrections added expanded every string into matrix units, so one string of 25 letters took
more than an hour (`tests/test_guard_range.py` timed out). It now compares the terms with their adjoints first, and long expansions are
replaced by an elimination site by site (Lemma H1 (i) to (iii) of `appA_model-shift.md`).

Every published result has S1 CERTIFIED and uses Hermitian specs, claims of consistent shape, adjoint letters, sites in order,
entries of ordinary size and builds of CERTIFY-ED, so these faults do not reach it; the evidence run of the corrected code repeats them.

A mutation sample of 400 (seed 777, not the sample of E6) on the same commit left 117 survivors. All were read. Most
change a budget, a time, a text, a heuristic or nothing that can be observed. The rest showed missing tests, which
`tests/test_gaps_from_sample_400.py` adds, and one function that nothing used, which is removed.
