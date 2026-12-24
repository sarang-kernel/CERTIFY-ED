# What "certified" means

A certificate is a list of statements about one claimed result, each with a status, its evidence and the
assumptions it rests on. This page says what the statuses mean, which hypotheses every floating-point
statement carries, what no certificate claims, which numbers in a certificate are run-dependent and what
evidence stands behind the theory. The mathematics is in [theory.md](theory.md).

## The statements

| id | what it establishes | rests on |
|---|---|---|
| `S1.model_fidelity` | the operator that the bounds refer to is the operator of the declared `ModelSpec`, within a stated shift: for a stored producer matrix by entrywise comparison, for a symmetry block by invariance and orthonormality of the isometry. For a matrix-free producer the bounds are formed with the declared operator itself; the producer's operator is compared with it on random vectors, which corroborates it and bounds nothing (`producer_comparison` in the evidence). With no producer operator there is nothing to compare | exact comparison with a reference built from the spec, with the builder's rounding bound (the *model shift*) |
| `S2.eigenpairs` | each claimed eigenvalue lies within a certified radius of a true eigenvalue, and the claimed pairs are matched to *distinct* eigenvalues | Theorem 1 (residual), Theorem 2 (clusters), Theorem 3 (Kato–Temple) |
| `S3.completeness` | no eigenvalue is missing inside the claimed window (`lowest`, `window`) or the count equals the dimension (`all`); a lower bound on the first unclaimed eigenvalue (the gap) | Lemma 4 (inertia with backward error), Corollary 5 |
| `S4.eigenspaces` | projector error of each claimed cluster, certified observables, correlations and quantum numbers | Theorem 6 (Davis–Kahan), Proposition 7, Proposition 15 |
| `S5.corroboration` | recomputation by algorithmically distinct solvers agrees with the claim — evidence, reported as CORROBORATED, never CERTIFIED | — |
| `S6.exact_recheck` | the S2 radii and the S3 count of a `lowest` claim re-derived in integer arithmetic, with no floating-point assumption | Lemmas 10 to 12 and Proposition 13 (§7 of theory.md) |
| `S7.thermodynamics` | interval bounds on Z, F, U, C from a complete whole-spectrum enclosure | Proposition 16, Lemma 17 |
| `S8.degeneracy` | the number of eigenvalues in each cluster, by bracketing inertia counts | Proposition 14 |

## The statuses

- **CERTIFIED** — the statement holds for the stored numbers, under the assumptions listed with it. Nothing
  else in a certificate is a claim.
- **FAILED** — the statement is contradicted by what was computed: the producer's matrix differs from the
  spec, the residual norm of a pair exceeds the accuracy target, an inertia count finds an eigenvalue the claim does
  not contain. A FAILED statement is a finding about the claim, not about CERTIFY-ED.
- **INCONCLUSIVE** — the statement was attempted and the evidence neither establishes nor contradicts it:
  vectors too far from orthonormal to separate a cluster, a radius above the accuracy target although the residual
  norm is not (`BOUND_ABOVE_TARGET`), an ill-posed "k lowest" at a multiplet, a
  factorization whose backward error is too large, an input the floating-point hypotheses do not cover.
  The summary says why; the [FAQ](faq_inconclusive.md) says what to do.
- **NOT_CHECKED** — the statement did not run, with a reason code: not selected (`NARROWED_BY_USER`,
  `DEFAULT_SELECTION`), an input it needs is missing (`NEEDS_EIGENVECTORS`, `NEEDS_SPEC`, `NEEDS_MATRIX`,
  ...), a budget or size limit (`BUDGET_TIME`, `BUDGET_MEMORY`, `SIZE_LIMIT`). The reason codes are listed
  in the [scope matrix](SCOPE_MATRIX.md).

Every statement id appears exactly once in the certificate's `scope` block (in scope, narrowed, or out of
scope); `Certificate.load` refuses a certificate whose scope block does not account for every statement
(INT-02, since the merge of `fix/3.1.1`).

## The hypotheses of the floating-point statements

S1–S5, S7 and S8 are rigorous under the standard model of floating-point arithmetic (Higham 2002, eq. 2.4):
IEEE 754 binary64, round-to-nearest, BLAS and sparse kernels whose inner products obey the γ_n bounds in any
summation order, no Strassen-type products, no reduced-precision modes, and **no underflow**.

- *Checked at run time*: `fp.probe_float_environment` tests gradual underflow, denormals-are-zero, the
  rounding mode (including round-toward-zero), BLAS precision, and the entrywise inequality
  |fl(AB) − AB| ≤ γ_n|A||B| for one BLAS and one sparse product of dimension 256 (graded rows, 48 entries compared with
  exact integer arithmetic; a Strassen-type product fails it) in the running process; a failed probe
  downgrades every CERTIFIED floating-point statement to INCONCLUSIVE and the certificate records which
  probe failed (`arithmetic.runtime_probe`).
- *Checked on the input (since 3.2.0.dev0)*: the standard-model bounds other than the Theorem 1 radius (inertia
  backward errors, Rayleigh quotients, Kato–Temple arithmetic) require every nonzero operand to have magnitude at
  least 2⁻⁹⁰⁰. `certify()` scans the claimed eigenvalues, the eigenvector entries, the operator's stored entries
  (or, matrix-free, its norm bound and a probe matvec) and the model shift. A finding makes S2 and the statements
  that rest on it INCONCLUSIVE with reason code `UNDERFLOW_RISK`. `Options(underflow_check=False)`
  (`--assume-no-underflow`) assumes the hypothesis instead; the choice is recorded in
  `scope.options.underflow_check` and `arithmetic.underflow_check`.
- *Not needed for the Theorem 1 radius (since 3.2.0)*: the radius and the cluster bound are evaluated under the
  underflow-tolerant model (additive terms of order 10⁻¹⁶⁰; `docs/proofs/int05_underflow.md`), so the radii,
  residual bounds and the intermediate quantities of that bound are no longer scanned (INT-05, closed).
- *Not checked*: that every product the bounds form satisfies the γ_n bounds; the probe tests one product of each
  kind. It is the standard assumption for reference and vendor BLAS; the certificate names it under `arithmetic.assumptions`.

S6 makes none of these assumptions: it works in integer arithmetic on a scaled copy of the spec operator.

## What is not claimed

Every certificate lists these under `not_verified`:

- that the `ModelSpec` is the Hamiltonian the authors intend — only "producer operator equals the spec" is
  checked. A spec written from the paper, independently of the solver's input, is what makes S1 meaningful;
- correctness of the producer's code in general — only this result is checked;
- an interval-arithmetic proof, unless S6 ran: the bounds rely on the standard model;
- anything outside the certified window (S3), and completeness at all for a `subset` claim;
- eigenvector subspaces of isolated pairs beyond their residuals (unless `eigenspaces="all"`);
- entanglement entropies, dynamical response, time evolution, level statistics, finite-size
  extrapolations and phase boundaries: standing out-of-scope quantities, each with a reason code in
  `scope.out_of_scope` ([scope matrix](SCOPE_MATRIX.md)). The 3.2 tools `levelstats`, `crossing` and
  `extrapolate` derive records from certificates after the fact; an extrapolated value is never certified.

A radius is a bound, not an error estimate: the true eigenvalue is within it, and it is typically some
orders of magnitude larger than the solver's actual error.

## Run-stack values

Statuses and integer evidence (counts, degeneracies, numbers of missing eigenvalues) are the claims of a
certificate, and two correct runs on different machines agree on them. Floating-point evidence — radii,
residual bounds, gap bounds, model shifts, backward errors, timings — depends on the *run stack*
(operating system, BLAS, library versions, memory cap mechanism) and may differ in its digits between
runs; each value is a valid bound for the run that produced it. Quote such numbers from the certificate
you have, with the environment it records (`environment`: versions, source hash, git commit), and
compare two runs with `experiments/compare_runs.py`, which separates statuses and counts (strict) from
run-stack values (compared by digits, with explained differences). The evidence run of 3.1.0 is described
in `docs/results/RESULT_evidence_run_3.1.0.md`.

## The evidence behind the theory

Every statement that is not quoted from the literature is proved in a document of `docs/proofs/`. The Status line of
the document names the evidence (project rule D-62, `docs/project/decisions/06_d62_verified_derivations.md`): a run
record of a script that tests the statement against exact or high-precision arithmetic and detects planted errors, an
independent re-derivation written before the proof was read, and a review round. The evidence is automated: it was not
produced by a named person, and the Status lines say so. A later change of a statement, a proof or the code that
implements it ends the status until the evidence is renewed, and `tests/test_d62_records.py` enforces this.

The classical results (Theorem 1 in exact arithmetic, Theorem 3, Lemma 4, the Davis–Kahan theorem) are cited in
[theory.md](theory.md); the documents prove the forms the code uses, with their rounding.
