# Limitations

What a certificate cannot do, where the statements stop, and the known issues of this version.

## Sizes

| statement | limit | what happens above it |
|---|---|---|
| S1 reference matrix | `Options.reference_max_dim` = 2²² states (full space or U(1) block); the Kronecker cross-check up to `kron_cross_check_max_dim` = 2¹⁴ | no stored reference: S1 compares by probes where it can, the operator is applied matrix-free from the spec |
| S3, S8 inertia counts | `Options.inertia_max_dim` = 60 000 (one dense or sparse LDLᵀ per probe shift, 2n² entries dense) | NOT_CHECKED with `SIZE_LIMIT`; raise the limit if the factorization fits |
| S6 exact re-check | `Options.exact_max_dim` = 4 000 (exact integer matrix and residuals; needs python-flint) | NOT_CHECKED with `SIZE_LIMIT` |
| S2 cluster Gram matrix | `enclosure.EXACT_GRAM_BUDGET` = 2 × 10⁷ entries of n·g(g+1)/2 | the accurately rounded Gram entries are replaced by the γ_n bound (wider η) |

Whole-spectrum claims (`kind="all"`, S7) need every eigenvector, so they are bounded by what the producer
can store, a few thousand states in practice.

Eigenvectors that do not fit in memory (3.2, roadmap A-06): pass them as a numpy memmap or an h5py dataset;
`certify()` reads them in column blocks and the certificate is identical to the in-memory one. This needs a
sparse or spec operator: a dense operator is applied in one BLAS call (its `gemm` is not invariant under
column blocking), so the vectors are then read whole, which is no restriction since a dense `n x n` operator
is larger than `n x k` vectors. The inertia counts of S3/S8 (`lowest`, `window`) still factorize the stored
matrix in memory, dense (about 9.5 n^2 entries of workspace) or sparse (SuperLU fill); `certify-ed plan`
predicts both (`docs/cookbook/streaming_vectors.md`).

## NOT_CHECKED under budgets and memory caps

`Options(budget_seconds=..., budget_mb=...)` turns statements that would exceed a budget into NOT_CHECKED
(`BUDGET_TIME`, `BUDGET_MEMORY`) before they start; a `MemoryError` during S1's reference build and an
inertia count that is not attempted to completion are reported the same way (the statement says what was
not attempted and why). Under an operating-system memory cap the outcome of a borderline S3 can differ
between machines: the 3.1.0 evidence run certified a 4 × 4 J2 = 0.5 completeness check that the Linux run
left NOT_CHECKED, because a Windows job object counts committed memory where RLIMIT_AS counts address
space (`CHANGELOG`, 3.1.0). Neither outcome is wrong; a NOT_CHECKED statement is not a claim. Since 3.2.2 a
factorization whose predicted peak exceeds the memory left under such a cap is not started when no
`budget_mb` is given (`docs/presets.md`, rules); the prediction is the fill model of `certify_ed.cost`, so a
factorization it overestimates is NOT_CHECKED although it would have fitted.

## The exact layer

S6 re-derives S2 radii and the S3 count in integer arithmetic for `lowest` claims with a spec, eigenvectors
and dimension at most `exact_max_dim`; for symmetry-adapted claims use `exact_recheck_sector_lowest`
directly. It needs python-flint and its mathematics (§7 of [theory.md](theory.md)) is marked UNVERIFIED.
`window`, `all` and `subset` claims have no exact path (`UNSUPPORTED_CLAIM`).

## Matrix-free producers

Without a spec, nothing bounds the rounding inside the producer's `matvec`: S2 is INCONCLUSIVE with
estimates only, and S3, S8 are NOT_CHECKED (`NEEDS_MATRIX`). With a spec, S1 compares on random probes and
the radii refer to the spec operator; the probe comparison is agreement on a few random vectors, not an
entrywise identity. See the [matrix-free cookbook page](cookbook/matrix_free.md).

## What the theory does not cover

Entanglement entropies, dynamical response, time evolution, level statistics, finite-size extrapolation
and phase boundaries are out of scope with reason codes (`NOT_IMPLEMENTED`, `OUT_OF_SCOPE_DYNAMICS`,
`OUT_OF_SCOPE_EXTRAPOLATION`); the [scope matrix](SCOPE_MATRIX.md) names what each would need. Since 3.2
three tools read saved certificates without adding a statement: `certify-ed levelstats` (interval r-ratios
and spacing histograms of a counted whole spectrum; the unfolding is declared, not certified),
`certify-ed crossing` (orders two certified eigenvalue intervals when they do not overlap) and
`certify-ed extrapolate` (a report whose fitted limit is explicitly not certified).

## Known issues

From the CHANGELOG (ids INT-xx; D-57):

- **INT-01 — resolved conservatively in 3.2.0.dev0.** The no-underflow hypothesis was stated and not enforced
  in 3.1.0. It is now checked on the inputs and on the reported radii and residual bounds
  (`UNDERFLOW_RISK`); `Options(underflow_check=False)` restores the 3.1.0 behaviour and records that it did.
- **INT-02, INT-03 — fixed (`fix/3.1.1`, merged).** A validator for the scope block; exported radius
  arrays rounded upward.
- **INT-04 — documentation.** The manuscript's Appendix A described the floating-point accounting of the
  Theorem 1 radius differently from the code; [theory.md](theory.md) §2 now has the code-facing list and
  the appendix is to be rewritten from it. The code's bound was sound throughout.
- **INT-05 — closed in 3.2.0.** The intermediate quantities of the Theorem 1 bound (the residual vectors and the
  entrywise rounding bound) fall below 2⁻⁹⁰⁰ for routine LAPACK output, where eigenvectors carry entries of
  order 10⁻²⁶⁵ that are numerical zeros of a symmetry sector. Since 3.2.0 the Theorem 1 radius and the cluster bound
  are evaluated under the underflow-tolerant error model (Higham 2002, eq. 2.6; `docs/proofs/int05_underflow.md`):
  the norm bounds and the residual bound carry additive terms of order 10⁻¹⁶⁰, so these quantities no longer need the
  2⁻⁹⁰⁰ hypothesis and are no longer scanned. The other standard-model bounds keep it, and the inputs are scanned
  for it (INT-01).
- **The moments (3.3.0; 3.4.0).** Since 3.4.0.dev0 the bounds of M1 and M5 are evaluated one step up per operation
  with additive terms for the products that underflow, and hold for intermediate quantities of any magnitude
  (`docs/proofs/moments_underflow.md`, UNVERIFIED until Sarang's check); the scan of the bounds h_k is removed. M2, M3
  and M6 keep the 2⁻⁹⁰⁰ hypothesis for their intermediate quantities; the inputs X, H, O are scanned, which checks it
  only in part (O = 2⁻⁶⁰⁰Ô passes the scan while the entries of O² underflow); see the open items.
- **The state set and Hypothesis H in S1 (3.4.0).** S1 tests that the declared model does not leave the producer's
  basis (the leak) and that it is Hermitian (Hypothesis H of Appendix A) only where it builds a stored reference for
  that basis. On the paths without one (the matrix-free spec operator, D-02, and the matrix-free reference above
  `reference_max_dim`) neither is tested: for a spec that does not conserve the basis the statements then concern the
  spec operator compressed to it, not the declared model, and the statements rest on Hypothesis H, which is then
  assumed (the model shift of the reference above `reference_max_dim` bounds the distance to the declared model only
  under it). For a sector claim whose full reference the caller supplies (`check_model_fidelity(...,
  H_full_ref=...)`), S1 tests neither the leak, nor Hypothesis H, nor that this matrix is CERTIFY-ED's build of the
  spec; the model shift it reports bounds the distance of CERTIFY-ED's build of the full space from the declared
  model, not that of the caller's matrix, and the lift to the full operator then concerns the caller's matrix. See
  `docs/project/failures/05_open_items.md` and `docs/proofs/appA_model-shift.md`.
- Certificates made with 3.2.0.dev0 are not comparable by `source_hash` with the 3.1.0 evidence run (the
  computational source changed); a version the paper cites needs its own full run (D-44).
- **Certificates that the 2.1 schema rejects (3.4.0; `docs/rfcs/0001-schema-2.2.md`).** In five cases the writer of
  3.4.0 writes a value that `schema/certificate-2.1.schema.json` does not accept, so `Certificate.load(path)` with the
  default validation (when jsonschema is installed) raises `SchemaValidationError`: a non-finite claimed value (written
  `"nan"`, `"inf"` or `"-inf"` in `claim.eigenvalues`); an enclosure of method `existence-only` (overlapping Theorem 1
  intervals without a cluster bound, for example with a zero claimed vector or with claimed vectors scaled by about
  1e-170); an enclosure of method
  `estimate` (a black-box operator, residuals without a rounding bound); `claim.accuracy_target` `"inf"` (no
  target); a null `subject.operator.norm_upper_bound` (a black-box operator). The statements and the hashes of such a
  certificate are those of any other; only the schema check fails. The commands that load a certificate fail on it
  in the same way: `certify-ed verify` prints `integrity: FAILED (certificate does not conform to
  certify-ed/certificate/2.1: ...)` and exits with code 1 although both hashes are intact (a schema refusal, not a
  hash failure), and `certify-ed statement`, `crossing`, `levelstats`, `extrapolate` and `variational
  --gap-certificate` stop with `SchemaValidationError`. Workaround: `Certificate.load(path, validate_schema=False)` in
  Python, which still checks the hashes. In 3.4.0 no command-line switch skips only the schema check: `--no-verify`
  skips the hash checks of those commands but not the schema check, and that of `verify` skips the whole integrity
  check. RFC 0001 proposes schema 2.2, which
  admits these values; it is announced with 3.4.0 and decided for 3.5.0. Examples are stored in
  `tests/fixtures/certificates_2_1/` (`nonfinite_nan`, `nonfinite_inf`, `existence_only`, `blackbox_estimate`).
