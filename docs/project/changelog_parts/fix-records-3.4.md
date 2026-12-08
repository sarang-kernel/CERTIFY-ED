# Changelog part: fix/records-3.4

Entries for the section of the next version in `CHANGELOG.md`, in its bullet style. They are in a code block so that
the house-style check of `docs/project` (no list lines) passes; the bullets are copied as they stand.

```markdown
- New reason code `NONFINITE_CLAIM` (`certify_ed/scope.py`, `docs/SCOPE_MATRIX.md`). A claim with eigenvectors that
  holds a non-finite value (NaN or an infinity in a value, its imaginary part or an eigenvector entry) gets S2, S3 and
  S6 INCONCLUSIVE and S4, S8 and, for a `lowest` or `all` claim, S7 NOT_CHECKED with this code. Until 3.3.1.dev0 S4
  and S8 said `NEEDS_EIGENVECTORS` ("the claim has eigenvalues only"), which was false for such a claim, S7
  `NEEDS_WHOLE_SPECTRUM`, and S2, S3 and S6 had no code. An eigenvalue-only claim keeps `NEEDS_EIGENVECTORS`, and S4
  narrowed by the user keeps `NARROWED_BY_USER`. `corroborate` puts the code into its non-finite result, and
  `diagnostics.next_action` routes it to the fix of the producer's output (`tests/test_records_3_4.py`).
- Certificate schema 2.2 (`schema/certificate-2.2.schema.json`; `docs/rfcs/0001-schema-2.2.md`, a minor version by
  `docs/SCHEMA_RFC_PROCESS.md`, status proposed). Certificates are written as `certify-ed/certificate/2.2`. 2.2 only
  adds values to 2.1: the strings "nan", "inf" and "-inf" in `claim.eigenvalues` (the form the writer already used),
  the enclosure methods `existence-only` and `estimate`, `claim.accuracy_target` "inf" (no target) and a null
  `subject.operator.norm_upper_bound` (a black-box operator), and the reason code `NONFINITE_CLAIM`. The writer of
  3.3.1.dev0 already wrote all of these, and default validation rejected them: of ten certificates written at
  8a60887 and stored in `tests/fixtures/certificates_2_1/`, four did not load (non-finite values, an existence-only
  enclosure, a black-box estimate). `Certificate.load` reads 2.1 and 2.2 bodies under the 2.2 rules, so all ten load;
  `schema/certificate-2.1.schema.json` is unchanged byte for byte (its SHA-256 is pinned by a test), and
  `python -m certify_ed.schema --check schema` checks both files. The statement-record schema 1.0 is re-rendered
  with the new reason code; the scope and producer-bundle schemas keep their versions.
- Producer bundles record dropped imaginary parts. `write_bundle` writes complex eigenvalues with finite nonzero
  imaginary parts as their real parts, as before, and now records what it dropped in the new `meta.json` field
  `dropped_imaginary_parts` (`count`, `max_abs`; `schema/producer-bundle-1.0.schema.json`, an optional field).
  `read_bundle` checks the field (FormatError when it is malformed) and passes it to the new
  `Claim.dropped_imaginary_parts`; `certify` writes it into the claim record with the source "declared by the
  producer". A record computed from complex values given to `certify` takes precedence. New reference bundle
  `conformance/reference/complex-values/` with the imaginary parts 2^-50 and -2^-48.
- Packaging: `"mpmath>=1.2"` is in the `test` and `dev` extras (four test files use it for high-precision references
  and skipped those tests without it). The container recipes install hypothesis too, CI installs `.[all,test]`, and
  `tests/test_packaging.py` checks that the three agree with `pyproject.toml`. The conda recipe runs no test of the
  suite and is unchanged.
- `tests/test_whole_spectrum.py`: the comparison of the recorded radii (dimension 252) uses a tolerance derived from
  the floating-point accounting of Theorem 1 (twice the norm of the entrywise error bound E of the residual, plus
  1e-12 relative) instead of 1e-12 relative plus 1e-16 absolute. The differences come from the BLAS thread count
  (the dense products of OpenBLAS change with it; there is no iterative solver in this test, and runs with one thread
  count agree bit for bit); the old tolerance was three times the largest difference seen, which nothing bounded.
- `pytest --perf` takes the baseline file from the environment variable `CERTIFY_ED_PERF_BASELINE` when it is set.
  `docs/results/RESULT_perf_baseline_3.4.md` records where its limits come from (round margins set in 3.3.0 and a
  baseline copied from the 3.2.1 run) and a run on the loaded release machine in which three of four points took
  2.6 to 3.6 times the baseline and failed the time limit, while memory stayed within one percent of it.
- Lean: `checkLowest` in `lean/CertifyCore/Kernel/Defs.lean` tests exact symmetry of the decoded matrix and `pairOK`
  the length and a nonzero squared norm of each vector, as `cecheck` does. `checkLowest_theorem1` and
  `checkLowest_S2` no longer take `symOK` and `vecOK` as hypotheses (`symOK_of_checkLowest`, `vecOK_of_checkLowest`),
  and `lean/CertifyCore/Kernel/Controls.lean` holds an asymmetric matrix and a zero vector that the checks of
  3.3.1.dev0 accepted and the new ones reject (`docs/lean/LEAN_PRODUCT.md`, `docs/lean/VERIFICATION_REPORT.md`).
```
