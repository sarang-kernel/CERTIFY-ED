# Changelog part: fix/records-3.4

Entries for the section of the next version in `CHANGELOG.md`, in its bullet style. They are in a code block so that
the house-style check of `docs/project` (no list lines) passes; the bullets are copied as they stand.

```markdown
- The reasons of S4, S7 and S8 for a claim with eigenvectors that holds a non-finite value (NaN or an infinity in a
  value, its imaginary part or an eigenvector entry) are true now: S4, S8 and, for a `lowest` or `all` claim, S7 are
  NOT_CHECKED with the existing code `NOT_APPLICABLE` ("the statement does not apply to this input"), where 3.3.1.dev0
  gave S4 and S8 `NEEDS_EIGENVECTORS` ("the claim has eigenvalues only", false for such a claim) and S7
  `NEEDS_WHOLE_SPECTRUM`. `NOT_APPLICABLE` is the code the variational records already give a trial state with
  non-finite entries; S2, S3 and S6 stay INCONCLUSIVE without a code, and an eigenvalue-only claim keeps
  `NEEDS_EIGENVECTORS`. A fourth record change: S4 narrowed by the user (`eigenspaces='none'`) of a claim with
  eigenvectors is `NARROWED_BY_USER` also when no enclosure was formed, where 3.3.1.dev0 said `NEEDS_EIGENVECTORS`;
  this is so for a claim with a non-finite value and for a finite claim with eigenvectors whose S2 formed no
  enclosure (S2 INCONCLUSIVE with FP_GUARD_RANGE: a dimension, row width or normed length above 2^26), and a test
  covers each case. `diagnostics.next_action` gives the NOT_APPLICABLE statements the action that fixes the
  producer's output. No reason code is added; a code of its own is proposed in `docs/rfcs/0001-schema-2.2.md`
  (`tests/test_records_3_4.py`).
- Known issue of 3.4.0: certificates that the 2.1 schema rejects. The certificate schema stays 2.1: a test checks that
  `schema/certificate-2.1.schema.json` keeps every key and value of the file of the 3.3.0 release (a copy is in
  `tests/fixtures/`; only new optional fields and definitions and other description text are allowed), and in five
  cases the writer writes a value that it does not accept: a non-finite claimed value (`"nan"`, `"inf"`, `"-inf"` in
  `claim.eigenvalues`), the enclosure methods `existence-only` (for example with a zero claimed vector) and
  `estimate`, `claim.accuracy_target` `"inf"`, and a null `subject.operator.norm_upper_bound`. `Certificate.load`
  with the default validation refuses such a certificate; `Certificate.load(path, validate_schema=False)` reads it and
  still checks the hashes. `certify-ed verify` prints `integrity: FAILED (certificate does not conform to ...)` for
  it, a schema refusal and not a hash failure, and `statement`, `crossing`, `levelstats`, `extrapolate` and
  `variational --gap-certificate` stop with the same error; no command-line switch skips only the schema check
  (`docs/limitations.md`). RFC 0001 (schema 2.2, status proposed) admits these values; it is announced with this
  release, its comment period of two weeks runs from the release date, and it is decided for 3.5.0. Ten certificates
  written at 8a60887 are stored in `tests/fixtures/certificates_2_1/`: six load under the default validation, and
  the four of the known issue load with the workaround. `docs/schema.md` now lists the seven reason codes that 3.2 and
  3.3 added within 2.1.
- Producer bundles record dropped imaginary parts. `write_bundle` writes complex eigenvalues with finite nonzero
  imaginary parts as their real parts, as before, and now records what it dropped in the new `meta.json` field
  `dropped_imaginary_parts` (`count`, `max_abs`; `schema/producer-bundle-1.0.schema.json`, an optional field).
  `read_bundle` checks the field (FormatError when it is malformed; an integral float count such as 2.0, which the
  bundle schema accepts, is read as the integer) and passes it to the new `Claim.dropped_imaginary_parts`;
  `certify` writes it into the claim record with the source "declared by the producer". A record computed from
  complex values given to `certify` takes precedence. New reference bundle `conformance/reference/complex-values/`
  with the imaginary parts 2^-50 and -2^-48.
- Packaging: `"mpmath>=1.2"` is in the `test` and `dev` extras (four test files use it for high-precision references
  and skipped those tests without it). The container recipes install hypothesis and threadpoolctl too (the test extra
  names threadpoolctl from wave 8 on); the test and quick-reproduce jobs of CI and the nightly mutation job install
  `.[all,test]` and the verifier job `.[test]`. `tests/test_packaging.py` checks the container recipes against
  `pyproject.toml`, that every workflow step that runs pytest or the mutation harness comes after an install of the
  test extra, and that every editable install of a workflow names it. The conda recipe runs no test of the suite and
  is unchanged.
- `tests/test_whole_spectrum.py`: the comparison of the recorded radii (dimension 252) uses a tolerance derived from
  the floating-point accounting of Theorem 1 (twice the norm of the entrywise error bound E of the residual, plus
  1e-12 relative) instead of 1e-12 relative plus 1e-16 absolute. Neither earlier margin was derived: differences of
  up to 2e-19 between BLAS thread counts (there is no iterative solver in this test, and runs with one thread count
  agree bit for bit) exceed the relative-only 1e-12 comparison that failed once, and the 1e-16 absolute term was
  three times the 2.9e-17 seen across stacks; the old tolerance passes at every thread count tried.
- `pytest --perf` takes the baseline file from the environment variable `CERTIFY_ED_PERF_BASELINE` when it is set.
  `docs/results/RESULT_perf_baseline_3.4.md` records where its limits come from (round margins set in 3.3.0 and a
  baseline copied from the 3.2.1 run) and a run on the loaded release machine in which three of four points took
  2.6 to 3.6 times the baseline and failed the time limit, while memory stayed within one percent of it. A baseline
  of the Linux host, recorded on four pinned cores with five repeats (the smallest run per point), is committed as
  `tests/fixtures/perf_baseline_linux.json`; three idle checks, one with a busy loop on each core (at most 0.80 of a
  time limit) and one against the Windows baseline passed (`docs/results/perf_linux_20261209/`). The limits were
  checked against it, not re-derived from its spread.
- Lean: `checkLowest` in `lean/CertifyCore/Kernel/Defs.lean` tests exact symmetry of the decoded matrix and `pairOK`
  the length and a nonzero squared norm of each vector, as `cecheck` does. `checkLowest_theorem1` and
  `checkLowest_S2` no longer take `symOK` and `vecOK` as hypotheses (`symOK_of_checkLowest`, `vecOK_of_checkLowest`).
  The first is equivalent to before; the second, which did not assume symmetry, now assumes it through `checkLowest`,
  a stronger premise for an asymmetric decoded matrix (which the checker now rejects) with the same conclusion. The
  unbuilt draft `lean/Drafts/LeanProduct/RefineResidual.lean` is marked as superseded, and
  `lean/CertifyCore/Kernel/Controls.lean` holds an asymmetric matrix, a zero vector and a vector of the wrong length
  that the checks of 3.3.1.dev0 accept and the new ones reject (each of the three tests, removed, fails its control).
  The theorems that mention the changed checks are new terms, so their levels rest on checks of the new terms
  (`lean/results/records_3_4.json` and `lean/results/records_3_4/`: build and axiom audit of 3 December 2026 at
  d0ff608; second checks of 9 December 2026 on the Linux host, where the three mutants of `Defs.lean` failed to build,
  `leanchecker --fresh` replayed each of the modules `CertifyMathlib.Refine.Inertia`, `.Residual`, `.Small`,
  `CertifyCore.Kernel.Small` and `.Controls` with its imports, with exit code 0, and nanoda accepted `pairOK_theorem1`
  and `pairOK_theorem1_shift_rad`): those two are K2 and the other changed or new terms K+, each on the fresh replay of
  its own module, which the record names.
  `docs/lean/VERIFICATION_REPORT.md` is generated from these records again (`tools/make_verification_report.py`,
  which gains `--check`; `tests/test_verification_report.py` fails when the committed report differs), and
  `docs/lean/LEAN_PRODUCT.md` gives the same levels.
```
