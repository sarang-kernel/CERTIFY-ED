# Changelog part of `feat/wave8-small` (roadmap H-06, B-09, G-10, F-02)

The lines below go into CHANGELOG.md under the 3.4.0 heading when the branch is merged. They are kept in a code
block because the documentation lint refuses list lines in docs/project; the block is copied as it stands.

```markdown
### Wave 8 track (roadmap H-06, B-09, G-10, F-02; `feat/wave8-small`)

- Every certificate records the environment it was made in (H-06): `environment.capture`, a record of schema
  `certify-ed/environment/1.0` with the interpreter (version, implementation, compiler, build), the versions of
  certify_ed, NumPy, SciPy, python-flint and FLINT, mpmath, QuSpin, h5py, matplotlib, jsonschema and threadpoolctl,
  the BLAS and LAPACK of NumPy and SciPy (build and runtime, with thread counts), NumPy's CPU features, the result of
  the floating-point probe, the CPU model, the operating system, the memory-cap mechanism, the thread and CPU-feature
  environment variables and the package record; `capture_sha256` is the SHA-256 of its canonical JSON. It is built
  once per process (about 1 ms per later certificate). A capture that fails leaves `capture` null and the exception
  type in `capture_error` (not its message, which can hold a path); the certificate is still written. `environment`
  also gains `package_hash` and writes `distribution_sha256`, reserved and null since 3.1. These are optional fields
  of certificate schema 2.1: new optional fields need no RFC and no version bump (first row of the table of
  `docs/SCHEMA_RFC_PROCESS.md`), and `docs/rfcs/0002-environment-capture.md` is kept as their design record.
- `certify-ed env` prints the record (`--record` as JSON); `certify-ed env --check FILE [--json]` compares the record
  of a certificate, a run manifest or a bare record with the running environment and sorts each difference into
  "may change results" or "does not change results" (`envcapture.RULES`; a path no rule names may change results,
  among them a library the rules do not list). Exit 0: same environment or harmless differences; 1: a difference
  that may change results; 2: no record, unreadable file, or a certificate whose body hash does not match. The
  installed files decide whether the code is the same: a change of `content_sha256` or `content_mismatches` may
  change results, and two archives of equal content count as the same code. A change of the core count may change
  results unless both records carry the run-time thread counts (threadpoolctl), since the default thread count of
  BLAS and OpenMP follows the cores. A certificate written before 3.4.0 is compared on the fields of its
  `environment` block that map to the record only. The experiment runner writes the record into each run's
  `environment.json`, and the D-04 comparison of worker records leaves out `capture_sha256` and the memory cap,
  which the workers set themselves.
- The package hash (B-09): `package.hash` is the SHA-256 of the archive pip installed from (its `direct_url.json`)
  when the installed files match the archive's `RECORD`, else `content_sha256`, the SHA-256 over the installed files
  listed in `RECORD` as they are on disk (byte code excluded; also when files were changed after the install, while
  `distribution_sha256` still names the archive), else the source hash of a checkout. `packaging/make_sbom.py`
  writes the CycloneDX 1.5 SBOM of a release (`certify_ed-X.Y.Z.cdx.json`: the sdist and wheel with their SHA-256,
  the content hash of the wheel, the runtime dependencies with scope required or optional per extra; the test and
  dev extras are left out; serial number and timestamp are fixed by the hashes and SOURCE_DATE_EPOCH) and
  `PACKAGE_HASHES` (sha256sum lines and a `content:<wheel>` line, which `packaging/SIGNING.md` says how to check
  apart from the archive lines). The SBOM of 3.3.1.dev0 is valid against the CycloneDX 1.5 JSON schema. On the
  Windows workstation a wheel built from the git tree and a wheel rebuilt from the sdist differ in archive hash and
  agree in content hash (84 files). `packaging/SIGNING.md` and `packaging/RELEASE_CHECKLIST.md` sign the SBOM and the
  hash file with the archives and check the installed package hash in a fresh environment.
- Benchmark page (G-10): `experiments/g10_benchmarks.py` writes `docs/results/BENCHMARKS.md` and, with `--record`,
  its numbers (`docs/results/g10_benchmarks_20261208.json`): six E3 points (the Heisenberg chain with J2 = 0.2 in
  Sz = 0, the transverse-field Ising chain, the t-V chain at half filling; N = 8 and 12). The certify-ed radius is
  7.78 to 16.6 times the upper end of Arb's 128-bit ball (largest over the claimed pairs), every certify-ed radius is
  at least the lower end of Arb's ball, and mpmath at 50 digits agrees with Arb to the printed digits. Arb's
  eigenvalue enclosures (acb_mat.eig with multiple=True, up to 1024 bits) ran up to dimension 256: they enclosed the
  Heisenberg chain of 8 sites (largest multiplicity 2; actual error in [4.88e-15, 6.66e-15]) and did not isolate the
  t-V chain of 8 sites (multiplicity 4, 9.4 s) or the transverse-field chain of 8 sites (dimension 256,
  multiplicity 16, 1286 s). VERSOFT and INTLAB are MATLAB toolboxes and are not compared.
- File readers of other ED codes (F-02): the ALPS reader is tested on output files of ALPS 3.0.0 (`fulldiag` and
  `sparsediag`, a periodic chain of 8 sites, `tests/fixtures/ed_codes_real/alps` with PROVENANCE.md); it keeps the
  quantum numbers as written (text in 3.0.0) and reads `/parameters` (`read_alps_parameters`). ALPS 3.0.0 wrote no
  eigenvectors or basis tables with `SAVE_EIGENVECTORS = 1`. The DiagHam reader follows its writer code: the column
  names come from the last `#` line before the data that has one name per column (a spectrum file of
  GenericPeriodicSpinChain, with its comment line first, lost its names before), the energy is the column named `E`
  (with `<H>` written after it, the last column was read before; without a names line the last column is still
  taken), `read_diagham_spectrum` returns the index as `energy_column`, `producer.quantum_numbers` holds the columns
  before it (it held `E` too when `<H>` followed), and vectors with 2^31 components or more (int -1, then an 8-byte
  dimension) are read. SPINPACK gains `layout="output"` for the `eigenvals=` and `E0=` result lines as printed in
  its documentation (with wrapped lists and `nud=` sectors, `claim_from_spinpack(sector=)`), tested on those lines
  (`tests/fixtures/ed_codes_real/spinpack_doc`, with the sha256 of the files and of their sources). HPhi, DiagHam
  and SPINPACK could not be built on the Linux host, so their readers are tested against the documented format and
  the writer code only; `docs/integrations/ed_codes.md` lists what each reader was checked against.
```
