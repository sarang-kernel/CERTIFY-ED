# Changelog part of `feat/wave8-small` (roadmap H-06, B-09, G-10, F-02)

The lines below go into CHANGELOG.md under the 3.4.0 heading when the branch is merged. They are kept in a code
block because the documentation lint refuses list lines in docs/project; the block is copied as it stands.

```markdown
### Wave 8 track (roadmap H-06, B-09, G-10, F-02; `feat/wave8-small`)

- Every certificate records the environment it was made in (H-06): `environment.capture`, a record of schema
  `certify-ed/environment/1.0` with the interpreter (version, implementation, compiler, build), the versions of
  certify_ed, NumPy, SciPy, python-flint and FLINT, mpmath, QuSpin, h5py, matplotlib, jsonschema and threadpoolctl,
  the BLAS and LAPACK of NumPy and SciPy (build configuration, and with threadpoolctl the run-time BLAS pools of NumPy
  and SciPy with their thread counts, read after importing numpy and scipy.linalg), every other thread pool apart
  (`blas.other_runtime`, keyed by `user_api:prefix`, such as the OpenMP runtimes that QuSpin's dependencies load or
  the pool of SciPy's Matrix Market reader), NumPy's CPU features, the result of the floating-point probe, the CPU
  model, the operating system, the memory-cap mechanism, the thread and CPU-feature environment variables and the
  package record; `capture_sha256` is the SHA-256 of its canonical JSON. Two processes in the same environment give
  the same record except `blas.other_runtime`, which lists the pools of the libraries a process has loaded: a library
  imported between two captures changes that field and `capture_sha256`, and the check rates the change as harmless.
  The static parts (interpreter, operating system, CPU, library versions, a distribution's package hash) are read
  once per process; the thread pools, the BLAS build configuration, the CPU features, the memory cap and the thread
  variables on every capture. On the Windows workstation a later capture took a median of 4.7 ms with threadpoolctl
  and 1.0 ms without (20 captures each, the source fingerprint of a checkout not included). A capture that fails
  leaves `capture` null and the exception type in `capture_error` (not its message, which can hold a path); the
  certificate is still written. `environment` also gains `package_hash` and writes `distribution_sha256`, reserved
  and null since 3.1. These are optional fields of certificate schema 2.1: new optional fields need no RFC and no
  version bump (first row of the table of `docs/SCHEMA_RFC_PROCESS.md`), and `docs/rfcs/0002-environment-capture.md`
  is kept as their design record. The closed vocabularies of the record (memory-cap mechanism, byte order, how the
  package was installed, hash kinds, the record's id) are named in `docs/SCHEMA_RFC_PROCESS.md`: a new value of one
  of them falls under the row of new enumeration values.
- `certify-ed env` prints the record (`--record` as JSON); `certify-ed env --check FILE [--json]` compares the record of
  a certificate, a run manifest or a bare record with the running environment and sorts each difference into "may change
  results" or "does not change results" (`envcapture.RULES`; a path no rule names may change results, among them a
  library the rules do not list). Exit 0: same environment or harmless differences; 1: a difference that may change
  results; 2: no record, unreadable file, or a certificate whose body hash does not match. The installed files that
  `RECORD` lists decide whether the code is the same: a change of `content_sha256` or `content_mismatches` may change
  results, and two archives of equal content count as the same code. A record of a checkout with uncommitted changes
  (`package.source_dirty` true in either record) may change results, since the source hash of a checkout is taken from
  the git index. A change of the core count may change results unless both records carry the run-time thread counts of
  the BLAS pools (threadpoolctl), since the default thread count follows the cores. A pool of `blas.other_runtime`
  present in one record only does not change results; a changed thread count of a pool present in both may. A record
  made without thread inspection against one made with it exits with 1 (the BLAS thread counts cannot be compared; the
  other pools, unknown on one side, do not change results). A certificate written before 3.4.0, or one whose capture
  failed (the report then names its `capture_error`), is compared on the fields of its `environment` block that map to
  the record only. `certify-ed env --record` takes the record before it imports the optional libraries, so it prints the
  record a certificate made in the same environment carries, and exits with 2 when the capture fails. The experiment
  runner writes the record into each run's `environment.json` (the exception type only when the capture fails), and the
  D-04 comparison of worker records leaves out `capture_sha256`, the memory cap, which the workers set themselves, and
  the thread pools other than the BLAS (the capture's `blas.other_runtime` and the entries of the environment's `blas`
  list that are not a BLAS), which depend on the libraries a process loaded.
- The package hash (B-09): `package.hash` is the SHA-256 of the archive pip installed from (its `direct_url.json`)
  when the installed files match the archive's `RECORD`, else `content_sha256`, the SHA-256 over the installed files
  listed in `RECORD` as they are on disk (byte code excluded; also when files were changed after the install, while
  `distribution_sha256` still names the archive), else the source hash of a checkout. Only the files `RECORD` lists
  are read: a file added to the installed package folder later is not part of the hash (`docs/schema.md`).
  `packaging/make_sbom.py` writes the CycloneDX 1.5 SBOM of a release (`certify_ed-X.Y.Z.cdx.json`: the sdist and
  wheel with their SHA-256, the content hash of the wheel, the runtime dependencies with scope required or optional
  per extra; the test and dev extras are left out; serial number and timestamp are fixed by the hashes and
  SOURCE_DATE_EPOCH) and `PACKAGE_HASHES` (sha256sum lines and a `content:<wheel>` line, which
  `packaging/SIGNING.md` says how to check apart from the archive lines). The SBOM of 3.3.1.dev0 is valid against the
  CycloneDX 1.5 JSON schema. On the Windows workstation a wheel built from the git tree and a wheel rebuilt from the
  sdist differ in archive hash and agree in content hash (84 files). `packaging/SIGNING.md` and
  `packaging/RELEASE_CHECKLIST.md` sign the SBOM and the hash file with the archives and check the installed package
  hash in a fresh environment. The test and dev extras gain threadpoolctl, so that the tests run the thread-pool
  paths.
- Benchmark page (G-10): `experiments/g10_benchmarks.py` writes `docs/results/BENCHMARKS.md` and, with `--record`,
  its numbers (`docs/results/g10_benchmarks_20261208.json`): six E3 points (the Heisenberg chain with J2 = 0.2 in
  Sz = 0, the transverse-field Ising chain, the t-V chain at half filling; N = 8 and 12). It compares the Theorem 1
  radius ||A x - mu x|| / ||x|| of each claimed pair: certify-ed's (`existence_radius`) is 2.71 to 6.43 times the
  upper end of Arb's 128-bit ball (largest over the claimed pairs of a point), every certify-ed Theorem 1 radius is at
  least the lower end of Arb's ball, and mpmath at 50 digits agrees with Arb to the printed digits. The radius
  certify-ed reports, the cluster radius of Theorems 2 and 2' for a member of a degenerate level (4 to 6 of the
  claimed pairs of a point), has its own column, as does the number of cluster members. Arb's eigenvalue enclosures
  (acb_mat.eig with multiple=True, up to 1024 bits, rounded outward to binary64) ran up to dimension 256: they
  enclosed the Heisenberg chain of 8 sites (largest multiplicity 2; actual error in [4.88e-15, 6.66e-15]) and did not
  isolate the t-V chain of 8 sites (multiplicity 4, 16 s) or the transverse-field chain of 8 sites (dimension 256,
  multiplicity 16, 664 s). mpmath's eigenvalues run up to dimension 70 (the record names the limit); where neither
  reference ran the page prints "no reference". VERSOFT and INTLAB are MATLAB toolboxes and are not compared.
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
  its documentation (with wrapped lists and `nud=` sectors; `claim_from_spinpack(sector=)` picks one, and a file
  with more than one sector, or with result lines without `nud=` such as `sym_k=` sub-block lines, is refused
  without it; a token nan or inf among the eigenvalues is refused), tested on those lines
  (`tests/fixtures/ed_codes_real/spinpack_doc`, with the sha256 of the files and of their sources). HPhi, DiagHam
  and SPINPACK could not be built on the Linux host, so their readers are tested against the documented format and
  the writer code only; `docs/integrations/ed_codes.md` lists what each reader was checked against.

### Fixed: certificates after SciPy's Matrix Market reader

- Certificates could not be written when threadpoolctl was installed and SciPy's Matrix Market reader had been used
  in the process (3.3.0 and earlier): SciPy registers a thread pool for that reader whose version is a function, and
  `environment.blas` copied it into the certificate, where JSON has no value for it. `environment.blas`, the
  capture's thread pools and the experiment runner's `environment.json` now keep JSON scalars (text, numbers, true,
  false, null) and record null for any other value.
- The threadpoolctl entries of `environment.blas` and of the runner's `environment.json` are sorted (3.3.0 and
  earlier kept the order of `threadpool_info`, the order in which the libraries were loaded: with NumPy's and SciPy's
  own OpenBLAS, as in the Linux wheels, a worker could list them the other way round, and the D-04 comparison of
  worker and serial certificates failed).
```
