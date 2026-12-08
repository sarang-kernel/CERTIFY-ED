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
  once per process (about 1 ms per later certificate). A capture that fails leaves `capture` null and its reason in
  `capture_error`; the certificate is still written. `environment` also gains `package_hash` and
  `distribution_sha256`. These are additions of fields, named in `docs/rfcs/0002-environment-capture.md` as part of
  certificate schema 2.2; the schema id stays `certify-ed/certificate/2.1` on this branch.
- `certify-ed env` prints the record (`--record` as JSON); `certify-ed env --check FILE [--json]` compares the record
  of a certificate, a run manifest or a bare record with the running environment and sorts each difference into
  "may change results" or "does not change results" (`envcapture.RULES`). Exit 0: same environment or harmless
  differences; 1: a difference that may change results; 2: no record, unreadable file, or a certificate whose body
  hash does not match. A certificate written before 3.4.0 is compared on the fields of its `environment` block that
  map to the record. The experiment runner writes the record into each run's `environment.json`, and the D-04
  comparison of worker records leaves out `capture_sha256` and the memory cap, which the workers set themselves.
- The package hash (B-09): `package.hash` is the SHA-256 of the archive pip installed from (its `direct_url.json`),
  else `content_sha256`, the SHA-256 over the installed files listed in `RECORD` (byte code excluded), else the
  source hash of a checkout. `packaging/make_sbom.py` writes the CycloneDX 1.5 SBOM of a release
  (`certify_ed-X.Y.Z.cdx.json`: the sdist and wheel with their SHA-256, the content hash of the wheel, the runtime
  dependencies with scope required or optional per extra; the test and dev extras are left out; serial number and
  timestamp are fixed by the hashes and SOURCE_DATE_EPOCH) and `PACKAGE_HASHES` (sha256sum lines and a
  `content:<wheel>` line). The SBOM of 3.3.1.dev0 is valid against the CycloneDX 1.5 JSON schema. On the Windows
  workstation a wheel built from the git tree and a wheel rebuilt from the sdist differ in archive hash and agree in
  content hash (84 files); `env --check` counts two archives of the same content as the same code.
  `packaging/SIGNING.md` and `packaging/RELEASE_CHECKLIST.md` sign the SBOM and the hash file with the archives and
  check the installed package hash in a fresh environment.
- Benchmark page (G-10): `experiments/g10_benchmarks.py` writes `docs/results/BENCHMARKS.md`, six E3 points (the
  Heisenberg chain with J2 = 0.2 in Sz = 0, the transverse-field Ising chain, the t-V chain at half filling; N = 8 and
  12). The certify-ed radius is 7.8 to 16.6 times the upper end of Arb's 128-bit ball (largest over the claimed
  pairs), every certify-ed radius is at least the lower end of Arb's ball, and mpmath at 50 digits agrees with Arb to
  the printed digits. Arb's eigenvalue enclosures (acb_mat.eig) run up to dimension 70: on the transverse-field chain
  of 8 sites (dimension 256) they did not isolate the eigenvalues at 1024 bits after about 1100 s, and on the t-V
  chain of 8 sites (dimension 70) they did not either. VERSOFT and INTLAB are MATLAB toolboxes and are not compared.
- File readers of other ED codes (F-02): the ALPS reader is tested on output files of ALPS 3.0.0 (`fulldiag` and
  `sparsediag`, a periodic chain of 8 sites, `tests/fixtures/ed_codes_real/alps` with PROVENANCE.md); it keeps the
  quantum numbers as written (text in 3.0.0) and reads `/parameters` (`read_alps_parameters`). ALPS 3.0.0 wrote no
  eigenvectors or basis tables with `SAVE_EIGENVECTORS = 1`. The DiagHam reader follows its writer code: the column
  names come from the last `#` line before the data that has one name per column (a spectrum file of
  GenericPeriodicSpinChain, with its comment line first, lost its names before), the energy is the column named `E`
  (with `<H>` written after it, the last column was read before), and vectors with 2^31 components or more (int -1,
  then an 8-byte dimension) are read. SPINPACK gains `layout="output"` for the `eigenvals=` and `E0=` result lines as
  printed in its documentation (with wrapped lists and `nud=` sectors, `claim_from_spinpack(sector=)`), tested on
  those lines (`tests/fixtures/ed_codes_real/spinpack_doc`). HPhi, DiagHam and SPINPACK could not be built on the
  Linux host, so their readers are tested against the documented format and the writer code only;
  `docs/integrations/ed_codes.md` lists what each reader was checked against.
```
