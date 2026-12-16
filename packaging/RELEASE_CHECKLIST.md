# Release checklist

A release is a tag, a full evidence run, an sdist and a wheel with checksums and signatures, a Zenodo
version under the concept DOI, and a GitHub release. Nothing on this list is a force-push; a release
that went wrong gets a new patch version, never a rewritten tag.

## 0. Before the version bump

- [ ] `main` (or the release branch) contains every merged track; `git log --oneline origin/main..HEAD` is empty.
- [ ] `ruff check certify_ed tests experiments conformance` is clean.
- [ ] `pytest -q` passes on the release machine with QuSpin and python-flint installed (the full suite,
      about 8 minutes; the number of tests and skips goes into the CHANGELOG).
- [ ] In the checkout, `CERTIFY_ED_REQUIRE_HISTORY=1 pytest -q tests/test_d62_records.py` passes: the tests of the
      Status lines of `docs/proofs` run instead of skipping (they need the git history). The variable belongs to this
      command and to CI, not to `run.py`; E6 drops it from the environment of its copies, which have no history.
- [ ] The suite passes in a copy of the tracked files without git, the form in which E6 runs its unmutated baseline
      (since 3.4.1; the 3.4.0 evidence run lost E6 to this): copy the files that `git ls-files` lists into a directory
      outside any repository and run `pytest -q -rs tests` there with the interpreter of the evidence run. Compared with
      a clone, only tests that need git skip in addition (at 3.4.1 on the evidence stack: the eight `needs_history`
      tests of `tests/test_d62_records.py`, three of `tests/test_driver.py`, one each of `tests/test_review_fixes.py`,
      `tests/test_process_words.py` and `tests/test_verification_report.py`); another skip or a failure blocks the
      tag. Both counts go into the release record.
- [ ] `python experiments/e6_mutation.py 2 1` on the stack of the evidence run: the baseline survives in E6's own copy
      (the record and the log name the first failing test otherwise).
- [ ] `python -m certify_ed.schema --check schema` says `in sync` for every file. A schema change was
      proposed through `docs/SCHEMA_RFC_PROCESS.md` and `docs/schema.md` was updated.
- [ ] `certify-ed conform conformance/reference/dense-arrays conformance/reference/npz conformance/reference/matrix-free`
      prints `CONFORMANT` three times.
- [ ] `docs/SCOPE_MATRIX.md` lists every reason code in `certify_ed/scope.py` and every statement.
- [ ] Every derivation document in `docs/proofs` has its status under D-62 (`Verified under D-62`, or the evidence
      it lacks); every other statement of new mathematics in `docs/theory.md` is marked UNVERIFIED (D-12). The
      CHANGELOG names the documents and statements that are not verified.
- [ ] Known issues found after the evidence run are listed in the CHANGELOG under the version they belong to.

## 1. Version bump (one commit)

- [ ] `certify_ed/__init__.py` `__version__`, `pyproject.toml` `version`, `CITATION.cff` `version` and
      `date-released`, `.zenodo.json` `version`, `packaging/conda-forge/meta.yaml` `version`.
- [ ] `CHANGELOG.md`: the section for this version, with the test count, the computational source hash
      (`python -c "from certify_ed.provenance import source_fingerprint as f; print(f())"` on the clean tree),
      and the list of UNVERIFIED mathematics.
- [ ] Commit message: `Release X.Y.Z` plus the one-paragraph summary from the CHANGELOG.

## 2. Tag

```
git tag -a vX.Y.Z -m "certify-ed X.Y.Z"
git push origin vX.Y.Z
```

The tag is annotated and points at the version-bump commit. It is never moved: a mistake in the tagged
tree is fixed in `X.Y.(Z+1)`.

## 3. The full run (D-44)

- [ ] On the reference stack (`containers/README.md`: Python 3.11, numpy 2.4.4, scipy 1.17.1, python-flint 0.9.0,
      QuSpin 1.0.1): `python run.py --full --with-mutation --jobs 4 --out results/run_full_<date>`.
- [ ] `certify-ed numbers --run results/run_full_<date>` regenerates every number of the manuscript
      (`make_numbers` and `make_numbers_apps` with zero CHECK FAILED); the RESULT file written by
      `experiments/make_result_candidate.py` goes into the repository as `docs/results/RESULT_evidence_run_X.Y.Z.md`,
      with a row in `docs/results/README.md`.
- [ ] `experiments/compare_runs.py` against the previous release's run: no MISMATCH leaf, every difference
      explained in the RESULT file.
- [ ] The run directory's `environment.json` records `source_dirty: false` and the tag's commit.
- [ ] `certify-ed env --check results/run_full_<previous release>/manifest.json` (run from the new run's environment)
      lists the environment differences from the previous evidence run; those that may change results go into the
      RESULT file next to the comparison.
- [ ] The benchmark page: `python experiments/g10_benchmarks.py --md docs/results/BENCHMARKS.md --arb-eig-max-dim 256
      --record docs/results/g10_benchmarks_<date>.json` on the reference stack; commit the page and its record with the
      RESULT file.
- [ ] Archive the run directory (tar.zst) with the release assets; it is the evidence, not the code. Its logs name
      the directories of the host (run directory, home directory): replace the user-specific path components in a
      copy of the run directory first and add a note to the archive that says so (the records do not hash the logs).
      Then search the copy for the directory names of the host; none may remain.

## 4. Build the distributions

```
python -m pip install --upgrade build
rm -rf dist/
python -m build                         # dist/certify_ed-X.Y.Z.tar.gz and dist/certify_ed-X.Y.Z-py3-none-any.whl
```

- [ ] `tar tzf dist/certify_ed-X.Y.Z.tar.gz | grep -c 'schema/.*json$'` equals the number of files in `schema/` (3 in
      3.4.0) and the sdist contains `conformance/reference/`.
- [ ] Fresh venv test: `python -m venv /tmp/v && /tmp/v/bin/pip install dist/*.whl && /tmp/v/bin/certify-ed env`;
      its `package_hash` has kind `archive_sha256` and the wheel's SHA-256.
- [ ] Bill of materials and package hashes (`packaging/SIGNING.md`):
      `/tmp/v/bin/python packaging/make_sbom.py --dist dist` writes `dist/certify_ed-X.Y.Z.cdx.json` and
      `dist/PACKAGE_HASHES`; with `SOURCE_DATE_EPOCH` set to the tag's commit time the document carries that time.
- [ ] `twine check dist/*`.

## 5. Checksums and signatures (`packaging/SIGNING.md`)

```
cd dist && sha256sum * > SHA256SUMS && cd ..
python -m sigstore sign dist/*.tar.gz dist/*.whl dist/*.cdx.json dist/PACKAGE_HASHES dist/SHA256SUMS
```

- [ ] Verify once before publishing:
      `python -m sigstore verify identity --cert-identity <release email> --cert-oidc-issuer <issuer> dist/certify_ed-X.Y.Z.tar.gz`.

## 6. Publish

- [ ] PyPI: `twine upload dist/*.tar.gz dist/*.whl` (TestPyPI first for a new major version).
- [ ] Zenodo: a **new version** of the existing record under the concept DOI 10.5281/zenodo.20066565
      (never a new concept record). Upload the sdist, the wheel, the `.cdx.json` bill of materials,
      `PACKAGE_HASHES`, `SHA256SUMS`, the `.sigstore.json`
      bundles and the archived run directory; `.zenodo.json` supplies the metadata. Note the version DOI
      Zenodo mints and add it to `CITATION.cff` (`identifiers`) in the next commit.
- [ ] GitHub release from the tag: title `certify-ed X.Y.Z`, body = the CHANGELOG section, assets = the
      files uploaded to Zenodo. Mark pre-releases as such.
- [ ] conda-forge: update `version` and `sha256` (of the PyPI sdist) in the feedstock, or submit
      `packaging/conda-forge/meta.yaml` to staged-recipes for the first release.

## 7. After the release

- [ ] Open the next development version: `__version__ = "X.Y+1.0.dev0"` in `certify_ed/__init__.py` and
      `pyproject.toml`; CHANGELOG gets an `Unreleased` heading.
- [ ] Close the milestone; move unfinished roadmap items to the next one (`docs/roadmap/ROADMAP.md`).
- [ ] If anything on this list was skipped, say so in the CHANGELOG entry rather than in a private note.
