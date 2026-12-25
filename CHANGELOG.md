# Changelog

## [3.5.0] - 2026-12-25

This release corrects faults that could make a statement CERTIFIED for an input outside its hypotheses, adds the missing derivation
documents, replaces three bounds by sharper ones, and repeats the evidence run with the corrected code.

- **Sharper radii.** The radius of a cluster is now ||R|| / sqrt(1 - eta) (Theorem 2; Kahan 1967 and Cao, Xie and Li 1996),
  the smallest possible multiple of ||R|| in general. It replaces the smaller of two radii that are larger unless the residual is of the size of the matrix: the term
  (||A|| + ||Lambda||)(1 - sqrt(1 - eta)) and the bound called Theorem 2' are gone. The same form is used for the assembly from sectors
  (Theorem 8), for a claim in one symmetry sector (`certify._subspace_shift`) and in `sectors.decomposition_shift`. The
  projector bound of S4 is this radius divided by the distance of the other eigenvalues from the interval of the claimed
  values (Theorem 6), which makes the separate Frobenius bound of E-07 unnecessary; it is removed with
  `davis_kahan.sin_theta_davis_kahan`. The label bound of an approximate symmetry uses c / sep. Records hold `bound.eps`
  and `distance_lower_bound` in place of `bound.rho`, `bound.eps_star`, `bound.used` and `sin_theta_bounds`; `cev` and `cecheck` read both forms.
- The three sharper statements are Lean theorems on Mathlib (`cluster_enclosure_sharp`, `thm6_sharp`, `thm8_sharp`), accepted by the Lean
  kernel, `leanchecker` and nanoda.
- S2 is FAILED only when a residual norm itself exceeds the accuracy target. A target between the residual and the
  radius that bounds it gives INCONCLUSIVE with that diagnosis. A model shift certified by S1 is subtracted from the residual first.
- S1 for an operator that is given only as a product (a matrix-free code) compares it with the declared operator on random
  vectors and says so; S2 and the later statements use the declared operator, so no bound rests on that comparison.
  `Options(matrix_free=True)` accepts such an operator. A product that returns a value that is not finite is FAILED (it was
  counted as agreement), the comparison no longer underflows for operators below 1e-160, and S2 names the hypotheses of the
  matrix-free operator also when S1 is not selected.
- The C verifier `cev` requires that every pair marked distinct is alone in its group or a member of exactly one listed cluster; a
  forged certificate without the record of its cluster passed before. It recomputes the orthonormality defects also without
  the operator, and prints powers of two as Python does.
- The run-time probe of the arithmetic checks products of graded matrices, dense and sparse, entry by entry against
  rational arithmetic, which a product by a fast algorithm (Strassen) fails.
- Experiments: E0 adds counts on eight many-body blocks up to dimension 3432 against ball arithmetic; E2 records the time
  of a full diagonalization next to the certificate and one larger point; E3 takes the separator of the Kato-Temple
  interval from S3 and measures the actual error against a reference in ball arithmetic of radius below 1e-24 (a LAPACK value has an error of
  7e-15 itself); E11 takes its product from QuSpin's matrix-free operator; the second practice of E12 compares all eigenvalues of
  QuSpin's matrix instead of an ARPACK run, which rejected correct lists, and a new one adds the checks that can be done by hand; the operator of the structure factor in the M6 scripts is
  normalized as N^(-1/2) sum_j cos(q r_j) S^z_j.
- Experiment E13 (`experiments/e13_bounds.py`, `docs/project/experiments/E13_bounds.md`, records in `results/e13_350/`) measures what the
  proved bounds add to the same checks made in floating point: whether an error bar holds, and whether a level is degenerate. It
  was run on 25 December 2026, after the evidence run, with the same files of `certify_ed/`.
- `checker.residual_inf_norm_upper` rounded its 128-bit upper bound to the nearest double, so that the result could lie below the
  exact norm by less than one unit in the last place; it now rounds up. The function serves `check_semidefinite_lower_bound`, which no
  certificate and no experiment calls. This is the only change of `certify_ed/` after the evidence run.
- The suite passes on macOS, where a memory cap through RLIMIT_AS is refused; `experiments/portable.py` reports it as not enforced.
- Lean: Sturm's theorem, which Mathlib v4.35.0 does not have, with the exact degeneracy bracket C-16; the exact layer (Lemmas 10
  and 11, the congruence of Lemma 12, Proposition 13); Proposition 3, the recurrence error and Lemma 8 of the spectral bounds; the
  commutator bound of C-12, the crossings of E-04, and parts of E-02 and E-07 (`Sturm.lean`, `ExactLayer.lean`,
  `SpectralBounds.lean`, `Complements.lean`: 76 theorems; `leanchecker` replayed all 90 modules, and nanoda accepted the 38 main theorems).
- The evidence run of this version is `results/run_full_20261224` (`docs/results/RESULT_evidence_run_3.5.0.md`): every step is ok, 52 and 62 number checks pass, and every
  status that the 3.4.1 run also has is the same. Its mutation analysis draws 400 mutants instead of 64; the 51 of its 125 survivors that can change a
  statement or a certified number are killed by the new tests of `tests/test_e6_verdicts_350.py` (`docs/results/E6_verdicts.md`).

- A FAILED verdict of S3 for a `window` claim now rests on counts at two shifts strictly inside the window. The counts
  at the edges include the collars of width beta, so an eigenvalue outside an edge could make a correct claim FAILED (3 of
  211 correct random claims); those are now INCONCLUSIVE with the reason "window edge".
- S6, the exact layer, had four faults, found while its proof was written against the code (`docs/proofs/exact_layer.md`):
  count points were rounded to a denominator of 2^40 and could cross a component when two components are closer than
  about 1e-12, which could make a wrong claim CERTIFIED; residual intervals were merged in the order of the claimed
  values, which could make a consistent claim FAILED; the decision relied on the plan for a count point on each side of a
  multiplet and now checks it; the sector path did not test that the declared model is Hermitian. The
  published results of E7, E9 and the crown applications claim one eigenvalue or count at one point and are not affected.
- S4: the rounding term of a certified trace counts the g - 1 additions of the trace and the underflow of single
  products (`eigenspace.trace_rounding`; Lemma R of `docs/proofs/thm6_projector.md`). The bound of a one-vector claim grows
  by a relative amount of order 1/(w + n).
- New derivation documents with verification scripts: `thm6_projector.md` (Theorem 6, Proposition 7), `exact_layer.md`
  (Lemmas 10 to 12, Proposition 13) and `aklt_kernel.md` (the kernel lemma). Three steps of `E-03_generalized.md` are corrected
  (a factor order, the rounding of the denominator, a strict inequality); no constant changes.
- Faults that could make a statement CERTIFIED for an input outside its hypotheses are corrected (all are listed in
  `docs/project/failures/09_found_by_the_review_of_december_23.md`): claims of
  inconsistent shape in the exact re-check, observables that are not Hermitian, specs that are not Hermitian or that
  leave the basis on the matrix-free paths and in `compose`, sweeps over grid points without S1, a full matrix of the caller in `compose`, correlators of
  letters that are not adjoint, the shift reported by S8, two bounds of the non-Hermitian and generalized
  records at the ends of the exponent range, structure factors for a permuted list of sites, and entanglement records
  of vectors with a wrong number of rows. `check_model_fidelity` no longer takes
  `H_full_ref`.
- New modules: `certify_ed/declared.py` (is the declared model Hermitian, does it leave the basis, from the terms of the
  spec) and `certify_ed/outward.py` (printed intervals rounded outward).
- `moments_from_certificate` refuses a matrix that is not the certificate's.
- Total spin is stated only when S1 is CERTIFIED and the state set is closed under S^2, and SU(2) invariance is decided on exact sums
  of the couplings. The exact count of S8 is made only when S1 is CERTIFIED or no matrix is stored.
- Correlations: pairs are recorded under the name `C[i,j]` (it was `C_ij`), requests with unknown keys or with sites outside the model are
  refused, and positions belong to site numbers.
- The lift of an operator through a sector isometry has an underflow term, so it needs no hypothesis on the size of the entries.
- `precision.summed` returns the CSR form of matrices in the `lil` and `dok` formats.
- The derivation documents carry the status of decision D-62: a machine check from a clean checkout, an independent re-derivation and a review round with
  three approvals for each of the 32 documents.
- A certificate whose arithmetic probe fails no longer keeps the records formed before the failure.
- E0 compares every matrix with an enclosure from ball arithmetic (`experiments/ball_counts.py`); E11 runs a solver at
  dimension 2^24 (`experiments/d02_matrixfree_scale.py`); the new experiment E12 injects random faults into five models
  and measures what the residual, a second code, a full recomputation and the certificate detect.
- `CITATION.cff` names the Zenodo DOI of release 3.4.1 (10.5281/zenodo.25282937) and describes
  10.5281/zenodo.20066565 as the concept DOI of every version (it was described as the DOI of the v1.0.0 archive).
- `packaging/RELEASE_CHECKLIST.md`: the run archive that goes with the release assets is made from a copy of the run
  directory whose logs have the user-specific path components of the host replaced, and the copy is searched for
  them before the upload. No run archive of an earlier version was published
  as a release asset (the GitHub releases v1.0.0 and v3.4.1 had none on 16 December). The benchmark step names the
  settings of the page (`--arb-eig-max-dim 256`) and its record.
- `docs/results/E6_verdicts.md` reads the one survivor of the E6 run of 3.4.1 (`sectors.py:175`, `lift_radius`,
  sqrt(1 + iso) -> sqrt(1 - iso)): soundness-relevant, below the resolution of the value tests;
  `tests/test_gaps_from_mutation.py::test_lift_radius_covers_a_residual_that_the_isometry_defect_stretches`
  kills its mutant. `certify_ed/` is unchanged.
- `docs/results/E6_verdicts.md` reads the 12 survivors of the re-run of the 3.4.1 E6 record without the pin-table
  check: `fp.py:579` (`tiny_nonzero` missed an entry below the underflow threshold in the last row chunk) and `fp.py:437`
  (`residual_additive_term` below the Lemma U4 bound) are soundness-relevant, `fp.py:436`, `spectrum.py:70` and
  `checker.py:398` are test gaps, and seven are equivalent or change only resources or record wording. Five tests in
  `tests/test_e6_verdicts.py` kill the five mutants that are not equivalent; `experiments/e6_pin_check.py` pins four
  of them (the line of `fp.py:437` occurs twice in `fp.py`, so its test is named in the verdict file), and
  `docs/results/e6_pin_check.json` was made again: 58 of 58 pinned mutants killed. `certify_ed/` is unchanged.
- `experiments/e6_mutation.py` leaves `tests/test_e6_pin_table.py` out of every test run (`TEXT_TESTS`). E6 writes a
  mutant back with `ast.unparse`, which reformats the whole module, and the pin table's check of the source text then
  failed for every mutant of a module with a pinned site: 26 of the 63 kills of the 3.4.1 run. Re-run without it
  (`docs/results/e6_recheck_pin_20261216.json`), 14 of the 26 are killed and 12 survive, a score of 51 of 64 for the
  run; their verdicts are in `docs/results/E6_verdicts.md` (entry below). The first failing test is taken from a summary line that names a test, so that
  printed output beginning with FAILED or ERROR is not taken for it (a lone word no longer raises IndexError).
- E6's baseline runs on the target modules written through `ast.unparse` (unmutated), as each mutant's module is
  written: a test that depends on the formatting of the source now aborts the baseline with its name instead of
  killing every mutant of the modules it reads. `experiments/e6_recheck_first_failure.py`
  re-runs the mutants of an E6 record whose first failing test lies in a given file, with `TEXT_TESTS` left out;
  it repeated the re-run of `docs/results/e6_recheck_pin_20261216.json` with the same status for all 26 mutants and
  named the test that kills `fp.py:111`. It uses E6's file list and removal, runs its baseline on
  the unparsed targets first, as E6 does, stops if it fails, and writes the provenance block of the record. The test of E6's baseline writes its record to a temporary folder.
- `docs/results/RESULT_evidence_run_3.4.1.md` and `docs/results/run_full_20261216_joblogs.txt`: the evidence run of 3.4
  (`results/run_full_20261216`, every step ok) against the 3.4.0 run and, for E6, the 3.3.0 run.
- `docs/project/CODE_INDEX.md` is regenerated: the copy in the tag `v3.4.1` names commit e33eb6e, which the history
  of `fix/3.4.1` no longer contains after the rewrite that removed host paths (its entries are those of the tag).
- `docs/results/BENCHMARKS.md` is regenerated for 3.4.1 on the Linux host with the stack of the evidence run
  (`docs/results/g10_benchmarks_20261216.json`; release checklist step 3).

## [3.4.1] — 2026-12-16 (tag `v3.4.1`; the evidence run of 3.4 is to be made from this tag)

3.4.1 repairs the evidence run of 3.4.0, in which E6 (mutation analysis) aborted. No bound, status rule or field of a
certificate changes; `certify_ed/` differs from 3.4.0 only in its version string, and the changes are in tests, in
two experiment scripts, in the CI workflow and in documents.

- The evidence run of 3.4.0 (`results/run_full_20261215`, tag `v3.4.0` = 76dbe64;
  `docs/results/RESULT_evidence_run_3.4.0.md`, with the job's logs in `docs/results/run_full_20261215_joblogs.txt`) ran
  the test step and E0 to E5 and E7 to E10 with status ok. E6 aborted after 97 s: its unmutated test suite failed in
  its copy of the repository, so the run measured no mutation score, and `experiments/make_numbers_apps.py` stopped
  with KeyError 'summary'. In a copy of the tracked files without git, the form of the copy E6 makes, nine tests fail:
  eight of `tests/test_d62_records.py`, which read the commits that the Status lines of the derivation documents name,
  and `test_certificate_carries_capture_and_package_hash` of `tests/test_envcapture.py`, which expected a package hash
  where a copy without git and without an installed distribution has none. The rehearsal of the run on 12 December
  aborted in E6 in the same way; that abort was taken for one of the failures expected at a development commit and was
  not traced. 3.4.0 remains a tag without a complete evidence run; the evidence run of 3.4 is to be made from the tag
  of 3.4.1 (D-44).
- `tests/test_d62_records.py`: the eight tests run only when the repository is the top level of a git checkout with
  its full history (marker `needs_history`; git is found as `tools/run_record.py` finds it, through the variable `GIT`
  or the PATH); a copy without git, an sdist or a shallow clone skips them, unless `CERTIFY_ED_REQUIRE_HISTORY=1`, which
  makes them run and fail there instead. The test job of `.github/workflows/ci.yml` checks out the full history
  (`fetch-depth: 0`; the default shallow checkout would have failed these tests under 3.4.0 and skipped them under the
  marker) and sets the variable. In E6 the eight tests do not run, as in the 3.3.0 run, in which they did not yet exist.
  They must not: E6 writes each mutated module through `ast.unparse`, which changes the text of every function in it,
  and the functions mapped by the derivation documents lie in 9 of its 15 target modules, so with the history in the
  copies these tests would kill every mutant of those modules by its fingerprint, equivalent mutants included, and the
  score would measure the records rather than the tests.
- `tests/test_envcapture.py`: in a copy without git the source has no fingerprint, and the test accepts the record
  `{"kind": null, "value": null}` that `envcapture.package_hash` documents for that case.
- `experiments/make_numbers_apps.py`: an E6 record without a summary (an aborted step) is a failed check that quotes
  the reason in the record, instead of a KeyError (`test_an_aborted_e6_record_fails_a_check_not_the_script`).
  `experiments/e6_mutation.py` records the first failing test of a failed baseline in the field
  `baseline.first_failure` and names it in the log and in the reason of the abort (a baseline that times out is named
  so); a run whose baseline passes writes the same record as before. Its `run_tests` drops `CERTIFY_ED_REQUIRE_HISTORY`
  from the environment of the copies, which never have the history (inherited from the shell that starts `run.py`, the
  variable would fail the baseline again), and it finds git through `GIT` as the tests do.
- `packaging/RELEASE_CHECKLIST.md`, section 0, gains three steps before the version bump: the tests of the Status
  lines run with `CERTIFY_ED_REQUIRE_HISTORY=1` in the checkout, the whole suite passes in a copy of the tracked files
  without git with no skip beyond the tests that need git (at 3.4.1 on the evidence stack, fourteen against a clone:
  the eight above, three of `tests/test_driver.py` and one each of `tests/test_review_fixes.py`,
  `tests/test_process_words.py` and `tests/test_verification_report.py`), and `python experiments/e6_mutation.py 2 1`
  on the stack of the evidence run keeps a passing baseline in E6's own copy.
- `packaging/SIGNING.md` gives the issuer of the release signatures as `https://accounts.google.com`: the assets of
  3.4.0 were signed through Google by the identity the file names, and the copy of the file in the tag `v3.4.0` names
  the GitHub issuer, which does not match them.
- Known issue, open for 3.5.0: a "Theorem 4 of `docs/theory.md`" is cited for the containment of a cluster's
  eigenvalues in J = [a − ε, b + ε] and in the growth of the cluster bounds with the model shift ("Theorems 2′ and 4"):
  in the Status lines of C-04, C-07b, E-07, c12_labels and s4_quantum-numbers, in the content of c12_labels,
  labels_underflow and appA_model-shift, in `docs/proofs/VERDICTS.md`, in comments of `certify._certify`, in
  `docs/schema.md`, in a test docstring, in `tools/run_record.THEORY_ONLY` and in the introduction of 3.4.0 below.
  `docs/theory.md` has no statement of that number; the containment follows from the cluster radius min(ρ, ε*) of
  Theorems 2 and 2′ with the count of S3. No status of D-62 has ended, but the five Status lines name a statement that
  does not exist under "rests on"; correcting them needs a review round, and correcting the content of c12_labels or
  the comments in `certify._certify` (mapped by C-04, E-04, E-07, c12_labels and int05_underflow) ends those statuses
  until their evidence is renewed (`docs/project/failures/05_open_items.md`). The other known issues of 3.4.0 stand,
  except the KeyError of `make_numbers_apps.py`, which is closed; `e6_classify.py`, `figures/fig_mutation.py` and
  `make_result_candidate.py` still do not handle an E6 record without a summary (open for 3.5.0).
- Release record (computational source hash c22105411c89cfb0 and tests fingerprint 798a7706f947992b on the clean tree
  of the head of `fix/3.4.1`; the suites ran at 8ebd04f and 98db756, and the head differs from 98db756 only in
  `experiments/e6_mutation.py`, the environment and the git of E6's copies, and in documents, and from 8ebd04f also in
  `tests/test_d62_records.py` and `.github/workflows/ci.yml`; the commits after 8ebd04f were rewritten before they
  were published, to keep host paths of an earlier version of the job-log file out of the history, and the suites ran
  on the trees before that rewrite, which differ from those of 98db756 and 8877cf3 at most in that file): Windows,
  Python 3.11.17, 2787 passed, 84 skipped (at 8ebd04f); Linux, Python 3.12.3, 2740 passed, 126 skipped; Python 3.9
  floor 2545 passed, 300 skipped; Python 3.10 floor 2581 passed, 264 skipped; on the stack of the evidence run (Python
  3.11.16 with QuSpin 1.0.1 and python-flint 0.9.0), a full clone with `CERTIFY_ED_REQUIRE_HISTORY=1` 2794 passed, 77
  skipped, and a plain copy of the 1809 tracked files without git 2780 passed, 91 skipped, whose only additional skips
  are the fourteen tests named above; 0 failed everywhere. At 8877cf3, whose code and tests are those of the head, on
  that stack in a full clone of the Linux host: the history gate passes (19 passed); `experiments/e6_mutation.py 2 1`
  with `CERTIFY_ED_REQUIRE_HISTORY=1` exported for the whole run keeps a passing baseline in its copy (497 s) and
  kills both mutants; the E6 pin record `docs/results/e6_pin_check.json` has a passing baseline (85 passed) and 54 of
  54 pinned mutants killed. `lean/` is unchanged since 3.4.0 and was not rebuilt.
- The version is 3.4.1 in `pyproject.toml`, `certify_ed/__init__.py`, `CITATION.cff` and `.zenodo.json`; the conda
  recipe keeps 3.1.0 until a version is on PyPI.

## [3.4.0] — 2026-12-15 (branch `release/3.4.0`; the tag `v3.4.0` and its evidence run follow the merge)

3.4.0 releases the work merged on main after 3.3.0. Numerics: the labels of S4 and C-12 are decided in exact rational
arithmetic, and the label bounds, the commutator bound and the M1 and M5 moment bounds hold without the no-underflow
hypothesis for intermediate quantities (`labels_underflow.md`, `moments_underflow.md`); the checks of the declared model
work in any range and name a pair of basis states whose entries are not conjugate. Records: the reasons of S4, S7 and S8
for claims with non-finite values are true, producer bundles record dropped imaginary parts, and the Lean kernel terms
changed in 3.4.0 have their second checks (nanoda for two terms, fresh replays of their modules for 25). Wave 8: every
certificate records the environment it was made in (H-06) and the hash of the installed package (B-09), a benchmark page
compares the certified radii with Arb (G-10), and the readers of other ED codes are checked against their output files
or writer code (F-02). The E6 survivors of the 3.1.0 to 3.3.0 runs that needed inspection have verdicts, as have the
nine rule-classified ones of 3.3.0; those of 3.2.1 and 3.2.3 are unread, and those of 3.1.0, whose record is not in the
repository, cannot be read. Decision D-62 replaces D-12 for the derivation documents in `docs/proofs`: twelve of the
thirty documents carry its full status, each after a review round in which three reviewers read the document and its
mapped functions in full and approved it (rounds 17c and 17d: C-04, C-07b, D-02, D-03, E-04, E-05, E-07, c12_labels,
fp_modulus-up, int05_underflow, s4_quantum-numbers, thm1_fp-accounting); the other eighteen are UNVERIFIED (C-03, C-07,
C06, C16, D-01, E-02, E-03, L17, P14, P15, P16, appA_model-shift, cor5_pairing, labels_underflow, moments_underflow,
thm2_polar-factor, thm2prime_eps-star, thm8_rho), and each Status line names the evidence it lacks
(`docs/proofs/REVIEW_ROUNDS.md`, `VERDICTS.md`). The statuses do not extend to the statements each document rests on,
named in its Status line: statements of UNVERIFIED documents, and Theorems 4 and 6 and Proposition 7 of `docs/theory.md`
and the growth of the S4 cluster bounds with the model shift, which have no derivation document. None of these reviews
is a check by a person, and the new mathematics in `docs/theory.md` stays UNVERIFIED (D-12). Certificates stay on schema
2.1; RFC 0001 (`docs/rfcs/0001-schema-2.2.md`) proposes 2.2 and is announced with this release. The sections below keep
the order of the merges, the newest first; in them, 3.3.1 and 3.3.1.dev0 name the state of main between 3.3.0 and this
release, and no such version was released.

Soundness fixes of defects present in 3.3.0 and earlier, found in the review rounds of the derivation documents and in
the numerics work. Three have exact counterexamples in the reviews of this release: `sweep.affinity_defect` squared the
exact coefficient residue in binary64, so a residue below about 2⁻⁵³⁷ counted as 0 (below about 2⁻⁵¹¹ it lost digits)
and the defect d_k of an E-04 sweep was not an upper bound; `certified_sweep` gave the affinity defects the binary64
rounding of the grid spacing instead of the spacing itself, so a tube could miss an eigenvalue by about 4·10⁻¹⁷;
`variational.gap_from_certificate` did not check that the gap certificate belonged to the operator of the record, so V3
could be CERTIFIED with a false bound from the certificate of another matrix of the same dimension. The sections below
describe further fixes of this kind: in E-04, `sweep.h1_norm_bound` used the row sums alone for a built H1 that need not
be exactly Hermitian, `tube_at` intersected tubes and crossing intervals and relations were given for scans without
certified ranks, and the block defect had no term for products that underflow; the adapter of a matrix-free operator
used a width below W − 2 for complex spin-1 strings with x and y letters (D-02); `sin_theta_davis_kahan` (E-07) returned
0.0 where s_DK is positive below the subnormal range; the model shift of S1 was 0 or too small for couplings near or
below 10⁻¹⁵⁴, and S1 was CERTIFIED for a model shift that is not finite (couplings near or above 10¹⁵⁴) and for a spec
that is not Hermitian; the labels of S4 and C-12 were decided in binary64 (on a lattice such as 0.1 a value such as
fl(3·0.1), which is not a multiple of the spacing, could be CERTIFIED), could be wrong for an S of subnormal size or
where the products of entries of H and S are subnormal (entries of about 2⁻⁵³⁸, where the commutator bound gave 0), and
were decided on the reference built from the spec instead of a producer matrix that S1 does not certify. Records made
with 3.3.0 or earlier should be made again with 3.4.0 for: E-04 sweeps and crossings; V3 statements with a gap
certificate; matrix-free certificates of complex spin-1 models; S1 and S2 records of specs with couplings near or below
10⁻¹⁵⁴ or near or above 10¹⁵⁴, or of specs that are not Hermitian; S4 and C-12 labels on a lattice other than 1/2 and 1
or on allowed values other than S(S+1), with an S of subnormal size, where the products of entries of H and S are
subnormal, or for a producer matrix that S1 does not certify; E-07 bounds where s_DK is below the subnormal range.

- Release record (computational source hash 96b5fcbce3f36ee2 and test hash 63996d2b9d90f959 on the clean tree, the same
  at the version commit 944639a, at 16916ce, the commit of the code index, and at the head of this branch, whose later
  commits change text only; the tag `v3.4.0` goes on the merge of this branch into main, whose tree is that of the
  branch): Windows, Python 3.11, at 944639a: 2786 passed, 84 skipped; on the Linux host at 16916ce: Python 3.12 2739
  passed, 126 skipped; Python 3.9 floor 2544 passed, 300 skipped; Python 3.10 floor 2580 passed, 264 skipped; GPU test
  files on an H100 1131 passed, 54 skipped, the device probe holding; 0 failed everywhere; Lean build and axiom audit
  clean (no nonstandard axiom). The release candidate `integ/rc-preview3` (the code and tests of this release apart from
  the version and one line of the version test) gave the same counts.
- Release: `CITATION.cff` and `.zenodo.json` name 3.4.0 (2026-12-15), and the version test of
  `tests/test_review_fixes.py` accepts 3.4 and 3.5. `packaging/conda-forge/meta.yaml` keeps 3.1.0 and the sha256 of its
  sdist until a version is on PyPI, as for 3.3.0 (checklist section 6).
- Known issues: in five cases the writer writes a certificate that the 2.1 schema rejects (see 'Known issue of 3.4.0'
  under Records and second checks, `docs/limitations.md` and RFC 0001); M2, M3 and M6 keep the no-underflow hypothesis
  for their intermediate quantities; the strings and comments of the code keep 'UNVERIFIED (D-12)' for documents with
  the D-62 status (C-07b, D-03, c12_labels, fp_modulus-up and s4_quantum-numbers; for example
  `spectral_bounds.DERIVATION`), since a change of a mapped function beyond its status label would end their evidence,
  and their relabelling is open for 3.5.0; five mutants of the new `eigenspace._label_decision` survive the label tests
  (inputs at the edge of its hypotheses; none turns a refusal into a decision), left to the E6 run of 3.4.0; when E6
  aborts, `make_numbers_apps.py` and the paper's `make_paper_numbers.py` stop with KeyError instead of a CHECK FAILED
  (the run is reported as failed either way); the open items for 3.5.0 are in `docs/project/failures/05_open_items.md`.

### Derivations under D-62 (`docs/d62-proofs`)

- `certify_ed/sweep.py` (E-04). `h1_norm_bound` bounds the norm of a built H1 by the larger of its row and column sums,
  since the build need not be exactly Hermitian (before, the row sums alone), and `term_norm_bound` takes the larger of
  the row- and column-sum bounds of each local term, so that Lemma 4 needs no hypothesis on the letters (B can grow only
  for a custom local space with a letter whose row and column sums differ). A sector scan builds its family from the
  Hermitian parts of the stored blocks, which are the matrices its certificates concern, for B and for the affinity
  defects. `tube_at` intersects the tubes of the two grid points of a segment only when both ranks are certified and
  otherwise uses one grid point's tube. `certified_crossing_interval` records for each run whether the ranks of the two
  eigenvalues are certified (`rank_certified`), merges only samples with the same relation and the same flags, and gives
  a crossing interval only where the ranks are certified at every grid point of the two runs and of the interval between
  them; otherwise it lists the interval under the new key `crossings_withheld` with the reason. A crossing interval
  carries `defect_points`, the grid points with a positive affinity defect of either scan where the order of the two
  levels can change without a crossing (named in the statement). Record texts change for every scan, also for an exactly
  affine one with certified ranks: `B_source` ('row- and column-sum bound of the built H1 (+ builder shift)'; for a
  sector scan 'row-sum bound of the Hermitian part of the block H1_s = V0^H H1 V0'), the `family` text of a sector scan,
  the `basis` and the `statement` of a crossing record (a relation without certified ranks reads 'the eigenvalue of A in
  the tube of position k (rank not certified)', a withheld interval 'no crossing interval for [..]: reason'), and the
  point and record hashes, since the certificate hash covers the fingerprint of the source (`tests/test_sweep_e04.py`,
  eleven test functions).
- `certify_ed/davis_kahan.py` (E-07): the statement text of `sin_theta_davis_kahan`, stored in the `davis_kahan_record`
  of an eigenspace record, names the spectral-norm form of Lemma 1′ with √(1 + η)σ when the model shift σ is positive
  (before, the Frobenius form in both cases); the bound is unchanged. `certify_ed/ozaki.py` (the D-03 draft, not used by
  `certify()`): the stored `upper` of `ozaki_residual` is the sum of the two norm bounds rounded up, no longer rounded
  to nearest, so `upper` and the `rel_bound` formed from it can grow by about a unit in the last place
  (`tests/test_ozaki_upper.py`). The docstring of `variational._temple` names the proof route of the model shift; no
  change in behaviour.
- Documents: the ten GAP and ERROR rows of `docs/proofs/VERDICTS.md` for the documents of this branch are completed and
  re-derived (C-04, E-04, E-07, int05, thm1, E-05, D-02, fp_modulus-up, s4_quantum-numbers, c12_labels);
  `C-07b_spectral_bounds.md` and `D-03_ozaki_draft.md` are independently re-derived; the verify scripts of C-04, thm1,
  D-02, int05, E-07, E-05 and E-04 have new parts with negative controls, and since review round 17 `verify_E-04.py`
  checks the crossing rules with ranks at some points (part G) and Lemma 4 without its hypothesis (part I),
  `verify_int05_underflow.py` has two controls on T_N, `verify_modulus-up.py` checks the general sentence of the
  corollary with the path count as a control, and `verify_E-05.py` a control that removes both σ terms. The general
  sentence of the corollary of `fp_modulus-up.md` now counts the roundings of a product of two compound factors as the
  sum of their counts plus one (the count along one path was too small, with an exact instance); Lemma U2b of
  `int05_underflow.md` and the corrected `upper` of D-03 have their independent re-derivations. Two adversarial scripts
  of the re-derivations were changed by the author on review request, as their records state
  (`adversarial_resolutions_second.py`, `adversarial_completions_e04_e05_e07.py`).
- Status lines: `tools/run_record.py` runs a verify script and writes a record with the command, the commit, the exit
  status, the output and fingerprints of the script, of the content of the document and of its mapped functions, and
  checks a Status line against it. At this stage no document of the branch had the status of D-62 (round 17 ended
  without three APPROVE verdicts; rounds 17c and 17d gave it, see the Status bullet below); eleven of the twelve changed
  documents stated that legs (1) and (2) hold, with records made at aa4bc16 (int05 at 77b3bc9 and E-04 at 5fb29f2,
  commits that leave the other documents unchanged), and `c12_labels.md` stayed UNVERIFIED (D-12) at that stage, since
  INT-01 was checked in part. `tests/test_d62_records.py` checks these lines and accepts the status phrase of D-62 only
  in a Status line of the form the decision gives that passes the check, including its round in
  `docs/proofs/REVIEW_ROUNDS.md`; `tests/test_proofs_props.py` no longer removes the bare phrase before its word check.
- Round 17, item 1: `certify_ed/davis_kahan.py` (E-07): `sin_theta_davis_kahan` forms every product and the quotient of
  s_DK and w′ with one step outward (`mul_up`, `div_up`, `add_up`), so the bound stays at or above s_DK when a product
  or the quotient is subnormal or underflows; before, it returned 0.0 where s_DK is positive below the subnormal range,
  and a subnormal residual product could lose a relative 30 % (`tests/test_davis_kahan.py`, twelve tests). The docstring
  of `sweep.term_norm_bound` says that the letters' u and the product roundings are covered by the slack of
  `inf_norm_upper`; no change in behaviour. Documents: the changes after the last re-derivation of each document,
  including the helpers and constants added to every code mapping, are re-derived (`docs/proofs/independent/`, last
  sections; five scripts with records in `docs/proofs/runs/adversarial_round17_*.txt`); C-07b and E-05 state hypothesis
  H-cdot on the complex inner products of the kernels, E-04 the accounting of the letter roundings of Lemma 4, thm1 and
  int05 that the constants of fp.py count as named with the file. Status lines follow D-62 as amended at d4dcfcf: each
  names the commit of every re-derivation and the machine-check exceptions with their reasons, with records made at
  1e0fff0, 06d6731 or 92e94b3. `tools/run_record.py` compares the content up to status labels and dates, reads any
  number of further re-derivations and accepts a GAP or ERROR in the chain only when a later re-derivation agrees;
  `docs/proofs/REVIEW_ROUNDS.md` has the column of the documents each round covered.
- Stage 2 of 3.4.0 (9 December): the branch merges integ/final (3cd2d34) and then main at 81835ab, c2af9f1 and 9eaa775
  (77e89d0, c64f183, c1dbfb2); the merges of main change `checker.first_non_hermitian_pair` and the docstring of
  `checker.exact_eigenpair_radii`, which no derivation document maps, and no file under docs/proofs. C-04, C-07b, D-02,
  E-05, E-07 and thm1 state Assumption C of `labels_underflow.md` for complex data (218ff9c); the Code paragraph of
  C-07b names the helpers that the merged `_chebyshev_moments` calls, and Lemma 5 (a) of E-07 states the bound that
  `commutator_bound` returns, with its refusal for n > 2²⁶. The changes merged from integ/final and those of 218ff9c are
  re-derived (`docs/proofs/independent/`, last sections; `adversarial_r18_certify.py`, `adversarial_r18_labels.py`,
  `adversarial_r18_changes.py` and `adversarial_k6.py`, with records in `docs/proofs/runs/` that state the corrections
  each script needed), and the verify scripts were run again for every document whose content or mapped functions
  changed (records at 3cd2d34, 218ff9c and 78eb202). `verify_C-07b.py` reports its halved graded control for
  information, since that control measures the margin of the rounding term; the counted controls are unchanged. At
  78eb202 the code mappings of C-07b, D-02 and E-05 also name `fp.GUARD_RANGE_MAX` and `certify._NORMAL_MIN`, constants
  that their mapped functions use (re-derived, AGREES), and `tests/test_d62_records.py` lists `moments.UNDERFLOW_MODEL`
  with the other assumption strings on which no bound relies. With Lemma F of `labels_underflow.md` the no-underflow
  hypothesis INT-01 of s4, c12, E-07 and C-07b is enforced by the code, so all twelve documents of the branch state that
  legs (1) and (2) hold; their final Status lines, with the fields for the statements they rest on and for open
  conditions, were on the branch `docs/d62-proofs-final` and waited for round 17b (the rows came with rounds 17c and
  17d). `tools/run_record.py` reads these fields and an earlier round for a part, and checks that each derivation
  document named in the content of a document with the status has the status in the same tree or is named under "rests
  on" at the evidence commit, with its content unchanged since; `tests/test_d62_records.py` tests this with three
  negative controls. The eighteen derivation documents without a status name in one sentence the evidence they lack
  under D-62. The assumption strings and comments of the code keep their D-12 wording in 3.4.0 (for example
  `spectral_bounds.DERIVATION`), since a change of a mapped function would end the evidence of its document; their
  relabelling is an open item for 3.5.0.
- Stage 3 (9 to 12 December), the answer to review round 17b: `sweep.affinity_defect` bounds the modulus of each
  coefficient residue from above without squaring it, so a residue below about 2⁻⁵³⁷ no longer counts as 0 (a defect of
  3.3.0 and earlier: d_k was not an upper bound for such residues), and `sweep.matrix_affinity_defect` adds 3 u_min per
  stored entry for the products of the blocks that underflow; the adapter of a matrix-free operator keeps the width W −
  2 of `D-02_matrix-free.md` also for complex spin-1 strings with x and y letters; the corners of
  `enclosure.rayleigh_interval` step outward by 8u, which the rounding count of Lemma 3 of `E-05_variational.md` needs;
  the S1 assumption string of the matrix-free path names hypothesis H-uf of D-02. Each document names under "rests on"
  the statements of other documents it cites by label, and `tools/run_record.py` checks a cited label like a named file.
- Stage 4 (12 December), the answer to review round 17c: `sweep.affinity_defect` and `sweep.matrix_affinity_defect` use
  the exact spacing c_(k+1) − c_k of the interpolants in place of its binary64 rounding, which had let a tube miss an
  eigenvalue by about 4·10⁻¹⁷ (a defect of 3.3.0 and earlier); the block defect adds |Δc − fl(Δc)|·‖H1‖ and refuses a
  block that is not exactly Hermitian. `variational.gap_from_certificate` accepts only a certificate of the record's own
  operator (the matrix hash; for an operator built from a spec the spec hash, the recorded dimension of the whole space
  and radii of the declared model; S1 CERTIFIED where the radii refer to the declared model; the model shift subtracted
  for a stored matrix; a sector certificate refused); before, a certificate of another matrix of the same dimension gave
  V3 CERTIFIED with a false bound (a defect of 3.3.0 and earlier). `tools/run_record.py` reads the documents cell of a
  round as names and an apostrophe-s as no prime.
- Status (review rounds 17c and 17d, 12 December): twelve documents carry the status `Verified under D-62`:
  C-04_correlation_lift, C-07b_spectral_bounds, D-02_matrix-free, D-03_ozaki_draft, E-04_parameter_intervals,
  E-05_variational, E-07_davis_kahan, c12_labels, fp_modulus-up, int05_underflow, s4_quantum-numbers and
  thm1_fp-accounting. Round 17c approved seven of them at b06fbf3 and round 17d the other five at 54fe5df, each with
  three APPROVE verdicts of reviewers who read the document and its mapped functions in full;
  `docs/proofs/REVIEW_ROUNDS.md` lists both rounds. Each full Status line names its run record, its re-derivations, its
  machine-check exceptions, the statements it rests on and its open conditions; none is a check by a person.

### Pin table of the E6 check (`fix/e6-pin-sites`)

- `experiments/e6_pin_check.py`: the two pins of the 3.2.3 label survivors in `eigenspace.py` (lines 168 and 169 of
  3.2.3, Div->Mult in the lattice rounding and constant 2->3 in half the spacing) named source lines that the move of
  the label decision into `_label_decision` (`fix/numerics-3.4`) removed, so the check reported them as "site moved" and
  did not run them. They now name the same mutations in `_label_decision` (`labels = [round(x / L) * L for x in e]` and
  `half = L / 2`), and the tests that pinned them kill them there. A new test, `tests/test_e6_pin_table.py`, requires
  every entry of the pin table to resolve to a site of the tree, every test it names to be a module-level function of
  its file, and every pinned line to occur once in its module (a copy inserted before it would move the n-th site), so a
  moved site now fails the suite. Found in a trial of the pin check on a preview of 3.4.0 (52 of 54 killed, 2 "site
  moved"). Five mutants of the new `_label_decision` survive the label tests in a reviewer's probe (a bound or lattice
  of exactly 0, one allowed value, a bound or value that is not finite, the wording of a reason); they are new sites,
  not 3.2.3 survivors, and are left to the E6 run of 3.4.0.

### Follow-ups of the merges (`fix/integration-nits`)

- `certify-ed reproduce` in its quick mode (`python run.py` without `--full`) no longer reports a correct run as FAILED:
  `make_numbers_apps.py` reads the mode from the run's `manifest.json` and leaves the steps of the full mode (E2, E4,
  E5, skipped with the reason "full mode only") out of the manifest checks; a step skipped for another reason still
  fails them. For an E9 record of the quick mode (its own `mode`, else the manifest's), whose landscape holds 33 of the
  92 pair-spin classes and neither the minimising nor the largest class of the full scan, the statements about those two
  classes are skipped: the largest-class checks are not run, and `\CrownOneLandscapeMin`, `\CrownOneMinClassDim`,
  `\CrownOneBigClassDim` and `\CrownOneBigClassAbove` go to `numbers_todo.tex` instead of being written from the partial
  scan. A full run, and a record without a mode outside a run directory, are checked as before, and a full run whose E9
  record is a quick one fails a new check. Found in a dry run of the 3.4.0 evidence job at c2af9f1 on the reference
  stack (tests 2673 passed, 77 skipped; the three failed checks were these); `tests/fixtures/e9_quick_record.json` is
  the E9 record of that run.
- The record of the Lean second checks of 3.4.0 (`lean/results/records_3_4.json`) gives the git object ids of every
  entry of `lean/` except `lean/results` (the three libraries, their root files, `Audit`, `Drafts`, `Verify`, the
  exports, the lakefile, the manifest and the toolchain file) on the tree the replays ran on (947047b, a local merge
  that is not in the history); they equal those of the build commit d00921f, the report row names the tree, and a
  test compares the recorded ids with the build commit's (reviewers A, B and C, rounds 19e and 21).
- Test and wording corrections: the fake threadpoolctl module of the D-04 test is removed from `sys.modules` after
  the test; the not-Hermitian test pins the two named basis states (62 and 59 in the spec encoding); the memory
  limits of the Linux baseline run are given for both baselines (185 to 356 MB, 164 to 320 MB against the Windows
  baseline) in `docs/results/RESULT_perf_baseline_3.4.md`.

### Records and second checks (`fix/records-3.4`)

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

### Numerics: labels, underflow and the reported entries (`fix/numerics-3.4`)

- `certify_quantum_numbers` (S4) and `davis_kahan.approximate_symmetry_label` (C-12) decide the labels in exact rational
  arithmetic (`docs/proofs/labels_underflow.md`, Lemma X; UNVERIFIED (D-12)). The computed eigenvalues, the bound and
  the declared lattice spacing or allowed values are read as the exact numbers they are: a binary64 number as itself, a
  Fraction or a Decimal as its value, so a lattice of Fraction(1, 10) is 1/10 and the float 0.1 is the binary64 number
  nearest to 1/10. Both comparisons of the decision (the bound below half the lattice spacing or half the least
  difference of the allowed values, and every label within the bound of its eigenvalue) are exact, and a decision that
  fails names the condition or conditions that failed (the reason of an S4 record, the statement of a C-12 record; 3.3.1
  wrote that the bound was not below half the spacing also when the bound was below it and a value lay too far from its
  label). A label that is not a binary64 number is recorded in `certified_values` as the nearest binary64 number and in
  the new field `certified_values_exact` as a 'p/q' string. No decision is made, with a reason, for a negative bound, an
  invalid lattice or set of allowed values, or a label beyond the binary64 range. A label 0 is now recorded as 0.0 where
  3.3.1 recorded -0.0 for a slightly negative eigenvalue.
- The formation of M = X^H S X in both label functions is covered by Lemma F of `docs/proofs/labels_underflow.md` for
  cluster vectors of any magnitude, when every nonzero entry of S has components 0 or at least 2⁻⁹⁰⁰ in modulus and the
  computed M is finite (Corollaries S4′ and C12′, with Assumption C there for complex data; UNVERIFIED (D-12)). The
  cluster vectors are no longer scanned; S is scanned as before (UNDERFLOW_RISK), and a computed M that is not finite
  makes the record INCONCLUSIVE. The reason text of the UNDERFLOW_RISK records cites the scan of S only. The corollaries
  in `docs/proofs/s4_quantum-numbers.md` and `docs/proofs/c12_labels.md` are amended accordingly.
- `commutator_bound` (Lemma 5 (a) of E-07) holds for entries of any magnitude (Lemma K of
  `docs/proofs/labels_underflow.md`; UNVERIFIED (D-12)): every product, sum and constant is taken one step up, and the
  additive term `umin_term(2 w_H w_S (κ + 2))` (κ = 1 for real and 6 for complex arithmetic) covers the products that
  underflow. The bound is +∞ when H or S is not exactly Hermitian, a product is not finite or the dimension exceeds
  `fp.GUARD_RANGE_MAX` = 2^26. The record has the new fields `underflow_term` and `hermitian`, and `guard_range` above
  the range. `labels_hook` bounds the commutator of `construct.hermitian_part` of the reference matrix, which is the
  matrix itself when it equals its adjoint exactly and otherwise the Hermitian part that `certify` certifies, so a C-12
  label through `certify` whose reference matrix differs from its adjoint in the last bit (a specification that writes a
  hopping in both orders) keeps its label. A C-12 record whose commutator bound is +∞ names the cause in its reason. New
  helper `fp.umin_term`.
- The bounds of M1 (`certified_moments`, `moments_from_certificate`) and M5 (`certified_chebyshev_moments`,
  `spectral_bounds_from_certificate`) are evaluated one step up per operation, with additive terms for the products that
  underflow, and hold for intermediate quantities of any magnitude (Lemmas P, V, W, M1 and M5 of
  `docs/proofs/moments_underflow.md`; UNVERIFIED (D-12)); the scan of the bounds h_k on the norm powers is removed and
  the assumption string of M1 and M5 is `moments.UNDERFLOW_MODEL`. M2, M3 and M6 keep the no-underflow hypothesis for
  their intermediate quantities (open item). A projector term with s = η = 0 is exactly 0, where 3.3.1 recorded +∞ for
  inputs near the binary64 maximum (their bounds stay +∞). A declared spectral bound passed to `chebyshev_interval` is
  converted outward (`lower_float`, `upper_float`) instead of to the nearest binary64 number, and a value that is not
  real raises ValueError. An error bound of the moments that is not a number is recorded as +∞.
- The limit n ≤ 2^26 of Lemmas F, K, V, W, M1 and M5 is checked against `fp.GUARD_RANGE_MAX` in the new code: above it
  the S4 and C-12 label records and M1 to M3 and M5 are INCONCLUSIVE with reason code FP_GUARD_RANGE and the commutator
  bound is +∞ (`docs/SCOPE_MATRIX.md`).
- The label statements of S4 refer to the matrix whose clusters S4 describes (`docs/proofs/labels_underflow.md`,
  Corollaries S4′ and C12′; UNVERIFIED (D-12)). When S1 certified the operator against the spec outside a sector, S3 and
  S4 concern the declared model, which lies within the model shift σ of S1 of the Hermitian part of the reference built
  from the spec: `labels_hook` adds the term 2σ‖S‖₂, formed as `mul_up(2σ, s̄)` with s̄ = max(‖S‖₁, ‖S‖_∞) bounded
  above, to the commutator bound of a C-12 label and records it in the new field `hypothesis.record.model_shift`
  (`sigma`, `S_norm_bound`, `term`, `statement`); a record with σ = 0 is unchanged, and a σ that is not a non-negative
  number is taken as +∞. The commutation that an exact label of S4 needs is established for the declared model in
  addition to the test of the built matrix: up to `Options.exact_max_dim` states on the exact matrix of the spec
  (`checker.exact_matrix`, the contributions summed exactly, so that terms that cancel are allowed: in the Heisenberg
  chain written with xx, yy and zz terms, the parts of S^x S^x and S^y S^y that change S^z by ±2 cancel), and above it
  by the new `construct.contributions_cross`, which asks that no nonzero contribution join two values of S; a spec that
  fails has its exact labels NOT-CERTIFIED (commutation unverified), with the new field `commutation_note`. Above
  `Options.exact_max_dim` a model written with terms that cancel (the Heisenberg chain written with xx, yy and zz terms)
  therefore keeps its exact labels NOT-CERTIFIED, with σ = 0 as well; below it such a model can have its exact labels
  CERTIFIED again, as in 3.3.1. When S1 does not certify a producer matrix, the commutation test and the commutator
  bound use that matrix, whose clusters S4 describes; before, both used the reference built from the spec, and a
  producer matrix 10⁻⁹ away from a spec that conserves N had both kinds of labels of N CERTIFIED
  (`tests/test_labels_underflow.py`). This closes the open item of round 15 on the model shift.
- `docs/proofs/verify_C-07b.py` has a new part R that checks the M5 intervals against the exact moments in Fractions for
  exact eigenvectors with s = η = 0, where the rounding term alone carries the bound, with a negative control that
  removes that term and two graded controls (run record `docs/proofs/runs/verify_C-07b_r15.txt`: 815 cases of part R, 0
  violations; without the rounding term the interval misses the exact moment in 717 of 755 moments, with the term halved
  in none, so its margin exceeds a factor 2, and at O near 2⁻⁵³⁰ without its additive parts in 186 of 186). New
  derivations `docs/proofs/labels_underflow.md` and `docs/proofs/moments_underflow.md` with verify scripts, run records
  and independent re-derivations (`docs/proofs/independent/`); corrections in `E-07_davis_kahan.md`, `C-07_moments.md`
  and `C-07b_spectral_bounds.md`; `docs/limitations.md`, `docs/schema.md`, the open items and `VERDICTS.md` updated.
- Statuses change by design in these cases, which the measurement below does not see because the tests that show them
  were rewritten with the code: a label record of S4 or C-12 that was INCONCLUSIVE (UNDERFLOW_RISK) only because an
  entry of a cluster vector lay below 2⁻⁹⁰⁰ is now decided; M1, and M2 and M3 under their unchanged hypothesis, are no
  longer INCONCLUSIVE because a bound h_k on ‖H‖ᵏ fell below 2⁻⁹⁰⁰ (for example ‖H‖ near 6e-11 with K = 28);
  `commutator_bound` returns +∞ (3.3.1 a finite number) when H or S is not exactly Hermitian, so a C-12 record that a
  caller builds on it is INCONCLUSIVE; decisions on general lattices or allowed values can change in either direction
  (the float lattice 0.1 no longer gives fl(3·0.1) as a label, and a value that 3.3.1 accepted on a rounded distance is
  refused); and records above 2^26 are INCONCLUSIVE (FP_GUARD_RANGE).
- Record changes measured on the test suite (21 test files; 495 records matched by test, function and call index on both
  sides: 84 of S4, 145 of C-12, 137 of `commutator_bound`, 75 of `certified_moments`, 2 of `moments_from_certificate`,
  18 of `certified_chebyshev_moments`, 34 of `spectral_bounds_from_certificate`; records of rewritten tests are not
  matched): no status changes among them and no change of S4 labels or bounds. In the normal range the bounds are lower:
  `commutator_bound` 132 of 137 by 1 to 16 ulps (median 3); the C-12 bound 32 of 145 by 1 to 8 ulps (median 3.5); M1 403
  of 459 by 1 to 23 ulps (median 9), and 1 higher by 1 ulp (a bound of 6.4e-291 that the additive term carries);
  `moments_from_certificate` 7 of 7 by 3 to 8 ulps; M5 96 of 136 by 2 to 18 ulps and 260 of 260 in
  `spectral_bounds_from_certificate` by 4 to 64 ulps (median 12). Where a bound is subnormal it is larger, carried by
  the additive terms: 4 commutator bounds (33 ulps), 2 C-12 bounds (63 and 86 ulps), 23 M1 bounds (7 to 1159 ulps;
  1.5e-323 becomes 5.74e-321) and 40 M5 bounds (9 to 10 ulps). Texts: 19 C-12 records write a label 0 as 0.0 (their
  statement with it), 3 C-12 statements and 1 S4 reason name the failed condition of the decision, and 3 S4 and 3 C-12
  UNDERFLOW_RISK reasons cite the scan of S only. The record hashes of C-12, M1 and M5 records change with these values
  and with the assumption strings.
- Record changes of round 15b, measured the same way on the same 21 test files (497 records matched): no status change
  and no change of a certified label. The 78 C-12 records written through `certify` with a model shift (σ from 3.9e-14
  to 6.8e-14) have the field `model_shift`, a commutator bound larger by the term (by 2.3e-13 to 5.8e-13 in the normal
  range; in 4 records from 1.07e-314 to 5.54e-313), a label bound D larger by 4.2e-13 to 1.4e-12 (74 records; 2 more in
  the subnormal range, 2 stay +∞) and, in 72, the statement that prints the commutator bound with it. The other 68 C-12
  records, the 85 S4 records and the 137 records of `commutator_bound` are unchanged bit for bit. The change of the
  exact labels and of the matrix used when S1 fails is not seen by these tests (none has a spec with such contributions
  or a producer matrix that S1 fails with labels requested); it is shown by the three new tests. A C-12 record through
  `certify` can change from CERTIFIED to INCONCLUSIVE where the term brings D to half the lattice spacing.
- In the experiment `experiments/m6_spectral_bounds.py` (Heisenberg ring, N = 8, 10, 12, 14, K = 32, 64, 128; main
  8a60887 against 6df18b4, whose code is that of 238c4aa) no status, interval or bound of the result file changes except
  the largest moment half-width, which is lower in all 12 runs by a relative 1.3e-14 to 6.4e-14.
- Round 16, the model shift in any range (`docs/proofs/appA_model-shift.md`, the correction of 2026-12-08).
  `_builder_shift` returns the value of 3.3.1 bit for bit where the product of the row and column sums is a normal
  number and the additive terms for products that underflow lie within its slack; otherwise it returns γ_W/(1 −
  γ_W)·√(r+X)·√(c+X) + E, every operation rounded upward. That value is positive where 3.3.1 gave 0 or too little
  (couplings near or below 10⁻¹⁵⁴: a spin-1 pair at 10⁻²⁰⁰ gives 3.37e-215, exact error 2.05e-216, where 3.3.1 gave 0),
  and a value below 2⁻⁹⁰⁰ makes S2 and the statements that rest on it INCONCLUSIVE (UNDERFLOW_RISK). A nan shift (3.3.1)
  is now +∞; a spec whose couplings are all 0 keeps the shift 0. S1 is FAILED for a spec that is not Hermitian (tested
  exactly up to `Options.exact_max_dim` = 4000 states, 0.1 s at 2048 states, and through a necessary condition above;
  3.3.1 certified the Hermitian part of the build under the name of the declared model), with the new evidence field
  `spec_not_hermitian`, and for a spec with a leaving contribution whose amplitude or its square underflows (the leak is
  at least 2⁻¹⁰⁷⁴; 3.3.1 reported 0). A model shift that is not finite (couplings of size about 10¹⁵⁴ and above, where
  the product of the row and column sums overflows) now makes S1 INCONCLUSIVE (NONFINITE_BOUND; its summary says that
  the model shift is not finite) where 3.3.1 certified it; no statement that rests on S1 is CERTIFIED (3.3.1 certified
  S2 against a producer accuracy target of +∞), and the exported radii are +∞ where they dropped the shift, also for a
  sector lift shift that is not finite, so that `crossings` and the sweep form no interval from them. The variational
  record of a spec operator (`certify_variational(spec=...)`) takes the same shift: `operator.model_shift` is
  3.37·10⁻²¹⁵ for the spin-1 pair with couplings of size 10⁻²⁰⁰, where 3.3.1 gave 0 (statuses unchanged). An S1 that is
  FAILED because the spec is not Hermitian names, in the new field `spec_not_hermitian.first_pair`, two basis states
  whose entries are not complex conjugates, with both values (±inf beyond the binary64 range), and gives a
  `next_action`: write the conjugate term with the conjugate coupling.
- Record changes of round 16, measured on 25 test files (the 21 above and four that call `_builder_shift` or
  `check_model_fidelity`; 1065 records matched, 320 of `_builder_shift` and 248 of `check_model_fidelity` among them):
  against 8be554f no status change and no change of a value other than the 78 C-12 records of round 15b; the records of
  `_builder_shift` and `check_model_fidelity` are unchanged bit for bit. Against the code of round 15b none of the 497
  records matched there changes (`docs/proofs/runs/record_changes_numerics-3.4_r16.csv`). Against c80841e (round 16b;
  the same 25 files, 983 records matched) the records of four tests whose model shift is +∞ change, as intended: S1 goes
  from CERTIFIED to INCONCLUSIVE (NONFINITE_BOUND), in `tests/test_nonfinite_followups.py` and
  `tests/test_small_followups.py`; no other status and no value changes. The 25 files contain no model written with
  cancelling terms, whose exact labels round 16b certifies again below `Options.exact_max_dim`
  (`docs/proofs/runs/record_changes_numerics-3.4_r16b.csv`).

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

### Decision D-62 (`docs/d62-adopt`)
- Decision D-62 (adopted by Sarang Vehale on 3 December 2026, wording amended and adopted on 8 December 2026): a
  derivation document in docs/proofs/ may have the status `Verified under D-62`, resting on a machine check, an
  independent re-derivation and a review by three reviewers, all tied to one content and one source of the mapped
  functions; none of the three is a check by a person. Text: docs/project/decisions/06_d62_verified_derivations.md;
  docs/proofs/REVIEW_ROUNDS.md lists the cited review rounds. At this merge no document had the status; twelve have it
  in this release (see the section on `docs/d62-proofs`). No statement of a certificate changes.
- STYLE.md rule 4, the Trust levels paragraph, four docs/lean files, the blog, the roadmap and the open items
  now name D-62 as adopted; the proposal of 11 November 2026 (last changed on 18 November 2026) is marked superseded.
- The docs lint now accepts a backticked span with a claim word only when it is the status name or the bare word.

### Verdicts on the E6 survivors (`fix/e6-verdicts`)

- `docs/results/E6_verdicts.md` gives a verdict with its reasoning for every E6 survivor that `e6_classify.py` put in
  'needs inspection' (finding RA-25): 15 of the 3.1.0 run, 18 of 3.2.1, 19 of 3.2.3 and 10 of 3.3.0, 62 rows for 54
  distinct sites. A verdict is one of equivalent (no input changes an output), benign (an output changes, but no
  status and no certified number; last-bit differences of a bound that stays valid, caused only by another blocking or
  summation order, count here), test gap (a status or a certified number changes and what the mutant states is shown
  true by an argument in the reading, or it ends in an exception or a refusal) and soundness-relevant (a shown false
  statement, or a certified number neither shown true nor refuted; a wrong FAILED, a wrong 'not consistent' of a
  public check, a CERTIFIED against the documented accuracy target and a false interval in a record's statement text
  count here). Over the 62 rows: equivalent 9, benign 6, test gap 24, soundness-relevant 23; for the cited 3.3.0 run:
  equivalent 2, benign 0, test gap 1, soundness-relevant 7. The 9 rule-classified survivors of 3.3.0 have verdicts in
  a separate table that is not counted (four soundness-relevant); a rule class is not a verdict. The verdicts replace
  the suggested readings of the worksheets where they differ. No defect of the code was found and no statement of an
  evidence run changes: the records were produced by the unmutated code.
- `tests/test_e6_verdicts.py` pins every test gap and soundness-relevant survivor, counted or rule-classified, with
  the input of its reading (for example the two-site chain on which the mutant of `checker.py:403` of 3.2.3 certifies
  a lowest eigenvalue that is not the lowest, the sum on which the mutant of `fp.py:597` of 3.3.0 makes `exact_sum`
  return 1.75 for 1.25, and the imaginary vector of the conjugate sector that the mutant of `exact_sectors.py:349`
  certifies). The S3 memory estimate of 3.1.0, rewritten since, is pinned in its current form.
- `experiments/e6_pin_check.py` checks, by default, 54 mutants in the current code: those of the test gap and
  soundness-relevant survivors and of the benign and rule-classified survivors that have tests (table `PINNED`). Each
  entry names the module, the text of the source line, the operator and the tests that pin it, so a site is found by
  its line rather than by an index that moves when the module changes; a line that is gone is reported as 'site
  moved'. The test files first run on an unmutated copy; a mutant counts as killed only when pytest returns 1 with at
  least one of the entry's named tests among the FAILED tests, and the record `docs/results/e6_pin_check.json` keeps
  each failure's message and the source and test fingerprints of the tree. All 54 mutants are killed. `--set 3.2` runs
  the eight of 3.2.2.
- `make_numbers_apps.py` reads the verdicts of an E6 run without `inspection.json` from its section of
  `docs/results/E6_verdicts.md`, checks the source and tests hashes stated there against the run's `environment.json`
  (a missing hash fails) and the rows against the survivors of `classification.json`, and counts the verdicts (new
  macros `MutVerdictEquivalent`, `MutVerdictBenign`, `MutVerdictTestGap`, `MutVerdictSoundness`). A test gap or
  soundness-relevant row counts in `MutGapsClosed` when the pin-check record shows its mutant killed with one of the
  row's tests failing; `MutGapsClosedStamped` is written only when the pin-check record was made on a clean tree with
  the same source and tests hashes as the tree the script runs in, otherwise it is pending.

### Development after 3.3.0 (`fix/post-3.3.0`, formerly the section [3.3.1.dev0])

- `spectral_bounds_from_certificate` names its accepted keywords in its docstring, and `spectrum_lower=None` now means
  "not given": the certificate's proved bound on the lowest eigenvalue is used, as without the keyword. In 3.3.0 an
  explicit None set it aside and the Gershgorin discs were used (sound, but wider), so the M5 and M6 records of the
  certificate entry called with `spectrum_lower=None` change: a narrower spectrum interval, another Chebyshev map and
  other moment intervals and bounds. A number given as `spectrum_lower` is still a declared bound that replaces the
  certificate's; `spectrum_lower=chebyshev_interval(H)['gershgorin'][0]` gives the discs alone
  (`tests/test_spectral_entry_checks.py`).
- `distribution_bounds` compares the `record_sha256` of an M5 record whose M5 is CERTIFIED with the hash of its body
  and raises ValueError if the hash is missing or differs, so a record changed after its hash was written is refused
  (open item B N14, part 2, of round 8b). The comparison is an integrity check, not a signature: a record edited and
  rehashed passes, and keys starting with '_' are outside the hash. `check_record=False` takes the intervals as given,
  for negative controls; its output says so in `distribution['moment_intervals']` and in an assumption of M6, and a
  later call keeps the mark (the mark is inside the hash). An M6 record of 3.3.0, which has no such key and whose hash
  was written when nothing was compared, is labelled "not recorded" in a checked call and gets the same assumption; a
  label the module does not write is read as "taken as given"; the clause in the M6 summary names the cause.
- `tests/test_underflow_observations.py` records inputs that pass every scan of the underflow check and still make
  quantities of the M1 and M5 bounds subnormal or zero, and checks the intervals against the exact moments in
  Fractions. Three regimes: near ‖O‖ = 1e-170 containment is trivial (the exact moments are below the smallest
  subnormal number); near 1e-160 the intervals are carried by the additive term of `exact_dot` (2^-966 per left-out
  product; with it set to zero they fail); for ‖H‖ near 1e-10 with K = 27 and a small ‖O‖ by that term or T_N of
  `norm2_upper` (with both set to zero they fail). These are observations, not a proof: the no-underflow hypothesis
  stays assumed for such quantities (UNVERIFIED, D-12).
- The driver (`certify-ed reproduce`) starts the experiment scripts without PYTHONSAFEPATH, which takes their own
  folder off the module path (`from harness import Run` failed with it set), as the parallel workers already did.
- Squares of norm bounds under an upward rounding are formed as products, where they used the library power `** 2`:
  `enclosure._cluster_bound` on the path with the BLAS Gram matrix (an open item of round 9), and the same form in
  `compose.certify_low_energy`, `sectors.audit_sector` and `sectors.audit_label`. The slack (1 + 5u)^2 of `fro_upper`
  covers the rounding of the product. The bounds of 3.3.0 on these paths hold if the library power is within about
  three ulps of the correctly rounded square by the slack of the rounding table of `docs/proofs/thm2_polar-factor.md`
  (one ulp with the guard 1 + 3u of the independent verdict); on the BLAS Gram path the slack of `fro_upper` typically
  grows with n g, but the guaranteed slack is that of the table. This is a reading that awaits Sarang's check
  (UNVERIFIED, D-12), and no bound on the library function is established: on the Windows workstation `x ** 2` was one
  ulp off the correctly rounded square in 2 of 2000 random cases (the product never is). The statements that can
  change in their last bits are the cluster radii of S2 and the eigenspace bounds of S4 (through `_cluster_bound`),
  the isometry defect of `compose.certify_low_energy`, and those of the sector and label audits
  (`tests/test_cluster_square.py`, which also runs the BLAS branch with the budget set to zero and pins the values of
  the lines in `compose.certify_low_energy`, `sectors.audit_sector` and `sectors.audit_label`).
- `distribution_bounds` reads a `moment_intervals` label it does not write (null included) as "taken as given", with
  that cause in the M6 summary.
- The bound of the S4 quantum numbers is evaluated upward (`eigenspace.quantum_number_bound`, new mathematics in
  `docs/proofs/s4_quantum-numbers.md`, UNVERIFIED until Sarang's check, D-12; finding F20-1 of review round 12b).
  2κ + κ² is formed as η/(1 − η), which equals it, by a quotient bounded above: `kappa = 1/sqrt(1 - eta) - 1` rounded
  to nearest cancelled (0 for η below 2^-54, where κ is about η/2), and the κ term had seven operations, among them a
  library power, under one `up` that covers about six roundings. Every product, sum and quotient of the bound now
  takes one step outward (`fp.mul_up`, `mul_down`, `div_up`, new, as `add_up` and `sub_down`), and the constant
  γ_{w+n+4} is bounded above (`fp.gamma_dot_up`). No wrong 3.3.0 bound is known: the rounding allowance carried the
  shortfall. The S4 bound moves by up to about 3.5u‖S‖ (the κ term), or by up to about ten ulps of the bound where it
  is large (the outward steps), mostly downward (the 3.3.0 κ was usually rounded up; smaller by 0.012 to 0.97 per cent
  on 15 label records of three small models), so a label status can change in either direction where half the spacing or
  a distance to a label lies that close to the bound; expect the S4 bound leaves to differ from 3.3.0 in the next
  evidence comparison. `certify_quantum_numbers` now refuses an S that is not exactly Hermitian (NOT-CERTIFIED), records
  the norm it used and whether it was given (`S_norm_bound`, `S_norm_given`, `S_hermitian`), refuses a given norm that
  is negative, not a number or below the largest component of an entry of S, forms the rounding term with
  `inf_norm_upper(S)` whatever norm is given (its derivation uses ‖S‖_∞), and uses the complex constant when S is
  complex and the vectors are real. Its arguments, and the contraction error below, are converted to binary64 upward by
  the new `fp.upper_float`.
- The Lemma 5 term of the variational record (`theta_source_vs_contracted`) is evaluated the same way: the
  denominator (‖ψ̂‖_lo − e)² from `sub_down` and a product bounded below, where it used `(xl - e) ** 2` (the second
  power named in the open items of round 12). The contraction error of the trial state is converted to binary64
  upward first: an `np.float32` error made NumPy 2 form x̲ − e in binary32, which did not bound it (found by the
  independent re-derivation; the Lemma 5 term could fall below its bound; NumPy integers above 2^53 are compared as
  Python integers), and a nan or negative error, which left no term and stored nan, and a bool, a string or another
  object that is not a real number (3.3.0 passed numeric strings through float()), are now recorded as inf with a
  note. `tests/test_s4_quantum_numbers_fp.py` checks
  both evaluations in exact rational arithmetic; `docs/proofs/verify_s4_quantum-numbers.py` (200 000 cases per
  helper, four negative controls); the independent re-derivation is in `docs/proofs/independent/` and `VERDICTS.md`.
- Review round 13b (branch `fix/s4-nits`): `fp.upper_float` takes a sign test (`nonnegative=True`, on the given value,
  so that a negative Fraction or Decimal that rounds to -0.0 is refused), compares finite Decimals as Fractions (no
  float operation under a trapping decimal context) and refuses NumPy durations and dates; the S4 record also holds
  the infinity-norm bound of the rounding term (`S_inf_norm_bound`) and, for a non-Hermitian S, a reason that names
  `construct.hermitian_part`; tests for the dense Hermitian test, an imaginary largest entry and the conversion of
  the arguments; the verify script checks Lemma C and Lemma E with a separate infinity-norm bound.
- Review round 13c: a nonzero Decimal with |x| >= 10^309 or |x| < 10^-324 is decided from its adjusted exponent
  (the Fraction of round 13b grows with the exponent: `Decimal("1E+999999999999999999")` did not return); the step
  from Omega to +inf in `upper_float` runs without NumPy's overflow flag; the reason text for a non-Hermitian S says
  that a certificate of `construct.hermitian_part(S)` is about that matrix; tests pin the refusal of a norm below an
  imaginary entry, the conversion and sign test of `S_round` and of the contraction error, and the Decimal shortcut;
  the verify script checks that +inf is returned only above Omega.
- The labels of approximately conserved operators (C-12, `davis_kahan.approximate_symmetry_label`) take what review
  round 13 gave the S4 labels (open item A F25-4). The bound D is evaluated by the new
  `davis_kahan.symmetry_label_bound` with one outward step per operation (`docs/proofs/c12_labels.md`, Lemma D;
  UNVERIFIED, D-12), where 3.3.0 used one guard `up` per term over library operations; the arguments are converted
  outward (`fp.upper_float`, and the new `fp.lower_float` for the lower end of J and the separation), and the width of J
  is bounded above in the numerator and below in γ₀ = sep + w/2, which 3.3.0 formed from the upper bound of the width
  (above the exact value by less than one ulp in 701 of 40 000 checked cases). The function now refuses an S that is not
  exactly Hermitian (NOT-CERTIFIED, with a reason that names `construct.hermitian_part`), a given norm that is not a
  non-negative real number or lies below the largest component of an entry of S, and a commutator bound that is not a
  non-negative real number; it forms the rounding term with `inf_norm_upper(S)` whatever norm is given, records
  `S_norm_given`, `S_inf_norm_bound`, `S_hermitian`, the converted level enclosure and γ₀, and reports an invalid
  argument as INCONCLUSIVE with its reason. The bound moves by −7 to +5 ulps on ordinary arguments (median −3); the
  3.3.0 evaluation fell below the exact D only for norms of S below about 10⁻²⁹², where products underflow.
  `tests/test_c12_labels_fp.py` checks the evaluation in exact rational arithmetic and pins it bit for bit;
  `docs/proofs/verify_c12_labels.py` (50 000 argument sets in five regimes and 5 000 in which the rounding term decides,
  six negative controls). The nits of round 13d: the step of `upper_float` runs without NumPy's overflow and underflow
  flags, the edges of its Decimal shortcut are tested from both sides, its zeros are pinned, and the tests use a NumPy
  duration with a unit.
- The independent re-derivation of `docs/proofs/c12_labels.md` found that the rounding term of the C-12 and S4 labels
  (Lemma 5 (b) of E-07) has no underflow term: an S of subnormal size (5000·2⁻¹⁰⁷⁴ I on 256 sites) gave a computed label
  120·2⁻¹⁰⁷⁴ from the eigenvalue of S with a bound of 13·2⁻¹⁰⁷⁴, and a wrong CERTIFIED value with declared values.
  `approximate_symmetry_label` and `certify_quantum_numbers` now scan S and the cluster vectors (`fp.underflow_scan`,
  the no-underflow hypothesis INT-01): a nonzero entry below 2⁻⁹⁰⁰ makes the record INCONCLUSIVE with reason code
  UNDERFLOW_RISK; `underflow_check=False`, passed from `Options(underflow_check=False)`, assumes the hypothesis. Both
  corollaries name it, and the eigensolver allowance is stated for the value 10g²u(1 + η)S_r the bound uses. A bound
  that is not finite is INCONCLUSIVE (it was CERTIFIED-INTERVALS with an infinite bound); every C-12 record holds the
  commutator bound, the level enclosure and γ₀. `certify` passes the C-12 labels J = [a − ε, b + ε] with exact ends
  (Fractions), the interval from which the separation is measured: it passed the hull with the members' Theorem 1
  intervals (equal to it on the clusters observed), with ends rounded outward, so that γ₀ = sep + w/2 could exceed what
  the other pairs' enclosures support by up to half the two roundings (review round 14; the reviewer's argument that the
  bound stayed valid is in section 5 of `docs/proofs/c12_labels.md`). Every S4 cluster record for which a cluster bound
  exists now holds ε and J rounded outward (`eigenvalue_bound`, `eigenvalue_enclosure`; +∞ and [−∞, +∞] when the bound
  is not finite), with or without approximate symmetries, so the body hashes of S4 statements change; `fp.lower_float`
  returns +0.0 for a zero of any type. With the exact ends the bounds of the C-12 records fall by up to about 0.1 per
  cent where the width of J is the main part of the symmetry term (about 1 per cent for levels near 1000 with a width of
  10⁻¹¹), and rise by about ulp(level)/γ₀ relative elsewhere; γ₀ is lower by a few ulps of the level, and the recorded
  level enclosure is tighter by an ulp at one or both ends in part of the records. No label status changed, on the
  records of the test suite or in 100 C-12 records of six certify runs (measured by a reviewer in round 14b, not
  reproduced by a script in the repository); the library's operators have
  entries far above 2⁻⁹⁰⁰. Tests pin the interval `certify` passes and the separation measured from it, the record for a
  cluster bound that is not finite, the hand-over of `underflow_check` to every label function, the scan of the cluster
  vectors, the downward conversion of sep and of the lower end of J, and each term of D (with a regime in which the
  rounding term decides); the suite runs both label verify scripts at reduced size (review round 14).
- The review nits of round 12e: the pin tests of `certify_low_energy` and `audit_label` have docstrings and an exact
  containment check, and the two lines of `tests/test_cluster_square.py` longer than 120 characters are wrapped.
- The computational source hash changes (spectral_bounds.py, cli.py, enclosure.py, compose.py, sectors.py,
  eigenspace.py, fp.py, variational.py, davis_kahan.py, certify.py, the version).

## [3.3.0] — 2026-11-28 (branch `release/3.3.0`; the tag `v3.3.0` and its evidence run follow the merge)

3.3.0 releases the work of `dev/3.3` and of the review rounds 1 to 10 on main. New statements: M5 (Chebyshev moments)
and M6 (bounds on the integrated spectral weight) join the moments record family of 3.2.0 (M1 to M3; M4 stays
NOT_IMPLEMENTED); their derivation C-07b, and C-07 with the accounting of rounds 8b to 10, are UNVERIFIED until
Sarang's check (D-12). Every derivation in `docs/proofs` awaits that check; those with parts marked UNVERIFIED are C-04,
C-07, C-07b, D-01, D-02, D-03, E-02, E-03, E-04, E-05, E-07, appendix A, fp_modulus-up, int05_underflow and
thm1_fp-accounting (`VERDICTS.md` gives the status of all of them and the independent verdicts). New paths: GPU products
with a device probe (D-05), the worker pool (D-04), external verifiers of the Lean product (N-04), the non-Hermitian
statements (E-02, N-13) and the exact re-check of N-11. Soundness fixes: repeated entries summed at the start, inputs
in a narrower format than binary64, upper bounds for complex moduli, non-finite bounds giving no statement, inner
products and sums at the top of the range. The declared version floors are tested on Python 3.9 and 3.10. The
sections below keep the order in which the changes were made, the newest first.

`dev/3.3` starts at `v3.2.2`, merges `fix/3.2.3` (tag `v3.2.3`) and carries everything of [3.2.3] and [3.2.2] below. The integration sets the version to
3.3.0.dev0, lets `parallel.process_memory_cap_mb` read the cap through `cost.process_memory_cap` (the reader of the
3.2.2 memory gate), so that the worker budgets and the gate see the same limit, and widens the version pattern of
`tests/test_review_fixes.py`.

### Release 3.3.0: version and the round-9 follow-ups

The version is 3.3.0 in `pyproject.toml` and `certify_ed/__init__.py`. The computational source hash changes.

- M5 records: `certified_chebyshev_moments` names each end of the spectral interval from the bound in use
  ("lower: …; upper: …" whenever a bound is given): a caller's text stays behind "declared by the caller, not checked",
  a declared bound that the Gershgorin discs beat is named as such, and a `spectrum_source` without a declared bound
  is refused at both entry points. `spectral_bounds_from_certificate` passes the certificate's bound as proved
  through an internal function, so that no caller can record a bound of its own as proved; the record keeps it under
  `chebyshev.proved_bounds`.
- M1: the underflow check also scans the bounds h_1, …, h_K on ‖H‖ᵏ (found by the stage test at ‖H‖ near 1e-160:
  inputs above 2⁻⁹⁰⁰ do not keep them out of the subnormal range when ‖H‖ is small and K large); when one is below
  2⁻⁹⁰⁰, M1 to M3 are INCONCLUSIVE with UNDERFLOW_RISK. The scan is a partial proxy: other products of the M1 and M5
  bounds can still underflow on inputs that pass it, and the hypothesis stays assumed for them, as C-07 Lemma 3,
  C-07b, `docs/limitations.md` and the open items say (round 10 of the review).
- Release: `CITATION.cff` and `.zenodo.json` name 3.3.0 (2026-11-28), and the one-version test compares them with the
  package in a release. `packaging/conda-forge/meta.yaml` keeps 3.1.0 and the sha256 of its sdist until 3.3.0 is on
  PyPI (checklist section 6: the sha256 is that of the published sdist). Documents that say "since 3.3.0.dev0" name
  the development version in which a change was made and are not changed.
- Release record (suites at 3530ce8, the last code commit; computational source hash ba23c806f5b559f2 on the clean
  tree, as at cab66c6): Windows, Python 3.11.17, 2260 passed, 84 skipped (in a worktree, where one test needs a full
  checkout); Linux, Python 3.12.3, 2217 passed, 122 skipped; Python 3.9.25 floor 2050 passed, 276 skipped; Python
  3.10.21 floor 2083 passed, 243 skipped; GPU test files on an H100, 966 passed, 52 skipped, the device probe holding;
  0 failed everywhere. `docs/proofs/runs/verify_C-07b.txt` was made at be9c6aa, before the M5 body moved into
  `_chebyshev_moments`; the move changes no number (the readings of round 10b reran the script and compared M5 and M6
  records between 9d14b2d and 3530ce8), and the script is run again with the evidence run.
- Evidence run (D-44): `results/run_full_20261128`, from a clean clone of the tag on the shared Linux host with the
  package versions of the Windows environment (the workstation had too little free memory on 28 November; the
  departure from D-54 awaits Sarang's confirmation): every
  step ok, tests 2271 passed and 73 skipped, `make_numbers.py` 44/44, `make_numbers_apps.py` 61/61, E6 45 of 64
  mutants killed; against the 3.2.3 run every MISMATCH leaf names the memory-cap mechanism of the platform or the
  number of tracked files. The run covers E0 to E10 and the tests; the new statements of 3.3.0 rest on their own
  result documents (`docs/results/RESULT_evidence_run_3.3.0.md`).
- `spectral_bounds_from_certificate` does not name its five accepted keywords in its docstring, and an explicit
  `spectrum_lower=None` sets the certificate's bound aside (sound: the discs give the wider interval); both are left to
  the next development version, since a docstring change moves the source hash.
- `moments._gram_defect_bounds` forms the square of the Frobenius bound as a product, not with the library power.
  The same square in `enclosure._cluster_bound` touches certificates and is left to a branch of its own (open items).
- `tools/lint_docs.py` stops with its usage and exit code 2 when no file or directory is given; before, it checked
  nothing and reported 0 problems.
- `tests/test_moment_bound_stages.py` runs at K = 3: it also rebuilds the recursion of D in M1 and, in M5, the local
  error with the subtraction term and the two accumulations, each checked upward in exact rationals. It pins the norm
  power through `M_norm_upper`, has two M1 cases whose norm power falls into the subnormal range (where only ULP_MIN
  keeps it above the exact power), and a negative control (plain additions in place of `add_up` fail).
- C-07 Lemma 3 and C-07b Lemma 7: the summation term reaches the argument of the `up` through up to six roundings,
  also within its factor.
- C-07 section 3 names the functions and variables instead of line numbers.
- Labels: where the Gershgorin discs beat a declared bound, the caller's text stays in the label.
- `test_the_norm_power_scan_at_its_boundaries`: a norm near 1e-100 at K = 2 (no finding) and K = 3 (from k = 3),
  and near 1e-140 at K = 2 (from k = 2, where h_2 lies between 1e-308 and 2⁻⁹⁰⁰).
- Tests: `test_each_end_is_named_from_the_bound_in_use`; the source tests use a declared upper bound below the discs;
  the private argument is refused at both entry points.

### Round 9 of the review: the norm power, records and checks

The computational source hash changes. M1 can grow in the terms that carry ‖H‖ᵏ, by a relative amount of at most about
10ku; M5 and M6 values do not change, only the spectrum-source text of their records.

- M1: ‖H‖ᵏ is formed by repeated multiplication, each product rounded upward (`up`, + ULP_MIN for a product in the
  subnormal range), instead of the library power, whose error the standard model does not cover. C-07 Lemma 3 states
  it (h_k) and counts the roundings inside the `up` of b_k (at most four relative errors against 1 + 8u); C-07b Lemma 7
  does the same for M5. C-07 section 6 records that the accounting of Lemma 3 changed in rounds 8b and 9 and is
  UNVERIFIED until Sarang's check (D-12).
- M5 records: `spectral_bounds_from_certificate` names both ends in `spectrum_source`. The lower end names the
  certificate, or the Gershgorin discs where they give the larger bound; the upper end names the discs, or "declared by
  the caller, not checked" with the caller's text in brackets. A `spectrum_source` without `spectrum_upper` is refused
  there, and `chebyshev.proved_bounds` says that the interval uses the larger of the two lower bounds.
- `docs/proofs/verify_C-07.py` prints the same header as `verify_C-07b.py` (arguments, commit, tracked changes,
  versions). Part A checks also the orthonormal columns perturbed by 1e-3 with eta declared as an upper bound on their
  Gram defect (its own generator, so parts B and C draw the same numbers). Both scripts report a negative control that
  did not fire apart from the violations.
- Open items: the section of round 8 is a paragraph, as the style check of `docs/project` requires.
- Tests: `tests/test_moment_bound_stages.py` forms the stages of the M1 and M5 bounds at K = 1 (two members, real and
  complex), requires the recorded values and bounds bit for bit, and checks each upward stage and the bound against
  exact rationals; `test_the_source_names_the_gershgorin_end_where_it_is_larger`; the source test covers a declared
  upper end with a text and a refused source.

### Round 8b of the review: accounting, records and small corrections

The computational source hash changes. In a rerun of the ring check (N = 8 and 10, K = 32, one thread) the two
largest moment half-widths grow by 9 and 7 ulps and one fraction end by 1 ulp; the other values of the record are
unchanged except the spectrum source, which names its end. `docs/results/RESULT_m6_spectral_bounds.md` had said
one or two ulps after 6aeefe1; the moves then were 6, 4 and 1. M2, M3 and M6 take the M1 and M5 intervals and can move with
them; no status of the ring rerun changes, and `certify()` uses neither module, so its certificates change only in
the source hash.

- Accounting: in M5 and M1 the three rounding terms of each cluster member are added upward and summed over the
  members with `math.fsum` (inf when that sum overflows, where `math.fsum` raises), and the last addition of the
  bound is rounded upward. In M1 the two bound vectors (e_y and the matvec bounds) carry `up` after `norm2_upper`, as
  in M5 since round 8. C-07 (Lemma 3) and C-07b (Lemma 7, the definitions of ε(z) and b_j) say so; for e_y the count
  is five relative errors, not four.
- Records: M5 and M6 list `moments.CLUSTER_RECORD` among their assumptions. With the certificate's lower bound and an
  upper bound from the caller, `spectral_bounds_from_certificate` names one source per end, keeps a caller's
  `spectrum_source` for the upper end, and records the proved lower end under `chebyshev.proved_bounds` instead of
  `declared_bounds`. The docstring of `distribution_bounds` says that the moment intervals are taken as given.
- `spectral_bounds._prove_and_bound` skips a candidate whose doubled margin overflows when scaled by 2^40.
- `tests/test_moments.py`: the equal-columns case uses a basis vector, whose squared norm is exactly 1, so that it
  separates the diagonal lower bound from the new one on every machine.
- E6: the cleanup handler does not pass a symbolic link to chmod; its docstring says that for a directory the bits
  matter on Windows only.
- Scope table: a Greek letter or a superscript k between angle brackets is written inside their math span.
- D-04: the results README, the open items and the roadmap name the second run.
- Open items: the two items of round 8 left for later (a control of the rounding term in Part A of
  verify_C-07b; the record hash in `distribution_bounds`).
- `docs/proofs/verify_C-07.py` stopped in Part A since the Gram defect check of the moments: it passed random,
  far from orthonormal vectors with s = eta = 0, which `certified_moments` now refuses. Part A checks the rounding
  term only and now orthonormalises its vectors (QR); its run file is redone at the head.
- Tests: `test_cluster_record_and_one_source_per_end`, `test_a_margin_that_overflows_skips_the_candidate`,
  `test_handler_does_not_chmod_a_link_target`, `test_a_letter_between_angle_brackets_stays_in_their_math_span`.

### Documentation and test corrections (round 7)

No code of the package changes; the computational source hash does not change.

- `tests/test_schema_conformance.py::test_structural_layer_rejects_the_scope_level_negative_controls` had no positive
  control, so a structural check that rejected every body would have passed it; it now requires the unmutated body to
  pass and at least seven scope-level mutants to be checked.

- `docs/limitations.md` and `docs/what_certified_means.md` still described INT-05 as open and the radii as scanned for
  underflow; since 3.2.0 the Theorem 1 radius and the cluster bound use the underflow-tolerant model and are not scanned,
  and the other standard-model bounds keep the 2⁻⁹⁰⁰ hypothesis with the input scan of INT-01.
- `docs/applications.md` set the peak committed memory of the first N-11 run (Windows) beside the peak resident set of
  the run of 22 November (Linux); it now names the two measures and says that they are not the same quantity.
- `experiments/make_scope_table.py` dropped Greek letters from the quantity column (the generalized row read
  "A x =  B x"); they are now written as LaTeX symbols. Round 8: it also dropped the superscript k of the moments row
  ("tr(P O H O)/g"), which is now written as `$^{k}$`, and a character without a spelling now stops the generator
  (ValueError naming its code point) instead of being dropped. `tests/test_make_scope_table.py` (three tests; the
  generator is outside the computational source hash, so the hash still does not change).

### Small follow-ups

No constant changes; statuses change only on the inputs named here. The computational source hash changes.

- **Non-finite imaginary parts.** A claimed value whose imaginary part is not finite is now a non-finite value: the
  conversion of claimed eigenvalues (`precision.claimed_reals`) makes it nan at every entry point that converts them,
  which are `certify`, `certify_hamiltonian` (QuSpin), `certified_sweep`, `exact_recheck_lowest`,
  `exact_recheck_sector_lowest`, `exact_eigenpair_radii`, `certify_generalized`, `certify_low_energy`, `enclose`,
  `residuals`, the Ozaki residuals, the interval-arithmetic residuals, `corroborate`, the ALPS reader and
  `write_bundle`. The rule for non-finite claimed values then applies: S2 and the exact re-checks are INCONCLUSIVE
  ("claim contains non-finite values"), `exact_eigenpair_radii` gives an infinite radius and lists the index under
  `non_finite_values`, `corroborate` is INCONCLUSIVE, and `enclose`, `certify_generalized`, the ALPS reader and
  `write_bundle` refuse it. Before, the imaginary part was dropped, and w + ∞i was certified as w by `certify`,
  `certify_hamiltonian`, `certified_sweep` and both exact re-checks. An object array of numpy complex scalars is now
  seen as complex: a non-finite imaginary part makes the value nan, and a finite one is recorded (the float conversion
  read the real parts). `invariants.spectrum_invariants` reads claimed values as certify does, so a non-finite imaginary
  part makes `compare_invariants` decide nothing (it compared the real part).
- **Real non-finite claimed values.** `exact_eigenpair_radii` raised a ValueError from the rational conversion for a
  real nan, and `write_bundle` wrote a real nan or infinity (whose readers then refused the file). `corroborate` is
  INCONCLUSIVE for a non-finite claimed value before any recomputation runs (`non_finite_values`; the tolerance is nan);
  for a real infinity it said CORROBORATED, since its tolerance was infinite. `exact_eigenpair_radii` has the key
  `non_finite_values` only when there is such a value, so the S6 evidence of finite claims is as before.
  `docs/schema.md` and the certificate schema name the S5 evidence key `non_finite_values` (a new optional evidence key:
  no version change, `docs/SCHEMA_RFC_PROCESS.md`).
- **Dropped finite imaginary parts.** The conversion is otherwise that of 3.x: a finite nonzero imaginary part is
  dropped (with numpy's ComplexWarning) and the statements concern the real parts, and a list of Python complex numbers
  is refused with numpy's TypeError. New: the claim record of `certify` then holds `dropped_imaginary_parts` (`count`,
  `max_abs`), an optional field (`certify_ed/schema.py`, `docs/schema.md`, the rendered schema), and `not_verified`
  names those parts, so that the report shows them; claims without such parts are recorded as before.
  `certify_hamiltonian`, `certified_sweep` and `claim_from_file` pass values that hold a nonzero imaginary part (a
  complex array, or an object array of numbers) to the claim as given, and other values in their float form, as at main
  (`precision.carries_imaginary_parts`; the QuSpin wrapper sorts them by their real parts, as before; `claim_from_file`
  converted every value to real, with no record), so the record is made there as well. The sector composition writes it
  into the sector's record (`precision.dropped_imaginary_parts`) and, summed over the sectors, into its own record
  (`count`, `max_abs`, `sectors`) and its summary. Where the record is not made: `certify_generalized`, `write_bundle`
  (which holds the real parts only), the ALPS reader and the exact re-checks drop finite imaginary parts as in 3.x,
  without a record (an open item, `docs/project/failures/05_open_items.md`); the section "Dropped imaginary parts:
  records at the remaining entry points" below says which make it now.
- **Sector composition.** A sector with a non-finite claimed value is INCONCLUSIVE before anything is counted, with the
  first indices and their number in its record (`non_finite_eigenvalues`, `n_non_finite`); a nan value was left out of
  the count, so the sector was reported MISSING and the composition FAILED, and w + ∞i was certified.
- **Symmetry entries.** An (approximate) symmetry entry given as an iterator, or as a mapping with keys besides 0, 1 and
  2, now gets the private copy and the widening record of a tuple entry; an iterator entry of `Options.symmetries` was
  read without either, one of `Options.approximate_symmetries` raised a TypeError, and a mapping with further keys was
  passed on as given. An entry of `Options.symmetries` is read by index, so a mapping {0: S, 1: lattice} is accepted in
  binary64 as well (it raised a TypeError; in float32 it was accepted through its converted copy); an iterator is read
  once, when `certify` starts, and an empty one is refused with that reason. A mapping entry without the key 0 or 1, and
  an entry without a length, are refused with the message of a sequence of the wrong length (a KeyError or a TypeError
  before); a malformed entry of `Options.symmetries` is refused when `certify` starts, whether or not S4 reads it
  (before, only when S4 reached the entry), so an entry that main accepted while S4 did not read it is now refused. An
  entry of `Options.approximate_symmetries` that cannot be read as (S, lattice[, allowed_values]) (empty, a mapping
  without the keys its length asks for, None, a number, a string, a bare sparse matrix) is refused with that message
  where S4 reads it (an IndexError, KeyError or TypeError there before); a dense 2-D array entry is read by its rows, as
  in 3.x. certify still passes such an entry on as given, so a run whose statements do not read it certifies as before
  (`tests/test_input_unchanged.py`). An entry that can be iterated but not indexed (a `dict.values()` view, a class with
  `__iter__` only) is read as its items, as 3.x unpacked it. The planner (`cost.narrow_input_mb`) counts a mapping
  entry, a values view and an iterable-only entry as a tuple entry (an iterator is not read there).
- **Operators of the moments and variational checks.** `certified_moments` and `certify_variational` refuse an operator
  or observable with non-finite entries, or with repeated entries that sum beyond the range, with that reason (they
  reported 'not Hermitian' with a nan difference); the check reads the values a sparse matrix holds, in every format,
  not spare capacity past nnz or DIA padding (`precision._stored_values`).
- **Other fixes.** `sectors.restrict_to_u1` drops stored zeros of the isometry before the row look-up (a stored zero in
  a row after the last row of the support raised an IndexError). S8 gives S2's reason code for a cluster whose pairs S2
  did not certify distinct because a radius is not finite: `NONFINITE_BOUND` for couplings of 1e200,
  `UNRESOLVED_VECTOR_NORM` for vectors scaled by 1e-170 or 1e155 (it had no code; its record marks such a cluster
  `radius_not_finite`); a radius that is infinite for another reason (a zero claimed vector) gives no code, as in S2;
  `docs/SCOPE_MATRIX.md` lists S8 under both codes. The figure helper `experiments/figures/_common.py` is renamed
  `_figcommon.py`: `docs/proofs` has its own `_common`, and in one test session the module imported first was used for
  both (an ImportError in `tests/test_nonhermitian.py`, depending on the test order); `tests/test_figures.py` is skipped
  when `experiments/figures` is absent (the source distribution).
- **Tests.** `tests/test_small_followups.py` (each case fails at the base bf567f9f, run with the new helper's import
  replaced by the 3.x conversion, except three that guard behaviour the base already has: no S8 code for a zero claimed
  vector, and two entry forms read as their items; the conversion control fails only on its assertions about the
  helper).
- **Open** (listed in `docs/project/failures/05_open_items.md`): for a claim with eigenvectors and a non-finite claimed
  value, S3, S4 and S8 give `NEEDS_EIGENVECTORS` ('the claim has eigenvalues only'); certificates with a non-finite
  claimed value, or with an `existence-only` enclosure, do not load under the default schema validation (as at main).

### N-11: the exact re-check of all 8 blocks

Records and documents only; no code of the package changes. The computational source hash does not change.

- The exact re-check of the nine-coupling crown (roadmap N-11), stopped after 3 of 8 blocks in the run of 11 and 12
  November, was run to the end: 8 processes, one per block, at the fixed shift `nine_coupling.SHIFT_APPENDED`, joined by
  `--combine` (code at 71f155df, pre-registered). Every count is 0, and the exact lower bound is lambda_min(H_0) >=
  -0.5498329145062226 (rounded down -0.549832915), 6.2e-11 above the lower end of the floating-point layer; it rests on
  the lemmas of the exact layer, which are marked UNVERIFIED. Records
  `lean/results/apps_next/n11_crown_nine_exact_8_blocks.json` and its pre-registration.
- `docs/lean/APPS_NEXT.md` (sections 0, 1, 3 and 8), `docs/applications.md`, `docs/project/failures/05_open_items.md`
  and the generated `docs/lean/VERIFICATION_REPORT.md`, `docs/project/roadmap/DEVELOPMENT_ROADMAP.md` (the N-11 row, in
  `tools/make_development_roadmap.py`) and `docs/project/CHANGELOG_PROJECT.md` (a row of `tools/changelog/after.tsv`,
  built by `tools/changelog/build.py`) state the result; each generator reproduced its file byte for byte before the
  change. `tools/make_verification_report.py` reads the new record when it is present and otherwise writes the report as
  before.

### GPU products: the device probe reads the moduli in the stored order

With the summing of repeated entries (the section below), `fp.abs_up` returns the summed matrix (indices sorted) and no
longer sorts the caller's matrix in place. The device probe (`gpu.probe`) checks the ordered kernels on matrices with
unsorted indices and took their moduli from `abs_up`, so the kernels read the moduli in another order than the values:
on the H100 of the GPU re-test of main (`bf567f9f`) the check `kernels_match_scipy` failed and every call with
`device="gpu"` used the CPU products (the device record says `used: false` with that reason; the certificates are those
of the CPU, and 13 tests of `tests/test_gpu.py` failed). The probe now takes the moduli on the stored pattern
(`gpu._moduli_in_stored_order`), and the ordered kernels and `DeviceCSR` refuse moduli on another stored pattern
(`gpu._same_stored_pattern`: shape, indptr and the first nnz indices, O(nnz) on the host when the arrays are distinct
objects, next to a transfer of the same size). Moduli whose index buffer only carries spare capacity past nnz are now
accepted, where the previous check refused them and the call used the CPU products. The device test of the products
compares with the summed matrix that `DeviceCSR` holds, as the CPU products do. On a host whose device passes the probe,
a certificate of `device="gpu"` now records the device as used in the S2 evidence (`device`: `used: true`, with the
device's product count and spot-checked rows) where it recorded `used: false` with the probe's reason; statements,
bounds and the CPU products do not change. The computational source hash changes.

### D-04: the worker pool measured on 16 pinned cores of a shared host

A new experiment and its record; no code of the package changes. The computational source hash changes (it includes
`experiments/`).

- `experiments/d04_speedup.py` times `parallel.certify_many` with 1, 2, 4 and 8 workers on the U(1) sectors of a
  Heisenberg chain and compares the body and the arrays of every certificate with those of the one-worker run, apart
  from the fields that record time (`timing`, `environment/created_utc`, the keys `seconds` below `statements`; matched
  by exact path and listed in the record). It records the cores the process may use, the load average, the CPU seconds
  of each run, and the id, status and reason code of every statement; its defaults are the configuration of the first
  measurement (N = 16, nup = 3 to 13). The record of 22 November was made by the first version of the script, which
  compared the statement records and arrays only, with keys dropped by substring, and recorded neither CPU seconds nor
  statement ids. `tests/test_d04_experiment.py` pins the comparison: the exact paths, equality of one- and two-worker
  certificates, and inequality after one ulp of a radius or a changed summary.
- First measurement, on 16 pinned cores of a shared Linux host (eleven sector claims of the chain of 16 sites,
  dimensions 560 to 12870; single runs): speed-up 1.77 with 2 workers, 2.58 with 4 and 2.75 with 8, bounded by the
  longest claim (111 s of 325 s; bound 2.92). The statement records and arrays equal the one-worker ones. In the sector
  nup = 8 S4 and S8 are NOT_CHECKED (no degenerate level among the claimed pairs); the sectors nup = 7 and 9 run S8,
  which is why they are the longest. `docs/results/RESULT_d04_speedup.md`,
  record `docs/results/d04_speedup_n16_20261122.json`; `docs/project/failures/05_open_items.md` and the D-04 row of the
  roadmap (`tools/make_development_roadmap.py`) say so.
- Second run (27 November, f5864761, the script with all additions): speed-up 1.77, 2.66 and 2.80; certificate bodies
  and arrays equal to the one-worker ones; the CPU seconds of the workers exceed the sum of their task times by 0.3 %
  to 2.1 %, so every worker had been waited for. Record `docs/results/d04_speedup_n16_20261127.json`, section "Second
  run" of the result document. The result document now says the Windows profile of nup = 7 is an unrecorded
  observation.

### Peak memory of the planner measurements on Linux

The planner tests measure the peak memory of a factorization in a child process (`experiments/portable.py`,
`peak_rss_mb`). On Linux it read `ru_maxrss`, which after fork (or vfork) and exec starts at the peak resident size of
the parent: inside a full test run the child reported the peak of the pytest process, and three tests of
`tests/test_planner.py` failed on Linux in the full suite only (measured peaks 129 MiB, 0 MiB and 268 MiB against
predictions of 854, 132 and 1373 MiB; they pass alone). On the Linux host of the GPU runs a child of a process holding
300 MiB reported `ru_maxrss` 324 MiB and VmHWM 12 MiB. The reader now takes VmHWM of `/proc/self/status`, the peak
resident set of the process itself (`ru_maxrss` where `/proc` or the VmHWM line is absent, as before; macOS and other
POSIX systems were not assessed for the inherited peak); the three tests pass in the full suite there. A new Linux test
runs the reader in a child of a process holding 300 MiB (it fails with the previous reader). The reader also serves the
peak-memory fields of the experiments' run records: on Linux, a record of a process started by a larger one may now read
lower than with the previous reader, which reported the larger of the two peaks; records of processes started by a small
driver and every Windows record are unchanged. The planner's constants are unchanged: they were calibrated on the
Windows development machine (`RECORDED_PEAKS` of `tests/test_planner.py`, from the C-17 runs of
`experiments/bench_whole.py`, and the factorization peaks measured there for D-08); no recorded Linux figure was
re-measured. No change to the package.

### Dropped imaginary parts: records at the remaining entry points

No constant or status changes; records gain an optional field. The computational source hash changes.

- `certify_generalized` writes `dropped_imaginary_parts` (`count`, `max_abs`) into the claim of its record when the
  claimed eigenvalues are complex with finite nonzero imaginary parts; the statement-record schema leaves `claim` open,
  so the schema is unchanged. The statements and enclosures are those of the real parts, as before.
- `exact_recheck_lowest`, `exact_recheck_sector_lowest`, `exact_eigenpair_radii` and `corroborate` add the same record
  to their result (a key present only then). `certify` passes real values to them (S6, S5), so certificates are
  unchanged; a test pins the S5 and S6 evidence of a claim with a dropped part.
- The ALPS reader (`read_alps_spectrum`) gives each sector the keys `energies_as_given` (the stored values when they
  hold a nonzero imaginary part, otherwise `energies`) and `dropped_imaginary_parts` (the record, or None).
  `claim_from_alps` passes the stored values to the claim, so that `certify` records the dropped parts and lists them
  under `not_verified`. Real energies, and complex energies whose imaginary parts are all zero, are read as before.
  Complex energies are read as h5py gives them or in the layout of the ALPS HDF5 archive (a trailing dimension of 2
  with the attribute `__complex__`); an energies dataset of more than one dimension in any other layout is refused
  (FormatError), where the reader flattened it before.
- Not recorded: the functions that return numbers only (`enclose`, `residuals`, the Ozaki residuals,
  `arb_residual_radii`, `spectrum_invariants`); `certify` passes them real values, and a direct call with complex values
  gets numpy's ComplexWarning, as in 3.x. `write_bundle` still holds the real parts only, without a record; a manifest
  field is a schema decision (`docs/SCHEMA_RFC_PROCESS.md`, `docs/project/failures/05_open_items.md`).
- Tests: `tests/test_dropped_parts_records.py` (17 tests; three need python-flint, six need h5py). One of them lists
  every use of `precision.claimed_reals` (a call or other reference, under any import alias, or an attribute of that
  name) with the place where its dropped parts are recorded, or why it returns numbers only, and fails on a use that
  is not listed; a second checks that each function listed as recording, or its public wrapper, names the record in
  its code; a third is a control of the audit on small modules. Conversions that do not go through `claimed_reals`
  (`np.real`, `.real`, `astype(float)`) are outside the audit. `tests/abs_audit_allowlist.txt` names the body
  `_corroborate`, where the two moduli of `corroborate` now are.

### Repeated entries summed at the start (soundness fix)

A sparse matrix with repeated entries (CSR, CSC or BSR with repeated indices, COO with repeated coordinates) is now
summed on a copy at the start of every call, before any product and before any format conversion (`precision.summed`,
applied right after `binary64`), so that every product, norm and modulus of the call refers to one matrix, the summed
one; the caller's matrix stays as given. The value at a position is the correctly rounded exact sum of its stored
entries (each real part on its own: one addition for two entries, vectorized TwoSum passes for three to 64 and for
larger positions, of up to 4096 entries, that share their number of entries with at least 511 others, and `math.fsum`
for the rest and where the passes cannot decide) and for integer data the exact sum, so it does not depend on the
format, the stored order of the entries or the entry point. Before, several public functions formed their products from
the stored entries and took the moduli of the summed matrix (`fp.abs_up` summed in place): with entries that cancel, the
rounding of those products was not covered. Example (`docs/proofs/fp_modulus-up.md`, section 1): for the real 2 × 2 CSR
matrix whose (0, 1) and (1, 0) positions each hold 2^53 and -2^53 + 2, and S = diag(0, 0.7481628719198741),
`commutator_bound(H, S)` returned 1.0000000000000024, below the exact ||[H, S]||_2 = 1.4963257438397481; it returns
1.4963257438397513 now. `fp.fro_upper` read the stored values: two entries 1 at one position gave sqrt(2) for a
Frobenius norm of 2 (it is used by the sector audits, the composition of sectors, the inertia backward error, the
moments and the fidelity bound); it now measures the summed matrix, reads no value past nnz and no DIA padding.
`fp.inf_norm_upper` and `fp.abs_up` no longer sum the caller's matrix in place.

Every site that sums uses this sum: the entry points, the private copies of `certify()`, `matrix_sha256` (so the hash
in a certificate is the hash of the caller's matrix), the file readers, the QuSpin importer for a scipy matrix, the
writers, `ozaki.split_rows` and `gpu.DeviceCSR`. scipy's conversions add repeated entries in stored order; since
every site sums before any conversion, the summed matrix does not depend on the route of a call (with three or more
entries at a position whose partial sums round, a sum taken after a conversion would differ from one taken before it).
In 3.x the readers summed a COO file in the type of the file (int8 100 + 100 gave -56, True + True gave
True); they now sum as the direct path does. A COO operator with three or more entries at one position whose partial
sums round is certified as the correctly rounded sum, where 3.x certified the sum in stored order; its certificate and
its hash change. Positions are grouped by row and column (a sort on the pair, not on a combined key, which would wrap
for shapes of 2^63 positions or more).

Integer data are summed exactly, on every route: `binary64` sums sparse integer data this way before it converts them,
so the routes that keep integers and those that convert them refuse the same matrices (an exact sum that is not a
binary64 number, such as 2^53 + 1, or one beyond int64 or uint64) and use the same sums otherwise; a sum that leaves
the caller's integer type is kept in int64 (int8 100 + 100 = 200), and the sums are checked like the entries. A matrix
with no repeated position is accepted whatever its integer type and size, as in 3.x. Booleans are converted
to float64 first (True + True = 2). `summed` refuses floating data narrower than binary64; the entry points convert
them exactly first, and `fp.fro_upper` and `fp.abs_up` now do so as well. A position with a part that is not finite
holds nan for a nan or for both infinities and the infinity otherwise, whatever the order.

Cost: a CSR, CSC, BSR or COO matrix that scipy does not flag canonical (unsorted or repeated indices; any product scipy
forms; a COO built from arrays) is copied, sorted and checked for repeated positions on each call; `summed` trusts
scipy's canonical flag. Positions with two entries take one addition; positions with three to 64 entries, and larger
ones up to 4096 when at least 512 positions share their number of entries (below that the passes cost more than
`math.fsum`), take a few vectorized TwoSum passes in blocks of positions with the same number of entries (so that time
and memory grow with the number of stored entries), and `math.fsum` takes the rest and the sums near a rounding
boundary. Measured on the Windows reference host in two series (best of three, one of them with other work running): a
CSR with 4.0e6 stored entries, every entry stored as two halves, 2 to 6 times the time of scipy's copy and
`sum_duplicates`; a COO with four entries at each of 1e5 and 1e6 positions, 5 to 20 times scipy's `tocsr`; 1e5 positions
of three entries and one of 2000 or of 1e5 entries, 7 to 10 times; a COO with 100, 300 or 1000 entries at each position
(5e6 stored), about 12 times, most of it the sort of the coordinates. An input made only of positions whose sums lie
next to a rounding boundary, all of which take `math.fsum` (1e5 positions holding 1, 2^-53 and 2^-106), takes about 30
to 50 times `tocsr`, 3 to 7 µs a position. The peak memory of `summed` is about 2 to 6 times the stored arrays (values
and indices), and for the input made only of positions next to a rounding boundary about 6 to 7 times at 1e6 positions
(8 to 9 times at 1e5, where buffers of fixed size dominate) (`math.fsum` takes the positions in slices of at most 2^16).
`fp.max_nnz_per_row` still counts the stored entries of a row (a width at least that of the summed matrix, so the gamma
factor it feeds stays an upper bound), and `corroborate.run_oracle` reads the matrix as given (an oracle, not a
certified quantity); `eigenspace.rotation_spread` (a diagnostic), `eigenspace.commutes_diagonal` and the residual of the
sparse factorization now sum as well.

Affected: direct calls, with a sparse matrix that has repeated entries, of `commutator_bound`,
`approximate_symmetry_label`, `audit_sector` and the other sector audits, `compress_operator`, `certify_observable`,
`certify_quantum_numbers`, `fro_upper` and the other functions listed in `tests/test_precision_registry.py` that take a
sparse matrix. These functions have formed their products this way since they were added; which released certificate,
if any, rests on such a product was not checked. Within `certify()` the private copy of such an operator, sector
isometry, observable or symmetry (3.3.0.dev0, 'The caller's matrix stays as given') is now summed when it is made;
before, the first step that took its absolute value summed it in place, and whether a product was formed before that
step was not checked statement by statement. With entries stored as two exact halves (the case of the test suite) the
products were covered and the certificates change only in the last bits; the statuses of the test suite do not change.
An operator with repeated entries certified with its model is now served by the device (before: `|A| does not share
the pattern of A`). Tests: `tests/test_duplicate_entries.py` (the example above, `fro_upper`, the independence of the
format and the order, `audit_decomposition`, the certificate hash against `matrix_sha256` and `write_operator`, the
integer path, the readers, the refusals, the direct calls and `certify()` against the summed operator, `math.fsum` on
6000 random groups, the exact rational sum on 10000 groups at or next to a rounding midpoint, every group size from 3 to
70 across block boundaries, one large group among many small ones, groups of three or more with values that are not
finite, complex sums, `ozaki.split_rows`, the QuSpin importer, the integer routes, a shape of 2^33 x 2^33, and a sweep
over the functions of the precision registry with every matrix stored as three parts that cancel, in COO and in CSR,
against the summed matrices, which fails when an entry point skips `summed` or sums after a conversion);
`tests/test_modulus_up.py` and `tests/test_input_unchanged.py` pin the summation at the start. The computational source
hash changes.

### Moments: the Gram defect checked against the stored vectors; the code index

The computational source hash changes; no certificate of `certify()` changes.

- `moments.certified_moments` used the eta given with the cluster record (`||X^H X - I||_2`) as it was given; an
  understated eta made the projector term of every moment too small. It now computes two bounds on the Gram defect
  from the stored vectors: a lower bound, the largest `|x_i^H x_i - 1|` from the accurately rounded squared norms (a
  diagonal entry is at most the 2-norm), and an upper bound, the one the cluster radius uses (`enclosure._cluster_bound`).
  An eta below the lower bound is contradicted by the vectors, and the bounds then use the upper bound instead; when
  that is not below 1 either, the call is refused (ValueError), as an eta of 1 or more already was. An eta that the
  vectors do not contradict is used as given, so `moments_from_certificate` (whose eta is the upper bound of the same
  vectors) and every consistent call give the same statements and bounds as before; the record adds
  `state.eta_check` (both bounds and whether eta is consistent) and `state.eta_used`, so its hash changes. The lower bound is a new derivation of one line
  (docstring of `moments._gram_defect_bounds`), UNVERIFIED (D-12) like the rest of C-07. Its modulus `abs(v - 1.0)`
  is of a real number and is listed in `tests/abs_audit_allowlist.txt`.
- `tests/test_moments.py::test_understated_eta_is_replaced_by_the_bound_from_the_vectors`: a vector of norm 1 + 1e-3
  along the ground state, given eta = 0, is enclosed with the upper bound (about 2e-3); eta = 0 for a vector of norm
  exactly 1 is kept. `tests/test_exact_dot_range.py::test_statements_decided_at_the_top_of_the_range` passed a vector
  of norm 1.3e154 with eta = 1e-12, outside the hypotheses of the moments, and expected M1 CERTIFIED; it now expects
  the refusal.
- Round 8 of the review: when the accurately rounded Gram matrix is formed, the lower bound also takes the
  off-diagonal entries, max(|Re G_ij|, |Im G_ij|) - E_ij rounded down (an entry is at most the 2-norm); with the
  diagonal alone two equal unit columns had the lower bound 0 and eta = 0 was used. The docstring tags both lower
  bounds UNVERIFIED (D-12) and says that "consistent" means only "not contradicted". Every M statement now lists two
  more assumptions: what s and eta bound and that they are taken as given, and that the derivation
  (`docs/proofs/C-07_moments.md`) is UNVERIFIED (D-12). The two new moduli are of real numbers and listed in
  `tests/abs_audit_allowlist.txt`. `tests/test_moments.py::test_off_diagonal_gram_entries_bound_the_defect_from_below`
  (equal columns refused; real and imaginary inner products of 1e-4 contradict eta = 1e-6; it fails at the previous
  commit). A comment in `certify.py` still said that the radii and residual bounds are scanned for underflow; it now
  agrees with the docstring of `_underflow_operands` (they are not, since INT-05).
- `tools/codeindex/make_code_index.py` stopped with "files outside every group" for the Python files under `lean/` and
  `tools/`; it has two groups for them. The hand-written sentence for `certify_ed/precision.py` in
  `tools/codeindex/purposes.py` now names the duties added since it was written (the summing of repeated sparse
  entries, the reading of claimed values). `docs/project/CODE_INDEX.md` is regenerated.
- Not done: `pyproject.toml` should list mpmath in the `test` and `dev` extras (four test files take their
  high-precision references from it and skip without it); it is listed as open in
  `docs/project/failures/05_open_items.md`.

### Spectral weight on a certified level (C-07, second part; UNVERIFIED)

New module `certify_ed.spectral_bounds`: statements M5 and M6 of the moments record family (schema
`certify-ed/moments/1.0`, unchanged); derivation `docs/proofs/C-07b_spectral_bounds.md`, machine check
`docs/proofs/verify_C-07b.py`, both UNVERIFIED until Sarang's check (D-12).

- **M5 `M5.chebyshev_moments`.** Enclosures of τ_j = tr(P O T_j(A) O)/g, j = 0..K, on a CERTIFIED S4 cluster, with
  A = (H − cI)s. The spectral interval comes from the Gershgorin discs, its lower end narrowed by the lowest eigenvalue
  of a certificate whose S2 and S3 are CERTIFIED for a 'lowest' claim; (lo − c)s ≥ −1 and (hi − c)s ≤ 1 are checked in
  exact rationals. The three-term recurrence runs on the vectors O x_i, every rounding propagated through the
  Chebyshev polynomials of the second kind; the projector term is (2gs + gη)‖O‖².
- **M6 `M6.distribution_bounds`.** Bounds L(E) ≤ F(E) = tr(P O 1_{H ≤ E} O)/g ≤ U(E) at given energies from
  polynomials on either side of the step whose sign conditions are proved in exact integer arithmetic (Bernstein
  coefficients, de Casteljau subdivision rounded downwards), the sums over the moment intervals exact and rounded
  outward, and a monotone envelope. The polynomials are chosen by a heuristic that the bound does not rest on: Hermite
  step polynomials at the Gauss–Radau nodes of the moments or at Chebyshev points, a linear program as the fallback.
  A polynomial that is not proved gives the trivial bound.
- `spectral_bounds_from_certificate(cert, H, O, K, energies)` refuses a matrix whose hash differs from the
  certificate's operator.
- Inputs in a narrower format are converted exactly to binary64 and repeated entries summed, in
  `chebyshev_interval` as well (its Gershgorin bounds had summed a repeated float32 entry in single precision). The
  three entry points that take stored matrices are in the precision registry (`tests/test_precision_registry.py`),
  and the module's moduli are classified in `tests/abs_audit_allowlist.txt`.
- M4 (the continued fraction) stays NOT_IMPLEMENTED; its summary names M5 and M6.
- Experiment `experiments/m6_spectral_bounds.py` (Heisenberg ring, S^zz(π, ω) from the certified ground state,
  N = 8–16 in the S^z = 0 block): `results/m6_spectral_20261125/`, `RESULT_m6_spectral_bounds.md`.
- Experiment `experiments/m6_square_lattice.py` (J1–J2 model on the 4 × 4 torus, S^zz(q, ω) at q = (π, π) and
  (π, 0), J2 = 0 and 0.5, run on the Linux host because S3 at J2 = 0.5 needs more than 4.5 GiB):
  `results/m6_square_20261126/`, 1328 bounds and no violation, in the same result document.
- Records (round 8 of the review): every M5 and M6 statement names the UNVERIFIED derivation (D-12) in its
  assumptions, and `format_spectral` prints it; bounds on the spectrum declared by the caller are recorded as declared
  and not checked; `spectral_bounds_from_certificate` refuses a certificate that records no matrix hash and records
  the certificate's hash and members; a candidate polynomial whose floating-point check is not finite is skipped.
- Accounting (round 8): the bound vectors of the matrix products are multiplied by `up` after `norm2_upper`, which
  covers the roundings of their own evaluation, and the sum over the members of a cluster is correctly rounded
  (`math.fsum`); Lemma 7 says so. Both make the M5 bounds larger by a few units in the last place of their rounding
  terms.
- Experiments (round 8): the `--table` writers round certified interval ends outward and compute the fraction of
  S(q) in exact rationals; `git_head` and `tracked_changes` are null when git gives no answer. The four tables of the
  result document are reprinted by them, and five numbers in its text are corrected to outward rounding (the width
  of S(π) on the ring is at most 4.7e-12, not 4.6e-12). `docs/proofs/verify_C-07b.py` prints a header naming its
  arguments, the commit and the versions, and its run file is redone at the head.
- Tests `tests/test_spectral_bounds.py`: positive controls against exact diagonalization; negative controls (a dip of
  one unit, contradictory spectral bounds, another matrix than the certificate's, M5 not CERTIFIED, a proof that
  fails).

No existing statement or status changes. The computational source hash changes.

### Inner products and sums at the top of the range

The computational source hash changes.

- **Products at the top of the range.** `fp.exact_dot` gave nan or inf for a pair whose factor exceeds about 2^997 (the
  Veltkamp split overflows) or whose product lies within about 2^-25 of the overflow threshold (the partial products
  overflow), although the exact product is a binary64 number: with BIG the largest binary64 number, `exact_dot([BIG],
  [1.0])` returned (nan, nan) and `exact_dot([sqrt(BIG)], [sqrt(BIG)])` (inf, inf). Such pairs are now split after exact
  rescaling by powers of two (`fp.HUGE_FACTOR = 2^995`, `fp.HUGE_PRODUCT = 2^996`: the larger factor by 2^-64, then the
  other factor or p and e by 2^64). The complex error term keeps the form 2u(|Re s| + |Im s|) where that sum is finite,
  and is 2u|Re s| + 2u|Im s| where it overflows (both parts near BIG). The moduli of the factors and products are formed
  once per call. An infinite or nan entry gives the IEEE result, as before.
- **Sums whose partial sums overflow.** `fp.exact_sum` gave nan when only the partial sums of `math.fsum` overflow (for
  example the terms BIG, BIG and -BIG); it now forms the exact sum in integers on the 2^-1074 grid and rounds it once
  (`fp._wide_sum`: `np.frexp`, int64 run sums of at most 1024 terms of one exponent, Python integers, one correctly
  rounded division; the terms are taken in chunks of 2^20, so its temporaries stay bounded, and a term that is not
  finite, which is no input of this route, gives nan), and gives nan only when the exact sum rounds beyond the range.
  `math.fsum` returning a value that is not finite for finite terms also takes the integer route, so the result does not
  rest on CPython raising there. Cost of that route: `exact_sum` of 10^6 terms, three of them BIG, BIG and -BIG, takes
  0.61 s and of 10^7 terms 6.8 s, where bf567f9f returns nan after 0.38 s and 3.9 s (minimum of three and of two runs on
  an otherwise idle machine; the term-by-term integer sum of the first version took 2.8 s and 30 s on a loaded machine);
  sums whose partial sums stay in the range do not take it.
- **The overflow side of the cascade.** Its cascade accepted its float result h = +-BIG with an infinite gap on the
  overflow side; the boundary there is the midpoint BIG + 2^970 (`fp._inside_rounding_interval`). Wherever the previous
  code gave finite values the results are bit-identical (the rescaled splits are exact as the unscaled ones were, and
  the complex error term keeps its form where that sum is finite), except that a sum at or beyond the midpoint BIG +
  2^970 that the cascade accepted as +-BIG is now nan. That needs a fold of the cascade that rounds down below 2^970
  while its slack reaches the midpoint; no such input was found (3 000 adversarial sums with BIG among terms near 2^969
  and spread exponents: every sum beyond the range gave nan at main as well, and a constructed input of a review, BIG
  with two terms 2^969, gives nan at main because the last fold overflows). Whether the pair of `exact_dot` is finite is
  decided by the sum of the products that are kept (those below 2^-967 are left out and counted in err, Lemma U2), not
  by the exact inner product: at the midpoint above BIG one can round into the range and the other not (then nan, or a
  finite pair whose bound holds).
- **Statements.** Statements change only where an inner product was the one quantity that overflowed. For a trial vector
  whose squared norm lies within about 2^-25 of BIG (x = sqrt(BIG) (1 - 2^-30) e_1 with H = diag(1, 2, 3), for example),
  V1 and V2 of `certify_variational` and G2 and G3 of `certify_generalized` are now CERTIFIED, with bounds that contain
  the exact eigenvalue; they were INCONCLUSIVE with NONFINITE_BOUND. V3 of `certify_variational` and M3 of
  `certified_moments` change for such a vector from INCONCLUSIVE (NONFINITE_BOUND) to the NOT_CHECKED (NEEDS_DEPENDENCY)
  they give for a vector of ordinary norm without the gap or level they need. M1 of `certified_moments` changes like V1,
  but there only for input outside its hypotheses: its interval rests on the caller's S4 record (s, eta), and a record
  with eta < 1 excludes a vector whose Gram defect is near BIG. (Since the Gram defect check of the section "Moments:
  the Gram defect checked against the stored vectors" above, `certified_moments` refuses such a vector with eta < 1,
  so M1 to M3 are no longer decided for it.) M2 stays INCONCLUSIVE (NONFINITE_BOUND), as at main: its
  second route, tr(P O^2)/g, overflows. No statement was found to change from CERTIFIED; one could in principle where
  main accepted a sum within the cascade's slack above BIG + 2^970 (now nan, INCONCLUSIVE). The certificates of
  `certify` for such a vector (claims of kind lowest, all and window, the last with the Kato-Temple step) are unchanged
  apart from timing: the norm and residual bounds of S2 decide there before an inner product does. Above about 2^512 the
  norm bounds of S2, S3 and the variational statements overflow first, so those inputs stay INCONCLUSIVE as before. Not
  probed: the non-Hermitian statements (N) and the users of `exact_gram` in S4 and S8. Function results change at the
  top of the range: `enclosure.rayleigh_interval` for a quotient near 2^1000 returns a finite interval where it returned
  nan.
- **Timing of ordinary input.** `exact_dot` of 10^6 ordinary entries: 0.60 s against 0.51 s at main, minimum of five, on
  a loaded machine; of 10^7: 6.2 s against 6.2 s.
- **Derivation.** `docs/proofs/int05_underflow.md`: Lemma U2 stated its bound "for all inputs"; the statement is
  narrowed, and Lemma U2b covers the top of the range (UNVERIFIED, D-12; counter U2b of
  `docs/proofs/verify_int05_underflow.py`, runs in `docs/proofs/runs/int05_underflow_2026-11-21.txt`,
  `int05_underflow_2026-11-22.txt`, the second after the consequence was corrected to the retained sum and the TwoSum
  step to overflowing intermediates, `int05_underflow_2026-11-22_vectorized.txt`, after `_wide_sum` was vectorized and
  step (iii) restated for it, and `int05_underflow_2026-11-22_chunked.txt`, after it took its terms in chunks; the last
  two name the head and the command at their top).
- **Tests.** `tests/test_exact_dot_range.py` (its oracle of the nearest value is decided in exact rationals, not through
  `float(Fraction)`, which rests on the same integer division as the code; `_wide_sum` is compared with the term-by-term
  integer sum, also on runs of 1024 and 1025 terms equal to BIG and -BIG, where the int64 run sums are largest, for
  chunk sizes 1, 7, 1024 and 4999, and at the default chunk size across one chunk boundary (2^20 + 2 terms: BIG in the
  first chunk cancels against -BIG in the second, which leaves the correctly rounded sum of the noise plus one, decided
  in exact rationals; and a sum beyond the range); zero, subnormal and non-finite companions of top-of-range pairs; the
  statuses of V1 to V3, G2, G3, M1 to M3 and of certify's S2 for the vector above; for M1 to M3 the test now expects
  the refusal described above).

### Non-finite follow-ups

No constant changes; statuses change only on inputs whose accounting overflows. When the radii of the claimed pairs are
finite but the backward error of a factorization overflows (entries of about 1e200: its squares exceed the largest
float), S3 now carries `NONFINITE_BOUND` (it was INCONCLUSIVE without a code). The non-Hermitian record (N1) and the
pencil record (G2) follow the rules of 'Non-finite bounds give no statement': a residual bound or radius that is not
finite is stored as ∞ (it was nan for an entry within 12u of the largest float, where ∞ · 0 = nan), and the reason
code is `NONFINITE_BOUND` for an overflow and `UNRESOLVED_VECTOR_NORM` for a vector whose norm cannot be bounded away
from zero (both were `NOT_APPLICABLE`, and G2 named the vector norm as the cause in both cases); N3 uses
`NONFINITE_BOUND` for an overflowing disc radius. `fp.exact_sum` returns the IEEE sum of infinite terms (∞ or -∞ for
one sign, nan for both signs or a nan term) where `math.fsum` raised a ValueError, and nan for finite terms whose
exact sum exceeds the largest float, where `math.fsum` raised an OverflowError. `fp.exact_dot` no longer applies the
error-free split to a product that is not finite, so ∞ · 0 gives nan (the pair was dropped as tiny, and the dot
product of (∞, 1) and (0, 1) came out as 1). The callers of these sums state nothing on a nan: the Gram entries and
squared norms of complex vectors scaled by 1e155 (S2 and S3 INCONCLUSIVE with `UNRESOLVED_VECTOR_NORM`; this raised
before), the Rayleigh interval used by `certify_variational` and by the Kato-Temple bound (no finite end: V1 to V3
INCONCLUSIVE with `NONFINITE_BOUND`, and the theta record stores null and ∞ instead of nan), and x^H B x in
`certify_generalized` (G2 `NONFINITE_BOUND`; its evidence lists the unresolved and the overflowed pairs separately).
`certified_moments` no longer raises for a complex observable entry whose products overflow (1e308 + 1e308i, for
example) or for a Hamiltonian whose norm to the power k overflows (entries of 1e200), and gives M1 to M3
INCONCLUSIVE with `NONFINITE_BOUND`; its record stores such a bound as ∞ with no interval, and a nan value as null.
S3 takes its code from a flag set where the count is decided, not from the text of the evidence. The sum rules M2 and
M3 are INCONCLUSIVE with `NONFINITE_BOUND` when an end of either interval is not finite (an interval (-∞, ∞) overlaps
every interval, and M3 was CERTIFIED on one), and so is M1 when an end of a moment interval overflows. Two record fields
that could hold nan store ∞: `theta_source_vs_contracted` of a contracted trial state and the computed residual norm
`residual_computed` of S2, and so does the S1 comparison of the specification invariants, where couplings of 1e160
give inf - inf (its `consistent` is then null, with a note: the comparison is a pre-check and decides nothing). A factorization with an infinite or nan pivot gives no count (the conversion of the pivot to a
fraction raised, for a B with entries near the largest float in `certify_generalized`), and neither does a count at a
shift that is not finite or one whose shifted matrix A - σI overflows (LAPACK raised a ValueError on the dense path;
the sparse path gave no count without a reason code). The records of M2 and M3 store a non-finite interval as null and
a non-finite bound as ∞ when a matrix formed for a sum rule overflows while the moments are finite. S8 carries
`NONFINITE_BOUND` when a bracketing count is refused for an overflowed bound or the level enclosure of a cluster is
not finite, as S3 and S2 do (it was INCONCLUSIVE without a code). The cluster record of S2 stores an overflowed
Theorem 2' term as ∞ (`eps_star`, `XR`; they held nan). The S3 count records
carry `nonfinite_bound` only when it is true, so the record of a finite count is unchanged. The INCONCLUSIVE summary of
a window S3 now gives the reason recorded in its evidence (for example, inertia inconclusive at a window edge) instead
of a fixed text. `docs/SCOPE_MATRIX.md` states which families give `UNRESOLVED_VECTOR_NORM` and which give
`NONFINITE_BOUND` for an overflowing squared norm. Tests: `tests/test_nonfinite_followups.py` (each case fails at the
base). The computational source hash changes.

### Declared version floors

- **Scope.** The suite had only been run on Python 3.11 with numpy 2.4 and scipy 1.17. Run at the declared floors
  (Python 3.9.23, numpy 1.22.4, scipy 1.8.1 with OpenBLAS), it showed three defects of the package, fixed here. Statuses
  and bounds do not change, except S5 for a matrix with a nan entry (INCONCLUSIVE, see below); the computational source
  hash changes.
- **1 x 1 standard problems.** scipy 1.8.1 and 1.10.1 refuse a 1 x 1 matrix in `scipy.linalg.eigh` and `eigvalsh` with
  the drivers evr (the default) and evd, real and complex (the drivers ev and evx run); the dense corroboration oracles,
  the enclosure of a one-dimensional block in `spectrum`, the default solver of `certified_sweep` (a sector of dimension
  1), the next-eigenvalue estimate of `certify` and the lower bound of `apps.aklt.graph.lambda_min_lower` met it. These
  calls now go through `certify_ed._linalg.eigh`, which takes the eigenvalue of a 1 x 1 Hermitian matrix from its entry,
  in the dtype scipy's LAPACK wrappers would compute in (scipy's own rule, `scipy.linalg.blas.find_best_blas_type`:
  single precision for boolean, 8- and 16-bit integer, float16 and float32 data) and with scipy's refusal of a
  non-finite entry; an oracle record of a 1 x 1 matrix says so (`note`, listed in `docs/schema.md`). Generalized
  problems are left to scipy: it solves a 1 x 1 pencil with every driver at scipy 1.8.1 and 1.10.1.
- **Corroboration of a nan matrix.** `corroborate` no longer drops a nan difference: `max()` kept the previous worst
  value, so a matrix with a nan entry came out CORROBORATED with the Jacobi oracle alone (before this branch) or,
  through the 1 x 1 shortcut, with the default oracles; such a matrix is now INCONCLUSIVE, and the worst difference it
  reports is a nan-sticky maximum (a later finite difference does not replace a nan).
- **Sparse arrays before scipy 1.11.** `scipy.sparse.sparray` exists from scipy 1.11 only, so `precision.summed`
  returned a `coo_matrix` for a `coo_array` before it (and `fp.abs_up` with it); the sparse arrays of scipy 1.8 to 1.10
  are now recognised by their mixin (`precision._is_sparse_array`; the class layout checked on 1.8.1 and 1.10.1).
- **Signs of zero sums.** The sign of a zero sum of repeated entries depended on the route and on the numpy version
  (`np.add.reduceat` gives +0.0 for two negative zeros under numpy 1.22 and -0.0 under numpy 2; the vectorized passes
  and `math.fsum` gave +0.0 for longer groups everywhere); it is now -0.0 exactly when every part is -0.0, as IEEE
  addition gives in any order. A complex entry keeps the sign of its real part in `matrix_sha256`, so the hash of such a
  matrix no longer depends on the numpy version or the route; real zero entries are dropped before hashing, as before.
  This changes the hash at the current versions too: `matrix_sha256`, and the operator hashes of certificates, of a
  complex matrix with a position whose three or more repeated entries all have the real (or imaginary) part -0.0 differ
  from main's (two repeats already gave -0.0 under numpy 2).
- **Tests of the floors.** `tests/test_version_floors.py` (41 cases). Of the 14 of its first version, 11 fail at main
  under the floor versions (the three that pass there are the two cases of the driver ev and the sum of one negative
  zero), and the 4 on signed zeros also under the current ones; the hash test fails at main for three and more repeats;
  an audit requires every standard `eigh` or `eigvalsh` call of the package, through any import alias and plain or
  annotated assignment (a star import from `scipy` or `scipy.linalg` is refused), to go through `_linalg`, and a
  tripwire runs the callers with scipy refusing every 1 x 1 matrix.
- **Portability of the suite.** The tests that need python-flint are marked `needs_flint` (they failed with
  ModuleNotFoundError without `certify-ed[exact]`), the HDF5 operator of the precision registry is used only with h5py,
  the five 40-digit reference tests of `tests/test_entanglement.py` are marked `needs_mpmath` (the module did not import
  without mpmath, which no extra lists), the figure scripts' tests and one test of `make_numbers.py` are skipped without
  matplotlib (the `plots` extra), and `tests/conftest.py` gains `eigh_dense` (`_linalg.eigh`, for the sector tests;
  `tests/test_small_followups.py` uses it too, and marks its exact re-check test `needs_flint`). Three tests put their
  energy cut between two levels instead of on a degenerate one (where the rounding of the computed levels decided the
  verdict: FAILED is then the correct answer for a claim that leaves out a level below the cut): above the triplet in
  the 4-site tests (`tests/test_nonfinite_bounds.py` also above the singlet) and above the six-fold level of the 8-site
  chain in `tests/test_parallel.py`. The recorded radii of `tests/test_whole_spectrum.py` are pinned twice: the package
  equals the frozen pre-change module bit for bit on every stack, and both lie within 1e-12 relative plus 1e-16 absolute
  of the recording (other BLAS and sparse kernels differ from it by up to 2.9e-17; exact equality is still reported).
  The separation test of `tests/test_gaps_from_mutation_3.py` widens its offset until its two claimed intervals are
  apart (the first radius depends on the LAPACK that computed the vectors), the generalized test matrix B of
  `tests/test_modulus_up.py` is made exactly Hermitian (B B^H + 12 I is Hermitian only up to rounding, which
  `certify_generalized` refuses under some BLAS), the same file, `tests/test_exact_dot_range.py`,
  `tests/test_verifier.py` and the verify scripts `docs/proofs/verify_int05_underflow.py` and `verify_modulus-up.py`
  pass int32 exponents to `np.ldexp` (numpy < 2 on Windows takes C long exponents; both scripts stopped with a TypeError
  at numpy 1.24.4 and now report 0 violations there; every `np.ldexp` call in `tests/`, `experiments/`, `docs/proofs/`,
  `certify_ed/` and `tools/` was read, and their exponents are literals, Python integers, `np.frexp` exponents or int32
  arrays; the two runs at numpy 1.24.4 are recorded in `docs/proofs/runs/`), and the tripwire of
  `tests/test_modulus_up.py` has a positive control that accepts the unnamed scope of Python 3.9 and 3.10 (`co_qualname`
  exists from 3.11; the named scope is still required from 3.11).
- **Runs.** With these, every test that runs here passes at the floors and with Python 3.10.22, numpy 1.24.4 and scipy
  1.10.1 (OpenBLAS), except the ones that create a temporary directory, which a file-system hook of the Windows test
  sandbox stops under Python 3.9 and 3.10 (it is incompatible with their `pathlib`). Full suites at 13ebe18b: 1747
  passed at Python 3.10.22, numpy 1.24.4, scipy 1.10.1 and 1739 at Python 3.9.23, numpy 1.22.4, scipy 1.8.1, 0 failed,
  229 errors on each, all from that hook. Those tests were then run on Linux at the same numpy and scipy (Python 3.9.25
  and 3.10.21, no hook). At 0770a6b2 they found test defects only: seven tests that write HDF5 files and one schema test
  needed the optional h5py and jsonschema without a skip (eight failures at 3.9, which has neither; the schema test at
  3.10), and `tests/test_sparse_residual.py` required a count where SuperLU (scipy 1.10.1) met an exact zero pivot at a
  shift equal to an eigenvalue (the median of an odd number of eigenvalues), which `inertia_sparse` refuses (note "zero
  pivot", no count). The HDF5 cases and the schema layer are now parameters or tests of their own that skip without h5py
  or jsonschema, so that the report shows the skip (`tests/test_io_formats.py`, `tests/test_single_precision.py`,
  `tests/test_schema_conformance.py`; the structural layer runs always), and the sparse-residual test accepts that
  refusal at exactly that shift. At a7b1cf8f on Linux: 1957 passed at Python 3.9.25, numpy 1.22.4, scipy 1.8.1 and 1982
  at Python 3.10.21, numpy 1.24.4, scipy 1.10.1, 0 failed, 0 errors; 2112 passed at Python 3.12.3, numpy 2.5.4, scipy
  1.18.1. The Windows-specific pattern (numpy < 2 on Windows takes C long exponents) in the tests that the hook stops is
  covered by the search of every `np.ldexp` call above. The suite was also run with Python 3.13.18, numpy 2.5.5 and
  scipy 1.18.1 (OpenBLAS): at main no defect of the package, and the test failures were the ones above (the matplotlib
  skips, the cuts, the recorded radii, the separation test, the test matrix B).

### Result documents moved under docs/

No code, bound or status changes, and the computational source hash stays the same. The result documents that were at
the repository root move into the documentation tree: the `RESULT_*.md` files of the evidence runs and development
tracks and `E6_inspection_worksheet_3.2.0.md` to `docs/results/` (its `README.md` lists them), `ROADMAP.md` to
`docs/roadmap/ROADMAP.md`, and `HASH_MAP.csv` to `docs/project/HASH_MAP.csv`. The file names are unchanged, so entries
below and earlier documents that name a file without a folder still identify it. `experiments/figures/fig_mutation.py`
reads `docs/results/RESULT_integration_3.2.md`, `tests/test_packaging.py` checks `docs/roadmap/ROADMAP.md`, a test of
`tests/test_figures.py` checks that path without run records (in a separate process, so that the script's helper module
`_common` does not shadow the module of that name of `docs/proofs/` in later tests), `.gitignore` keeps `docs/results/`
tracked, and `mkdocs.yml` and `MANIFEST.in` leave both folders out of the documentation site and the source archive, as
before. The copies of the 3.2.2 and 3.2.3 result documents in `docs/project/sources/runs/` are removed (the 3.2.2 copy
lacked the note on single-precision inputs), and the project changelog cites `docs/results/` instead.

### Wording of the records

No bound, status rule or record field changes, and the computational source hash stays the same. The status lines of the
derivation documents and the headers of the independent re-derivations in `docs/proofs/` name no tool; an independent
re-derivation is described as written before the original proof was read (the statement and the code mapping were read
first), not a human check (`tests/test_proofs_props.py` pins the new wording). Entries of earlier versions below that
quote these status lines quote the new wording. `docs/theory.md` section 10 now says that the independent re-derivations
are done (not a human check), as their status lines say. The practice survey calls its re-coding of 12 papers a check
reading, a second automatic reading and not a human check (`PREREG_practice_survey.md` v0.3, wording only); the blog, a
decision record and the roadmap had called it a hand check or a hand coding. Suggested readings of mutation survivors
are called automatic suggestions, and one free-text note of a Lean result file (`lean/results/apps/mathlib_apps.json`)
is dated. Sentences on how the texts were prepared and on the statement on assistance made at each submission are worded
without naming a tool. Working notes of the development environment are removed from the track reports, the project
changelog and the derivation documents, except where they give the reason for a failed run. `tools/lint_docs.py`
compares product and tool names by their SHA-256 digests, so that it does not spell them, and
`tests/test_process_words.py` applies that check to every tracked text file except the third-party survey data.

### Single-precision inputs (soundness fix)

Certificates computed from inputs in a floating format narrower than binary64 (float16, float32, complex64) could state
bounds that the computation did not support: numpy and scipy formed the products, and the sums of repeated sparse
entries, in the inputs' own precision (unit roundoff 2^-24 for float32), while every bound counts binary64 rounding
(unit roundoff 2^-53).

Affected versions: 3.0.0, 3.1.0, 3.2.0, 3.2.1, 3.2.2 and 3.2.3, checked at their release commits (2bd9a39, e860a83,
55d9f61, f3c478b, ddf83e1, 145cc00), and dev/3.3 up to cd0ca97. The 1.x and 2.x lines were not checked.

Affected inputs:

- Any input in a narrower floating format, in any position: the operator, the claimed eigenvectors, a sector isometry or
  block, an observable or symmetry matrix, the inputs of the standalone records. Example: A = [[1, 2^-30], [2^-30, 1]]
  in float32 (exact entries), x = (1, 1), claimed eigenvalue 1, kind 'subset': S2 CERTIFIED with radius 8.9e-16 (3.6e-15
  for complex64), although the eigenvalues of A are 1 -+ 2^-30, at distance 9.3e-10.
- A binary64 operator with single-precision vectors (the norm of the vectors was formed in single precision). Example:
  the float64 CSR matrix [[1, 2^-20], [2^-20, 1]], x = (7, 7) in float32, accuracy_target 1e-5: S2 CERTIFIED with radius
  9.536742991635583e-07 (complex64: 9.536743018280948e-07), below the distance 2^-20 = 9.5367431640625e-07 to the
  eigenvalues, at all seven commits above.
- A single-precision sparse matrix with repeated entries (COO, or CSR with duplicate indices), in memory or read from a
  file by `claim_from_file`, `claim_from_npz`, `claim_from_bundle` or the command line (3.1.0 onwards): the format
  conversions summed the repeated entries in single precision, so the statements concerned a rounded matrix. Example: a
  float32 COO matrix with (0, 0) stored as 1 and 2^-25 and (1, 1) = 3, claimed eigenvalues (1, 3), X = I: S2 CERTIFIED
  with radius 6.661338147750968e-16 (complex64: 3.108624468950454e-15), although the first eigenvalue is 1 + 2^-25, at
  distance 3.0e-08; at all seven commits in memory and from 3.1.0 on through an npz file and `claim_from_file`.

Not affected: certificates whose inputs were all float64 or complex128, and integer inputs (an integer beyond 2^53 was
rounded to binary64 without notice; it is refused now). One integer case differs, to the safe side: for an integer
matrix whose absolute row sums exceed 2^63, 3.x gave a negative norm bound (norm_upper_bound -9.2e18 for the int64
matrix [[2^62, 2^62], [2^62, 2^62]]) and a spurious S2 FAILED; the 3.3 development line gives the certificate of the
float64 copy.

Affected statements and records:

- S2, and the statements that rest on its enclosures or on an inertia count of a narrower operator: S3, S4, S7 and S8.
  In the 3.2.3 kind 'lowest' variant of the first example S3 is INCONCLUSIVE, so no false S3 was demonstrated; S3 rests
  on S2 all the same.
- S1: its entrywise comparison and its probes promote a single-precision matrix to binary64 (checked on the Heisenberg
  chain of 6 sites: a float32 copy of the matrix gives the S1 status, difference and model-shift bound of the float64
  matrix at 3.2.3 and cd0ca97, by entries and by probes). Two parts were affected: a single-precision sparse matrix was
  compared after the single-precision sum of its repeated entries (the same matrix as a float32 COO with an extra entry
  2^-28 on the diagonal: S1 CERTIFIED with max |diff| 0 at 3.2.3 and cd0ca97, FAILED with 3.7e-09 for its float64 copy),
  and the sector audit formed the products of a single-precision isometry or block in that precision.
- S6 is not affected: it works in exact arithmetic on the spec operator and on the exact rational values of the claimed
  eigenvalues and vectors (on the same chain with float32 and complex64 vectors, S6 gives the same radii at cd0ca97 as
  on this branch; its bound on the next eigenvalue differs only through the floating-point hint it verifies).
- The standalone records and helpers that formed products or sums of the given arrays: `certify_variational`,
  `certify_generalized` and its inertia count, `certified_moments`, `enclose_spectrum`, `certified_sweep` and
  `sweep.matrix_affinity_defect`, the sector audits and the decomposition audit of `compose.certify_low_energy`,
  `compat.symveig` with `symmetrize=True`, `eigenspace.commutes_signed_permutation`, `sectors.trace_moments_check`,
  `correlations.hermitian_parts`, `davis_kahan.labels_hook`, the Rayleigh interval of Kato-Temple and the norm bounds of
  `fp`. The non-Hermitian record converted its inputs to binary64 already.

No evidence-run input, example or test of the repository passes single-precision data (git grep: float32 appears only as
the storage of a fixture's vectors, converted to float64 before use, in tests/test_whole_spectrum.py and
RESULT_whole_spectrum.md), so no published number changes.

How to recognise an affected 3.x certificate: 3.x certificates do not record the input dtypes. When the eigenvectors
were stored (`store_eigenvectors`), the arrays sidecar records their dtype: `arrays.dtypes.eigenvectors` is '<f4'
(float32) or '<c8' (complex64) for affected vectors. Otherwise `claim.eigenvectors_sha256` of a 3.x certificate equals
`certificate_v2.array_sha256` of the producer's vectors in their own dtype, so a holder of those vectors can check
whether they were single precision. The operator's dtype cannot be read off a certificate (`matrix_sha256` hashes the
matrix after its conversion): the holder of the certificate has to check the producer's code or files for narrower
operators, isometries and observables and for repeated sparse entries.

Workaround for 3.x: Convert every array to float64 or complex128 before the call: the operator, the vectors, the sector
isometry and block, observables, symmetry matrices and the inputs of the standalone records. For a COO, CSR or CSC
matrix convert the stored value array and keep the index arrays, `B = A.copy(); B.data = A.data.astype(np.float64)` (or
`np.complex128`): no entry is summed before the conversion, whatever the scipy version. `A.astype(np.float64)` converts
before it sums repeated entries only from scipy 1.11; up to scipy 1.10 it sums them first, in single precision and in
place on `A` (scipy's source: 1.8.1 and 1.10.1 sum, then convert; 1.11.0 converts, then sums). A format conversion first
(`A.tocsr().astype(...)`) sums them in single precision on every version. For files, load the arrays, convert them the
same way and pass the arrays to `Claim`; 3.x's readers convert single-precision sparse files to CSR in single precision.
Checked at 3.0.0 and 3.2.3 (scipy 1.17.1): with the stored values converted, the first example gives radius 9.3e-10 and
the COO example 2.98e-08 = 2^-25, for COO, CSR and CSC, float32 and complex64, and `A` is unchanged;
`A.tocsr().astype(np.float64)` still gives 6.7e-16.

Advisory: `docs/failures/single_precision_inputs.md` (the text above).

The fix. The public functions of the 30 modules listed in `tests/test_precision_registry.py` that take a stored matrix
or vectors pass them through `precision.binary64` before any product or format conversion: float16, float32 and
complex64 data are converted exactly to float64 or complex128 (a sparse matrix keeps its stored entries, repeated ones
included, which are then summed in binary64; LIL and DOK through their own astype; DIA without reading its padding). The
registry test runs each of them on single-precision data with a repeated entry against the binary64 copy; it fails when
a public function of those modules is neither listed nor exempted with a reason, and when a module of the package is
neither listed nor exempted with a reason (wrappers of certify(), the S5 corroboration, readers of producer formats that
produce float64 arrays, modules without a stored-matrix input). The low-level kernels (`OperatorAdapter` products,
`enclosure.residuals`, the inertia factorizations, `ldl_residual`, `sectors.audit_sector`, the Ozaki splits) and the
caller-supplied products of `rayleigh_interval`, `kato_temple` and `residuals(products=...)` refuse floating data other
than binary64 with `PrecisionError`, so an entry point that misses its conversion fails instead of certifying. The S1
comparator `construct.matrix_difference`, `construct.hermitian_part`, `basis.sector_matrix` and
`invariants.matrix_invariants` (which carries a rounding bound) convert as well; inside certify() they receive converted
matrices already.

File readers (`io.formats.read_operator` and `read_basis`, `io.bundle`, `claim_from_file`, `claim_from_npz`,
`claim_from_bundle`, `claim_from_quspin`) return a single-precision sparse matrix as read (a COO keeps its repeated
entries), and certify() converts it; `source_sha256` in the record is that of the arrays as read. Writers
(`write_operator`, `write_bundle`, `export_npz`) store the exact binary64 copy of a single-precision sparse matrix,
summed in binary64, so the files of a float32 matrix and of its float64 copy certify alike; such a matrix therefore
reads back as float64 (a round trip changes its dtype, and an .npz file is larger). The Matrix Market writers write 17
significant digits (`mmwrite(..., precision=17)`), so that binary64 values round-trip on every scipy version (below 1.12
scipy writes 16 by default); a narrower dense array (vectors, eigenvalues, a dense operator or isometry) is written
there as its exact binary64 copy and reads back as that copy (scipy 1.17's writer stops the process on float32 data and
writes an unreadable file for complex64 data at this precision); the other formats keep a dense array's dtype. The text
of such files changes, their values do not. Claimed vectors on disk (numpy memmap, HDF5 dataset) are converted block by
block; any other matrix on disk is read into memory, an HDF5 dataset in binary64 as well (it is then a stored matrix,
like a float32 dataset). An operator given as a list of lists or as an array-like (an object with `__array__` and no
`matvec`) is a stored matrix whatever its dtype; in 3.x it failed as a black box without a `matvec`.
`compose.certify_low_energy` converts each sector's isometry, block and vectors once, before the U(1) restriction and
the decomposition audit, and lists the conversions in its record. A binary64 sparse matrix in the other byte order is
copied to native order.

Record and hashes. `arithmetic.input_widening` of the certificate (`input_widening` of the standalone records and of the
composition) lists, only when there are any, the inputs that were in a narrower floating format, with the caller's dtype
and `source_sha256` (array_sha256 of the input as given; per stored array for a sparse matrix). Hashes are of the
binary64 data: `matrix_sha256` widens before it sums repeated entries (it differs from the 3.x hash only for a
single-precision matrix whose repeated entries sum differently in single precision), and `eigenvectors_sha256` of
single-precision vectors is that of the converted array, which the arrays sidecar stores.

Integers and other types. Integer inputs were not affected, and their certificates and records are those of 3.x, bodies
and hashes (15 integer cases against cd0ca97: operators dense, sparse and with the plan, vectors, claimed eigenvalues,
observables, symmetry diagonals, isometries, stored eigenvectors, variational, moments, non-Hermitian, spectrum and
inertia records; the generalized record differs only in its hash over the run time, as between any two runs), except the
integer matrices with absolute row sums beyond 2^63 named above: integers are checked, used as given, converted only
where they are multiplied, and not recorded. Integer vectors, which 3.x refused with a numpy casting error, now certify;
boolean inputs (a TypeError in 3.x) are converted exactly. Values that binary64 cannot hold are refused with
`PrecisionError` (a `ValueError`, exported by the package) under one rule wherever they enter, the entry points of the
exact layer (`checker.exact_eigenpair_radii`, `exact_recheck_lowest`, `exact_sectors.exact_recheck_sector_lowest`)
included: a floating format wider than binary64 (an x87 or IEEE 128-bit long double; the decision is
`precision.classify_format`, tested for both on every platform), an integer beyond 2^53 that is not a binary64 number
(also in a list next to floats, where numpy would round it: Python integers, numpy integer scalars and integer arrays
alike; a Python integer beyond 2^64 or of 2^1024 or more), an object value v with float(v) != v (a Fraction 1/3, a
Decimal 0.1; exact object values are accepted, a change for `variational.state_from_dense`, which rounded them in 3.x;
NaN goes on to the finite check, as in a float array), non-numeric data, and an array-like whose conversion raises. A
complex array of the claimed eigenvalues of a Hermitian claim is converted as in 3.x (the real part, with numpy's
ComplexWarning). `claim_from_file` checks the eigenvalue file before it converts it. Every `certify-ed` command prints
'<command>: refused: ...' and exits with 2.

Memory. A narrower dense input now costs the caller's array plus its binary64 copy (1.5 times a float64 input for
float32); `cost.plan_for_claim` adds the caller's narrower arrays to its peaks. The copies are made before the memory
gates, so a claim that does not fit raises MemoryError instead of giving NOT_CHECKED (BUDGET_MEMORY). Array-likes are
materialized. Integer operators are used as given and converted where they are multiplied, as in 3.x; the exactness
check of an integer CSR, CSC or BSR matrix reads its nnz stored values only, so a value left past them is not refused (a
test for each of the three formats, with the first and the last stored value as negative controls). Upper moduli that a
caller passes to `OperatorAdapter.abs_matvec` must be binary64, like its vectors.

float64 and complex128 inputs give the same certificates and records as before, bit for bit (bodies without environment
and times, and arrays, on 14 models and records against cd0ca97, and claims with a complex eigenvalue array; hashes over
the run time differ between any two runs), also for vectors, observables and symmetry diagonals given as lists or
array-likes and for the sector composition; array-like observables, which 3.x refused, now certify. The computational
source hash changes (new module `precision.py` and the modules changed here). Tests: `tests/test_single_precision.py`,
`tests/test_precision_registry.py`. Not exercised here: the GPU products of D-05 (no device), which receive the
converted matrix, and a Linux run.

### The caller's matrices stay as given

`certify()` and `certify_variational()` now work on private copies of the CSR matrices they are given whose indices are
unsorted or repeated: for `certify()` the operator, the sector isometry, and the matrices in `Options.observables` and
`Options.approximate_symmetries`, on every device and again for the CPU recompute of a failed GPU run. A matrix given in
several places (the operator also as an observable, say) is copied once, so that a step working through one place sees
what the others did, as on the caller's matrix. Two matrix objects that share their arrays (the operator `D` and
`sp.csr_matrix(D)` as an observable) count as two matrices and get two copies; their first certificate can differ from
the one before this change in values and rounding bounds (the bounds were slightly larger in the cases tried; statuses
equal) and equals the certificate for two independent matrices. An entry of `Options.approximate_symmetries` that cannot
be read by index as (S, lattice) is passed on as given. The copies keep the index dtypes of the caller's matrices.
Before, the first run summed their duplicates and sorted their indices in place, through arrays shared with the caller's
matrices: the absolute value of the adapter, the S1 comparison, the sector audit, the S4 norm bounds and the label
records all did so. Without a model, or with a sector isometry, observables or approximate symmetries, a second call
with the same input then saw different matrices and could give a different certificate (or record); otherwise the
statuses and bounds were equal (S1's comparison record and the plan could differ), but the caller's operator was changed
and could be left with more stored values than `nnz`. Apart from the shared arrays above, the first certificate is
unchanged, since the copies go through the same steps as the caller's matrices did before, with two exceptions: the
no-underflow scan below, and, with `device="gpu"`, the certificate after a failed device run, which now equals the CPU
certificate (the recompute saw matrices of `Options` that the failed run had summed, and a matrix given both as the
operator and elsewhere had two copies). The second certificate is now equal to the first
(`tests/test_input_unchanged.py`, `tests/test_gpu.py`). Other entry points that take a matrix, for example
`OperatorAdapter`, `enclose_spectrum` and `certified_moments`, still sum it in place.

The copies cost one more matrix in memory each, for such inputs only, also for matrices of statements that are
skipped. They are made before the budget and memory gates, and the plan does not count them, so an operator that fits
in memory once but not twice now raises `MemoryError` from `certify()`. They replace the copy that
`certify(device="gpu")` made for the operator alone.

The no-underflow scan of a stored operator (`certify` and `certify_variational`) reads only its `nnz` stored values.
Before, values left past `nnz` could be scanned (left by a summation through another matrix object that shares the
arrays, inside `certify()` or before the call), and an operator whose stored values are normal numbers could get a
spurious UNDERFLOW_RISK; inside `certify()` this depended on whether the caller had read the matrix's
`has_canonical_format` before the call.

The computational source hash changes (`certify.py`, `variational.py`).

### Upper moduli in `fp`

`fp.modulus_up` returns, entrywise, an upper bound m ≥ |z| on the modulus of a real or complex array, formed from
correctly rounded products, sums and square roots with exact scaling by powers of two, at most a relative 12u above |z|
for normal values (`docs/proofs/fp_modulus-up.md`, Lemma M); `fp.abs_up` does the same for a dense array or a scipy
sparse matrix. No bound uses them in this change, and no bound, status rule or record changes. `modulus_up` returns real
floating input as `np.abs` gives it, integer and boolean input as float64 (one step up from 2⁵³), a float for every
scalar, and raises TypeError for a scipy sparse matrix, an object array and a complex type wider than complex128; it
works in passes of at most 2¹⁸ entries without copying its input. Known issues: the moduli of float16, float32 and
complex64 data are upper bounds, but a bound whose products are formed in single precision is not covered (the corollary
counts binary64 roundings; the entry points convert such input to binary64, see 'Single-precision inputs' above);
`abs_up`, like `abs`, sums the duplicate entries of a sparse matrix in place, so a product formed with the matrix before
the call is not covered by its moduli (direct calls of `commutator_bound`, `audit_sector`, `compress_operator` and
`certify_observable` on a matrix with duplicates; fixed since, see 'Repeated entries summed at the start'); the
floating-point items that the lemma assumes beyond those
`probe_float_environment` checks are tested with the test suite, not probed at run time. The derivation is new and
unverified: Sarang's check (D-12) is pending (independent re-derivation: verdict AGREES on the lemma, GAP on its
corollary, resolved; `docs/proofs/verify_modulus-up.py`, `tests/test_modulus_up.py`). The computational source hash
changes (`fp.py`).

### Non-finite bounds give no statement

A bound of the floating-point accounting that is not finite now gives no statement. Such a bound arises when a
product, a sum or a modulus overflows, for operator entries near the largest float (∞, and nan where an ∞ meets a zero
or another ∞), for real and complex data alike. S2 and S3 are INCONCLUSIVE with the new reason code `NONFINITE_BOUND`
(listed in `scope.REASON_CODES`, docs/SCOPE_MATRIX.md and the published schemas) and say that the radius is not finite
(the S2 summary used to say that an eigenvalue lies within it); S2 makes no accuracy statement, with the same code,
when the sector lift shift is not finite; the residual bounds and radii of the certificate are stored as ∞ instead of
nan. A nonzero claimed vector whose norm binary64 does not resolve (its squared norm underflows or overflows, as for
entries of about 10⁻¹⁷⁰ or 10¹⁷⁰) gets the new reason code `UNRESOLVED_VECTOR_NORM` instead, with the advice to
normalise the vectors (S2 and S3 were INCONCLUSIVE without a code). `inertia_dense` and `inertia_sparse` give no count
when their backward error is not finite (β = ∞, `conclusive` false; before, β could be ∞ or nan with a count, and
`certify(kind="lowest")` could then raise ValueError in the factorization of S3); the guard of `inertia_sparse` is
defensive (no input of the test suite reaches it; a test reaches it through a stand-in residual bound). A sector audit
with a non-finite defect does not pass (inf ≤ tol · inf passed before): S1 on a sector isometry is INCONCLUSIVE, and
the sector composition is INCONCLUSIVE with a summary that says the audit bounds are not finite. The variational
records (V1 to V3) and the moment records (M1 to M3) are INCONCLUSIVE with `NONFINITE_BOUND` when a bound of their
accounting is not finite (before, V1 and V2 could be CERTIFIED with a nan bound and M1 was CERTIFIED unconditionally),
and a sum-rule verdict on a nan endpoint is INCONCLUSIVE instead of CERTIFIED or FAILED. A non-finite observable bound
is reported as ∞ instead of nan. Records of real data change here: the label record of a cyclic symmetry gains the keys
`separation` (the floating-point root separation it divides by), `separation_note` (it is not a certified lower bound)
and `separation_rigorous` (false). Known issue: the label record's `certified` flag still rests on the floating-point
separation (an open D-12 item). `tests/test_nonfinite_bounds.py` covers these cases; the correlation records, the
sweeps, the MPS contraction, the Ozaki prototype and the GPU path are not covered by a test. The computational source
hash changes.

### Upper bounds for complex moduli

The bounds now take every modulus of complex data from `fp.modulus_up` (`fp.abs_up` for matrices; "Upper moduli in `fp`"
above). Before, they used NumPy's complex absolute value and counted it as one to three roundings; on Windows (NumPy
2.4.4) its error reaches 2.47u, and no bound on it is established. This covers the residual bounds of S2 (on the CPU and
on the GPU, whose moduli are formed on the host by the same functions, so that they equal the CPU moduli by
construction; the device path was not run after the change), the Rayleigh intervals of the Kato-Temple step and of the
variational records, the norm bounds, the backward errors of S3, and the bounds of observables, moments, commutators,
sector audits, pencils, non-Hermitian operators, sweeps, MPS contractions and the Ozaki prototype. Two two-sided values,
the C-13 fidelity and the Frobenius invariant of the S1 evidence, are formed from the squares of the components instead.
No constant and no status rule changes. For complex128 data the bound values change in the last bits (each modulus lies
at or above the exact one and, for normal values, at most a relative 12u above it, where NumPy's could lie below it).
For complex64 data the moduli were float32 values before and are binary64 upper bounds now, so those bounds can move
either way by more than that (a bound formed in single precision is not covered; the entry points convert such data, see
'Single-precision inputs'). An operator with an entry within a relative 12u of the largest float now has an infinite
modulus, and the statements that rest on it state nothing, by the rules of the previous entry: S2, V1, V2, N1 and G2 are
INCONCLUSIVE where they were CERTIFIED, S3 and V3 are INCONCLUSIVE with `NONFINITE_BOUND`, and `commutator_bound` is ∞
where it was finite (`tests/test_nonfinite_moduli.py`); for such an entry the moment, observable and sweep-affinity
bounds and the backward error of `inertia_dense` overflow with NumPy's moduli as well. Real data, and complex data whose
entries all have a zero real or imaginary part, give the same bounds and records as before, except in the non-Hermitian
record: its arithmetic text names `fp.modulus_up` instead of the hypothesis H-mod, which the bounds no longer need (its
four assumption strings and its record hash change, for real data too), and the bounds of a real matrix with complex
eigenpairs, whose eigenvalues and vectors are complex data, rise in the last bits. Cost: a modulus pass takes about four
times as long as `np.abs` on large arrays and about 0.1 ms per call on small ones; the S1 invariants take each modulus
once and cost what they cost before (Heisenberg chain, N = 20: 7.3 s against 8.9 s at commit cdf6ebb; 8.9 s and 9.0 s
against 11.7 s and 10.4 s at cd0ca97, the base of this stack, on a busier host); matrix-free operators pay the moduli in
every |H||x| application. The derivation is new and unverified: Sarang's check (D-12) is pending
(`docs/proofs/fp_modulus-up.md`, sections 3 and 4, and the correction notes of 13 derivation documents;
`tests/test_abs_audit.py`, which also fails on stale lines of its list, and the dynamic pin of
`tests/test_modulus_up.py`; `docs/proofs/verify_thm1_fp-accounting.py`). Known issue: the label audit of a cyclic
symmetry divides by a floating-point root separation and its record's `certified` flag rests on it (an open D-12 item;
the record says so, previous entry). The computational source hash changes.

### E6 removes its repository copies

`experiments/e6_mutation.py` makes one copy of the repository per worker (`mut<w>_*` next to the checkout, or in
`CERTIFY_ED_E6_COPY_DIR`). Up to 3.2.3 the copies were removed only after a complete run, with
`shutil.rmtree(ignore_errors=True)`: a run whose baseline failed kept them, and on Windows the read-only object files
of the git repository that a test creates inside each copy were kept silently even after a complete run. The copies
are now removed in a `finally` block, on any exception (SystemExit included) and on normal exit; after a failed
removal of a file or directory the owner's permission bits are set and the removal is tried once more (other failed
calls of `shutil.rmtree` are not retried, and an error of the retry does not propagate); each copy is registered
before it is filled; and the new record `cleanup` gives the number of copies and lists any that could not be removed
(the log names them too). The mutation sites, the sample and the records of the mutants are unchanged. The
computational source hash changes: it includes `experiments/`. Tests: `tests/test_e6_cleanup.py` (five tests; the
baseline-failure test fails with the script of 3.2.3).

### Housekeeping after joining the histories

No bound, status rule or record field changes, and the computational source hash stays the same. CI installs ruff
0.17.1 and runs pytest with one BLAS thread (the recorded radii of `tests/test_whole_spectrum.py` are compared
exactly); the forged-record test names `SchemaValidationError`, which ruff's rule B017 asks for; the nightly mutation
job passes its inputs through the environment. `CITATION.cff` describes the Zenodo DOI without the open question of
which DOI is the concept record. An author's e-mail address is removed from one arXiv comment of
`experiments/survey/survey_sample.json` (noted in `RESULT_practice_survey.md`). `docs/symveig_audit.md` keeps its
technical findings, `docs/applications.md` states the current reading of the S = 1 discrepancy, and
`legacy/README.md` says how `legacy/v1` relates to the tag `v1.0.0`.

### GPU products (roadmap D-05; branch feature/gpu-d05, first named track/gpu-d05)

With `device` left at `"cpu"` no bound, status rule or record field of `certify()` changes. With `device="gpu"`, S2's
evidence gains a `device` record and every other number of the certificate is the same bit for bit. The computational
source hash changes (new module `gpu.py`, the device hook of `OperatorAdapter`, the products of `enclosure.residuals` and
of the Kato-Temple step taken through `OperatorAdapter.both_products`).

- **GPU products for S2 (`certify_ed/gpu.py`, `Options(device="gpu")`, default `"cpu"`).** For a stored sparse operator,
  H X and |H| |X| are formed on a CUDA device by kernels that perform scipy's CSR operations in scipy's order: each row
  sum starts from +0.0 and adds the products of the stored row in index order, every product and every sum rounded
  once to nearest (`__dmul_rn`, `__dadd_rn`, NVRTC option `--fmad=false`), complex products as
  (ar xr - ai xi) + i (ar xi + ai xr). One pass over the matrix forms both products for up to eight vectors, in numpy's
  C layout. Under binary64 round to nearest with gradual underflow these are the operations of the CPU path, so the
  products, and every bound built from them, are bit for bit those of the CPU path; no new rounding analysis enters.
  Two guards: `gpu.probe()` (once per device: +, - and * against numpy on three magnitude ranges, gradual underflow on
  fixed cases, the kernels against scipy on random real and complex CSR matrices with empty rows, unsorted indices,
  subnormal and large entries) and a spot check of 64 rows of every product against scipy. Without CuPy or a device,
  after a failed probe or spot check or any other CuPy or CUDA error, for a dense or matrix-free operator, an
  unsupported dtype or too little device memory, the CPU forms the products and S2's evidence `device` says why
  (`requested`, `used`, `reason` or `fallback`; for a device in use its name, compute capability, CUDA and CuPy
  versions, the number of products, the spot-checked rows and the seconds; the certificate schema documents the
  field). `used` is true only when products of the certificate came from the device. When the device fails after
  products were taken from it (`gpu_products_at_fallback` > 0), those products are not trusted and `certify()` computes
  the whole certificate again with the CPU products (`recomputed_on_cpu`). The device copy of H is freed when
  `certify()` returns. The module needs NVRTC but not the CUDA headers (it launches no CuPy elementwise kernel).
  `Options.device` must be `"cpu"` or `"gpu"`; any other value, `None` included, makes `certify()` raise
  `ValueError`. A recorded device error is put on one line and cut to 300 characters. A CSR operator with duplicate
  entries was served by the CPU when it was certified with its model (`|A| does not share the pattern of A`), because
  the S1 comparison compacted it in place before the products were formed; since 'Repeated entries summed at the
  start' it is summed when certify() copies it and is served by the device like any other.
  Device memory is bounded by `CERTIFY_ED_GPU_MEM_GB` or `GPU_MEM_GB` (default 8 GiB) and by 90 % of the free device
  memory; column blocks change no bit. `CERTIFY_ED_GPU_DUTY` or `GPU_DUTY` in (0, 1) sets a duty cycle for shared
  machines.
- `enclosure.OperatorAdapter(op, norm_bound=None, device=None)` and `OperatorAdapter.both_products(X)` (the pair
  `(matvec(X), abs_matvec(X))`, one pass on the GPU). On the CPU `both_products` calls `matvec` and `abs_matvec` as
  before, so the CPU path is unchanged.
- `tests/test_gpu.py` (the tests that need a CUDA device skip without one; the fallback tests, and the tests of the
  residual and Kato-Temple wiring and of the device record with a stand-in device that forms the scipy products, run
  everywhere),
  `experiments/d05_fp_probe_gpu.py` (the binary64 arithmetic of a device: round to nearest of +, -, *, /, sqrt and fma,
  directed rounding, subnormals, contraction of a*b + c under NVRTC's default flags) and `experiments/d05_gpu_bench.py`
  (products and residual bounds against the CPU on Heisenberg chains, with a breakdown of the CPU time of
  `residuals`, and `certify()` with S2 on both devices). Measurements on an NVIDIA H100 80GB HBM3 in `RESULT_D-05.md`.

### Scale track (roadmap D-03, D-04, H-04, groundwork of G-10; track/scale)

No bound, status rule or record field of `certify()` changes; the computational source hash changes (new modules
`ozaki.py` and `parallel.py`, a keyword of `enclosure.enclose`, the sector loop of `compose.certify_low_energy`
moved into a function).

- **D-03 error-free residual and Gram products (prototype, UNVERIFIED, not the default).** `certify_ed/ozaki.py`
  splits operands into slices of beta bits that share one power of two per row (H) or column (X, mu), so that every
  slice product on BLAS or SciPy's sparse kernels is exact (Lemma P: L 2^(2 beta) <= 2^53 and units >= -1074), sums
  the slice products with Sum2 (Ogita, Rump and Oishi 2005) and bounds the remainders: `ozaki_gram` /
  `ozaki_column_dots` (X^H Y with an entrywise bound), `ozaki_residual` (H X - X diag(mu) with an entrywise bound
  without the gamma_w (|H||X| + |X||mu|) term), `residual_report` for the new keyword
  `enclosure.enclose(..., residual_report=None)` (None, the value of every caller, keeps the 3.2 path bit for bit).
  Refused with `NotApplicable`: non-finite data, entries >= 2^480, more than 2^26 terms, spec and black-box
  operators; slices are formed only with units >= 2^-537 (every unit pair then sums to >= -1074), smaller parts are
  bounded as remainder. Draft derivation `docs/proofs/D-03_ozaki_draft.md` (Theorems G and R, status UNVERIFIED,
  independent re-derivation not done, Sarang's check pending); `docs/proofs/verify_D-03.py`: 1000 random + 14
  adversarial cases against exact rationals (python-flint), 4 negative controls detected, 0 violations
  (`docs/proofs/runs/verify_D-03.txt`); `tests/test_ozaki.py` (14). Measurement on the eleven E2 points of the 3.2.1
  run (`experiments/d03_ozaki_tightness.py`, record `docs/proofs/runs/D-03_tightness.json`; the default radii
  reproduce the run's records): Theorem-1 radii 0.32 to 0.62 of the default, largest enclosure radius 0.24 to 0.64,
  the reported S2 radius 0.81 to 0.93 on U(1) blocks (the S1 model shift dominates) and 0.37 to 0.54 on k = 0 blocks;
  the residual costs 9.5 to 29 times the default (at most 2.24 s at dimension 112720); the Gram defect eta is
  unchanged and the D-03 Gram is 0.76 to 1.66 times as fast as `fp.exact_gram` on the E2 clusters (g = 4 to 7),
  up to 24.6 times on 32 random columns.
- **D-04 parallel certification with a memory budget per worker.** `certify_ed/parallel.py`: `run_tasks` runs
  independent tasks on W worker processes (default W = 1: the plain loop in this process, no worker). Budget per
  worker = (process cap - memory held) x 0.9 / W, the cap read from the job object (Windows) or RLIMIT_AS (POSIX),
  else the available physical memory; each worker caps itself at it, so the workers together stay inside the cap
  (the 3.2.0 E4 crash). A task predicted above the budget, failing in a worker (exception, dead worker) or showing a
  resource limit (NOT_CHECKED for memory or time, an inertia `resource_failure`) runs afterwards in this process, so
  its result is the serial one. Workers exchange pickles through files (no pipes; `multiprocessing` pools need named
  pipes, which the restricted environment of the development machine refuses). `certify_many(jobs, workers)` for (claim, spec,
  options) triples; `compose.certify_low_energy(..., workers=1, cap_mb=None)` for sectors (the parallel path follows
  the serial loop's choice between a sector's U(1) restriction and the full matrix; the scheduling record is under
  `parallel`). `tests/test_parallel.py`: every status and every recorded number (timings excluded) identical for 1,
  2 and 4 workers; deferral, retry after MemoryError, a dying worker, the worker cap.
- **H-04 performance regression tests and G-10 groundwork.** `experiments/perf_points.py` measures E2 rows exactly as
  `experiments/e2_cost.py` does (producer and certifier processes, 4.5 GiB cap, one thread, seeds of the runs) or
  copies them from a run record (`--from-run`); `tests/fixtures/perf_baseline.json` holds the four small rows of
  the 3.2.1 run (dimensions 810 to 3432). `tests/test_perf_regression.py` is skipped unless pytest runs with `--perf`
  (new option in `tests/conftest.py`) or `CERTIFY_ED_PERF=1`: statuses equal to the baseline's, time <= 2 x baseline
  + 2 s, peak memory <= 1.5 x baseline + 64 MB (factors settable by environment variables).
  `experiments/bench_table.py` tabulates certify() time, S3 and S8 time and peak memory of any measurement against
  a run's E2 record (Markdown, CSV, JSON).

### New statements track (roadmap E-02, N-13; track/non-hermitian)

A new claim kind for non-Hermitian eigenproblems. Everything below is UNVERIFIED (D-12, Sarang's check pending) and
additive: no existing bound, status rule or record field changes. The source hash changes (new module, extended
enumerations).

- `certify_ed/nonhermitian.py` (`certify_nonhermitian`, `format_nonhermitian`; record schema
  `certify-ed/nonhermitian/1.0`) and the command `certify-ed nonhermitian`. Four statements for claimed eigenpairs
  `(mu_i, v_i)` of a dense real or complex `A` of dimension at most 2000: N1 backward errors (each `mu_i` is an exact
  eigenvalue of some `A + E_i` with `||E_i||_2 <= eps_i`); N2 a bound on `||V^-1||_2` from a computed inverse `W`
  (Neumann); N3 Bauer-Fike inclusion (every eigenvalue of `A` lies in a disc of radius `rho = beta ||R||_F` about some
  `mu_i`; `A` need not be diagonalizable); N4 counting (each connected group of discs holds exactly as many eigenvalues
  as centres, with algebraic multiplicity). N2 to N4 need the whole spectrum; the record says NOT_CHECKED with
  NEEDS_WHOLE_SPECTRUM for a subset and NEEDS_DEPENDENCY when N2 fails.
- New reason code `ILL_CONDITIONED_EIGENVECTORS` (N2 inconclusive: `||I - W V||` not provably below 1); its next action
  in `diagnostics.py`; the record schema and the certificate schema list the new kind and reason code
  (`schema/*.json` regenerated). `docs/SCOPE_MATRIX.md` has the new rows.
- `docs/proofs/E-02_non_hermitian.md` (derivation, floating-point accounting with an opt-out for subnormal inputs),
  `docs/proofs/verify_E-02.py` with the recorded run `docs/proofs/runs/verify_E-02.txt` (2696 random and 547
  adversarial cases in exact arithmetic, 0 violations; negative controls detected in 36/36, 36/36, 34/36 and 200/200
  cases), an independent second derivation and adversarial script under `docs/proofs/independent/` (verdict
  AGREES-WITH-REMARKS, `docs/proofs/VERDICTS.md`), the cases in `corpus/nonhermitian/` (11 cases, 0 unsound, 0 alarms)
  and `tests/test_nonhermitian.py` (14 tests).
- The exact parts that N1 to N3 use (the bound of Lemma 1, Theorem 2 with its residual form, the bound of Lemma 3, and
  Theorem 4 (b) combined with Lemma 3) are formalized in Lean 4 with Mathlib in the separate repository
  certify-ed-project (`reverification_lean/NONHERMITIAN.md`, now `docs/lean/NONHERMITIAN.md` of this repository). The counting statement of N4 and the floating-point
  accounting are not.

### Lean product track: external verifiers (roadmap item N-04; track/external-verifier)

- `certify-ed verify CERT.json` checks the integrity of a saved certificate (body hash, array hashes, scope block, as
  `Certificate.load` does) and prints its summary. With `--external CMD`, or the environment variable
  `CERTIFY_ED_EXTERNAL_VERIFIER`, it then runs a configured external verifier on the certificate, for example the exact
  checker `cecheck` of the Lean re-verification through its driver `Verify/cecheck_bundle.py` in certify-ed-project (now `lean/Verify/`), or
  the C verifier of `verifier/`. The command is a template with the placeholders `{certificate}`, `{sidecar}`,
  `{bundle}`, `{operator}` and `{report}`; it runs without a shell. Exit code 0 of the program is recorded as PASS, 1
  as FAIL, any other as ERROR, and a run past `--timeout` as TIMEOUT.
- The verdict goes to a separate external-verification record (schema `certify-ed/external-verification/1`, default
  `CERT.external.json`): the hashes and statuses of the certificate as read, the command and the SHA-256 of the
  program, exit code, run time, the tails of its output, and the verifier's JSON report (hashed; its `verdict`, `level`
  and `statements` copied as the verifier's words). The certificate file is not modified and no status, bound or count
  depends on the verdict; the record states this in `status_effect`. The command exits with 0 when the integrity
  check passed and the verifier (if any) reported PASS, 1 when the integrity check failed (no verifier is then run),
  and 2 when the verifier reported FAIL, ERROR or TIMEOUT.
- API: `certify_ed.external.verify_external(certificate, command, bundle=, operator=, sidecar=, report=, record=,
  timeout=)`, also importable from `certify_ed.api`. `certify_ed/external.py` is listed in
  `provenance.NON_COMPUTATIONAL`, and no module that computes a status imports it (test
  `test_no_status_code_imports_the_external_module`), so the computational source hash is unchanged.
- Tests: `tests/test_external_verifier.py` (stub verifiers for PASS, FAIL, ERROR, TIMEOUT and a missing program; the
  certificate bytes and statuses unchanged after every outcome; an unset placeholder stops the run before the program
  starts; CLI exit codes and the environment variable; no verifier runs on a certificate that fails its integrity
  check). `docs/api.md` regenerated (`docs/make_api.py` gains the section on external verifiers).

### Applications track (roadmap N-11, N-12; track/applications)

Applications N-11 and N-12 of the development roadmap. New code only; no existing bound, status rule or record field
changes. The source hash changes because files under `certify_ed/apps/` are added or extended.

- `certify_ed/apps/pyrochlore/nine_coupling.py`: the nine-coupling spin-1/2 crown of Kránitz and Penc (Appendix D of
  arXiv:2601.07800): Table V orbits, printed couplings with both readings of the digit in parentheses, exact matching
  conditions, D3d automorphisms, the abelian subgroup {E, C2', i, σd} with the spin flip, a block-by-block exact count
  (`count_below_by_block`, the construction of `exact_sectors.exact_count_below` with one block in memory at a time), a
  floating-point-layer count on the exactly representable block congruence (`count_below_by_block_float`, via
  `inertia.inertia_dense`), an integer Rayleigh-quotient upper bound, `certify_nine(layer=...)`, and the exact count of
  selected blocks at a given shift (`certify_blocks`) with `combine_blocks`, which joins disjoint block records into
  the exact lower bound.
- `experiments/n11_crown_nine.py`: record of the certificate at the printed couplings (`--float-layer` for the
  floating-point layer, `--compare` for the other readings, `--blocks` and `--combine` for an exact re-check split
  over processes or machines).
- `certify_ed/apps/aklt/estimate.py` (`plan_eta`): the block sizes, memory and time of `eta.certify_eta` without forming
  any matrix; `lattices.honeycomb_method3()`: the union of two Method III terms of Pomata and Wei for the honeycomb.
- `experiments/n12_honeycomb_estimate.py`: the honeycomb estimate (largest bordered block 1,293,292 rows), calibrated on
  the E10 blocks of the 3.2.1 run, and the exact product of the printed gap constants.
- `tests/test_apps_applications_next.py`: 8 tests (orbit table against the reduced model, embedding, D3d, block counts
  against `exact_count_below` with a non-symmetry as negative control, single-block counts joined by `combine_blocks`
  with a missing block, a repeated block, a changed shift and a nonzero count as negative controls, Rayleigh upper
  bound, plan against the E10 block sizes, honeycomb geometry).

## [3.2.3] — 2026-11-12 (branch `fix/3.2.3` on `v3.2.2`; found by the 3.2.2 evidence run `run_full_20261112`)

Two corrections found by the 3.2.2 evidence run; no bound changes. The comparison of that run with the 3.2.1 run
(`run_full_20261105`) has no MISMATCH leaf in E0, E1, E3, E5, E7, E8, E9 and E10; its E2 and E4 leaves and the abort of E6
are explained in `RESULT_evidence_run_3.2.2.md`.

- **S1 and the memory gate of 3.2.2.** Without `budget_mb`, 3.2.2 let the memory left under the process memory cap gate
  every statement, S1 included. The S1 estimate (dimension x terms x 2 entries of 32 bytes, made for a budget) is a coarse
  upper bound: under the experiments' job-object cap of 4608 MB the 3.2.2 run refused S1 (NOT_CHECKED, `BUDGET_MEMORY`) for
  the E2 block chain N=22, k = 0, at an estimate of 16896 MB, where the 3.2.1 run had certified S1 at a peak of 2989 MB for
  the whole certifier process, and for the second case of E4 W4 (J1-J2 chain, J2 = 0.5, N=20, k = 0, estimate
  7680 MB; the first case, J2 = 0, estimates 3840 MB and was certified in both runs). A reference build that does not
  fit ends in a caught `MemoryError` and an S1 NOT_CHECKED, as in 3.2.1 (E2 chain N=24, k = 0). `scope.Budget.memory_ok`
  gains `use_cap` and `certify._gate` passes it; S1 is gated by an explicit budget only, and the factorizations and the
  other statements keep the gate of 3.2.2. Test: `tests/test_memory_gate.py::test_cap_does_not_gate_s1_but_still_gates_factorizations`.
- **E6 copies next to the repository.** `experiments/e6_mutation.py` made its copies of the repository in the system temp
  directory. In the restricted environment of the 3.2.2 run git could not create a repository there, so
  `tests/test_review_fixes.py::test_imp05_source_fingerprint_ignores_lost_executable_bit` failed in the copy, the
  unmutated baseline counted as killed and E6 stopped before its first mutant. The copies are now made next to the
  repository (or in `CERTIFY_ED_E6_COPY_DIR`), and the test skips when git can work neither in its temp directory nor next to
  the package, as it already did without git.

## [3.2.2] — 2026-11-11 (branch `track/hardening-3.2.2` on `dev/3.2` fa86456; the tag `v3.2.2` and its evidence run follow the merge)

Hardening release (Wave 5 of the development roadmap, items N-01, N-02, N-03, H-02). No bound changes inside the range of the
floating-point guards: on ten fixture certificates (dense and sparse operators, real and complex data, spec and matrix-free
operators, kinds lowest/window/all, a vectorless window, S6, S7, an UNDERFLOW_RISK input) every statement record of this
version equals that of fa86456 except for the timings. What changes is that the code now refuses to bound where the proof does
not reach, and that without a memory budget the process memory cap decides whether a factorization is started. No new
mathematics: the range is the hypothesis already stated in `docs/proofs/thm1_fp-accounting.md` and `D-01_sparse-residual.md`.

- **Range of the floating-point guards (N-01, finding L-3 of the Lean formalization).** The guards of Theorem 1 (Lambda4 for the
  norms, Lambda5 for |A||x|, Lambda6 for E) and the residual of D-01 (hypothesis H3) are established for vectors of n <= 2^26
  entries and row widths w <= 2^26 only; Lambda4 with N = 2n fails from n = 84886744 on, and the sentence that extended Lambda6
  beyond 2^26 fails at w + 2 = floor(2^53 / 3) (erratum of 10 Nov 2026). New: `fp.GUARD_RANGE_MAX = 2**26`,
  `fp.GuardRangeError` (a `ValueError`), `fp.check_guard_range`, `fp.guard_range_findings`. `fp.norm2_upper` and `fp.norm2_lower`
  (and through them `fro_upper`), `enclosure._rounding_bound`, `enclosure.rayleigh_interval` and
  `ldl_residual.sparse_ldl_residual_bound` raise it above the range before computing anything. `certify()` checks the dimension
  and `adapter.width` before S2: above the range S2 and the statements resting on its enclosures or on the factorization bounds
  (S3 for kinds lowest/window/all, S4, S7, S8) are INCONCLUSIVE with the new reason code `FP_GUARD_RANGE` and a `guard_range`
  evidence record. A `GuardRangeError` from a norm of more than 2^26 entries inside that range (for example ||X_g||_F of a
  cluster with n g > 2^26) is reported the same way by S2 and by S1; an S4 cluster record then carries FP_GUARD_RANGE, and
  `inertia.inertia` reports no count (for example ||R||_F of a dense LDL^T with n > 8192), which makes S3 INCONCLUSIVE with
  FP_GUARD_RANGE and an S8 record INCONCLUSIVE. `scope.REASON_CODES`, `diagnostics.NEXT_ACTION_BY_CODE`, the schemas
  (re-rendered), `docs/SCOPE_MATRIX.md`, `docs/faq_inconclusive.md` and `docs/presets.md` name the code. Status changes against
  3.2.1: only above the range, where 3.2.1 returned bounds outside the range in which they are established. The largest
  dimension in the 3.2.1 run record is 1116229 (E9); whether a normed array of that run exceeded 2^26 entries is shown by the
  3.2.2 run (a FP_GUARD_RANGE status in the comparison). Tests: `tests/test_guard_range.py` (2^26 allowed, 2^26 + 1 refused with
  a zero-stride view and a fake adapter, no large allocation; certify() with the limit lowered; a spec whose row width bound is
  2^25 + 52 against one with 2^26 + 54).
- **Pinning tests for the E6 survivors (N-02).** `tests/test_e6_pins.py` pins the formula at each of the seven soundness-relevant
  survivors of the 3.2 mutation sample (`E6_inspection_worksheet_3.2.0.md`) and at the `checker.py:535` gap: the complex flag of
  `sectors.audit_sector`, the rounding term, kappa and the observable main term of `eigenspace.py`, the count of a complex block
  from its real embedding in `exact_sectors.py`, the fermion letter amplitudes in `localops.py`, the counted flag of
  `spectrum.merge_intervals` and the separation test of the witness count in `checker.certify_by_counts`. Each of the eight
  mutants of `experiments/e6_mutation.py` (same site indices as in the 3.2.0 and 3.2.1 runs) fails these tests;
  `experiments/e6_pin_check.py` repeats that check. The `localops.py:189` mutant changes no matrix: every builder (bitwise,
  `SpecOperator`, `MatrixFreeOperator`, `checker.exact_matrix`) masks amplitudes whose output digit is out of range, so the
  worksheet's reading 'the built matrix changes' does not hold; the test pins the contract of `shift_components` instead.
- **Memory gate from the process memory cap (N-03).** `cost.process_memory_cap()` reads the cap the evidence runs set (a Windows
  job object with a per-process or job memory limit, `RLIMIT_AS` on POSIX) and the memory in use; `cost.memory_limit_mb`,
  `cost.memory_cap_note`. Without `Options.budget_mb` the memory left under the cap takes the place of the budget in
  `scope.Budget.memory_ok` (statement gate), in `inertia.inertia` (dense and sparse factorizations, `cost.dense_inertia_mb` /
  `cost.sparse_inertia_mb`) and in `cost.recommend_inertia_method`. A factorization predicted above it is NOT_CHECKED with
  `BUDGET_MEMORY` before it starts, instead of a process that ends at the cap (3.2.0 run, E4 W4). With a budget, or without a cap,
  nothing changes. `certify()` now sets `BUDGET_MEMORY` explicitly on an S3 that is NOT_CHECKED because a factorization was not
  attempted or not completed (`scope.classify_not_checked` read the words 'memory budget' of such a summary as `BUDGET_TIME`;
  with a budget the statement gate refuses first, so this mattered only for a refusal inside the factorization). Status changes
  against 3.2.1: under a cap and without a budget, an S3 or S8 whose fill-model prediction exceeds the headroom is NOT_CHECKED
  although it may have fitted (the fill model is fitted to the Heisenberg chain); the 3.2.2 run's comparison shows any such
  leaf. Test: `tests/test_memory_gate.py` caps a child process (job object, 326 MB on the development machine) above its own
  usage and certifies a diagonal operator of dimension 10000 whose predicted sparse factorization (856 MB) exceeds the headroom.
- **Property-based tests (H-02).** `tests/test_properties_fp.py` compares fp.py and enclosure.py with exact rational arithmetic
  (`fractions.Fraction`) on inputs drawn by hypothesis (derandomized; magnitudes 2^-600 to 2^200, real and complex, dense and
  sparse): the gamma constants, the norm guards for every magnitude and with the 3u slack in the normal range, `exact_dot`,
  `fro_upper`, `inf_norm_upper`, the entrywise bound E, `upper`, `xnorm_lower`, the Theorem 1 radius against the exact residual
  norm, the Rayleigh interval and the cluster bound's eta. hypothesis is added to the `test` and `dev` extras; the module is
  skipped without it.

The source hash changes (computational files: `fp.py`, `enclosure.py`, `ldl_residual.py`, `inertia.py`, `certify.py`, `cost.py`,
`scope.py`, `diagnostics.py`, `__init__.py`, and `experiments/e6_pin_check.py`). The number of mutation sites of `fp.py`,
`enclosure.py`, `inertia.py` and `certify.py` grows, so the E6 sample of the 3.2.2 run differs from that of 3.2.1 although the
seed is the same.

Full test suite at ddf83e1 (Windows, Python 3.11.17, numpy 2.4.4, scipy 1.17.1, hypothesis 6.170.15; a machine shared with other work): 1210 passed, 16 skipped (no C compiler for
the verifier, the Linux .so probe, figure scripts without run records, the 12870 fixture, a check that needs a primary git
checkout), 0 failed, in 3 h 04 min. The eight mutants of N-02 were re-run against that head with `experiments/e6_pin_check.py`:
all killed.

## [3.2.1] — 2026-11-04 (tag `v3.2.1`; the version of the 3.2 evidence run)

One robustness fix found by the 3.2.0 evidence run; no bound, status rule or record field changes.

- `cost.residual_threads` (used by `ldl_residual.sparse_ldl_residual_bound`, the D-01 a-posteriori S3 residual) now
  returns 1 unless `CERTIFY_ED_RESIDUAL_THREADS=<n>` asks for more. In the 3.2.0 run, E4 W4 (J1-J2 square 4x4, J2 = 0.5,
  dimension 12870) under the experiment's 5 GiB job-object cap ended with an access violation inside SciPy's sparse
  product while eight row blocks of the residual were formed concurrently: an allocation failure in a worker thread
  under a committed-memory cap is not turned into `MemoryError`. With one thread the same case certifies S3 under the
  cap (gap >= 0.287); without the cap both settings certify. The bound is independent of the thread count (test
  `test_residual_bound_does_not_depend_on_the_default_thread_count`), so no certified quantity changes. The 3.2.0 run's
  other steps are unaffected; the 3.2.1 run repeats every step from this tag (D-44).

Post-tag, non-computational (the run's source hash `cb73dec3e4433a3b` is unchanged): `experiments/make_numbers.py` counts
an E2 row whose certifier hit the experiment's S3 limit and left its certificate without S3 as a certificate, not a crash
(macro `CnumSthreeTimedOut`; commit 44d318c5); the figure scripts read run labels from the manifests and
`docs/figures_run_3.2.1/` holds the record-driven figures of the 3.2.1 run; `RESULT_evidence_run_3.2.1.md` records the
run and its comparison with 3.1.0 (10 MISMATCH leaves, all documented changes) and with 3.2.0 (none).

Documentation corrections of 10 Nov 2026 (non-computational; source hash `cb73dec3e4433a3b` unchanged): two explanations in
`RESULT_evidence_run_3.2.1.md` (the E6 `copy.files` leaf reflects the number of tracked files, 215 at `v3.1.0` and 915 at
`v3.2.1`; the 64 leaves missing against the 3.2.0 run are 48 in E2 and 16 in E4); the non-empty-interval hypothesis of
Proposition 14 in `docs/theory.md` 9.1; an erratum to the closing condition of the guard Lambda6 in
`docs/proofs/thm1_fp-accounting.md`. The last two were found by the Lean formalization in the separate repository
certify-ed-project (`reverification_lean/COUNTING.md`, `CORE.md`; now in `docs/lean/` of this repository).

Further errata of 10 Nov 2026 from the same formalization (`reverification_lean/ENCLOSURE.md`, now `docs/lean/ENCLOSURE.md`; non-computational, source
hash unchanged): one inequality in the proof of Theorem U5 (`docs/proofs/int05_underflow.md`; conclusion unaffected), the
argument for part (b) of D-02 (a second-order margin, not a spare index; `docs/proofs/D-02_matrix-free.md`), the width of
`from_float` below the grid resolution (`docs/proofs/L17_dyadic_exp_ln.md`), and the index of the computed |H|_abs sums for
complex amplitudes in Lemma A1 (`docs/proofs/appA_model-shift.md`; covered by the code's width). No bound or status changes.

## [3.2.0] — 2026-11-04 (tag `v3.2.0` on `dev/3.2`; evidence run pending, see RESULT_integration_3.2.md)

`__version__` = 3.2.0 (3.2.0.dev0 during development: every entry below was written under that name). Summary of the release: the
D-12 backlog derived, machine-checked and independently re-derived (22 documents in `docs/proofs/`, verdicts in
`docs/proofs/VERDICTS.md`; Sarang's check pending for every document; two errors found by the independent check were corrected
by looser code); INT-05 closed; Theorem 2 with Kahan's constant rho; new statements C-03, C-04, C-06, C-07 (first part), C-12,
C-13 (API), C-16, E-03, E-04, E-05, E-07; the a-posteriori sparse S3 residual (D-01) and matrix-free S2 (D-02); the independent C
verifier (`verifier/`); thirteen figures (`docs/figures/`); the Waves 0-1 engineering of the roadmap. Statuses of 3.1.0 records
can change only by the documented bound changes (listed per track below) and the downgrades to INCONCLUSIVE under UNDERFLOW_RISK.

### Release integration (2026-11-03/04)

- Lead corrections after the independent check: `enclosure._rounding_bound` uses gamma_{w+3} for complex data (thm1 (S2) and
  D-02 Lemma M3 gaps; looser), `fp.norm2_lower` returns 0 when the squared norm overflows (int05 ERROR; looser),
  `sweep.certified_crossing_interval` adds the affinity defects at interior grid points (E-04 ERROR; looser),
  `exact_degeneracy._record` names the exact bracket (C-16 wording). Negative controls in `tests/test_independent_check.py`.
- Appendix A verification script run (386 random + 681 adversarial, 0 violations).
- Figures regenerated from the final tree: `fig_scope_vs_survey` (3.2 scope), `fig_rounding_accounting` (INT-05 terms),
  `fig_roadmap_progress` (status 2026-11-03: 43 of 78 items, 270 of 470 points).
- Release suite 1168 passed / 8 skipped; 16-mutant sample 10 killed, the two reachable survivors (exact_sectors weights branch,
  eigenspace guard) turned into tests, the other four equivalent or heuristic (RESULT_integration_3.2.md).
- Known limits carried into the release notes: C-07 continued-fraction bounds, C-13 CLI, C-16 sector path, `exact_bracket`
  dimension cap 600, D-01 out-of-core, verifier scope (no sector/complex/vectorless paths), E6 survivors of the 3.1.0 run
  awaiting verdicts.

### Development history (3.2.0.dev0)

The computational source changes (certify.py, fp.py, scope.py), so records made
with it are not comparable by `source_hash` with the 3.1.0 evidence run; no statement that 3.1.0 certified
becomes *more* certified here (soundness rule), and the only status changes are downgrades to INCONCLUSIVE
under the new reason code below.

Integration (2026-10-29): seven tracks of roadmap Waves 0 and 1 merged in the order known-issues, core-api,
format-packaging, producers, statements, whole-spectrum (its commits re-written to LF line endings, content
unchanged), viewer-corpus. Conflicts were additive except two: `certify.py`'s observable loop now applies the
Hermitian decomposition (C-05) to the parsed operators of C-15, and an inverted window is refused when the
Claim is built (C-14) rather than reported by S3 (C-02 test adjusted). `Certificate.load` validates the schema
before the hashes. Full suite on the merged branch: see `RESULT_integration_3.2.md`. Seventeen CLI commands:
env, certify, import, plan, statement, crossing, sweep, levelstats, extrapolate, view, presets, conform, spectrum,
list, test, reproduce, numbers.

### Variational and dynamics track (roadmap E-05, E-03, C-07 first part; track/variational)

Derivations in `docs/proofs/<id>_<name>.md` with verification scripts (D-59; independent re-derivation pending). The
three modules are additive (no existing bound changes); their results are standalone JSON records validated by the new
`schema/statement-record-1.0.schema.json` (`schema.validate_record`), whose status vocabulary adds
CERTIFIED_UNDER_HYPOTHESIS (a bound that rests on a named, declared hypothesis; the schema requires the hypothesis
list to be non-empty) and DECLARED (a producer value nothing rests on) to the certificate statuses, so that neither can
be read as CERTIFIED. New reason code DECLARED_ESTIMATE. `diagnostics.record_next_action` / `annotate_record` give every
non-certified record statement a `next_action`.

- **E-05 variational certificates for non-ED states.** `certify_ed.variational.certify_variational(operator_or_None, psi,
  spec=..., gap_hypothesis=..., gap_source=..., gap_certificate=..., declared=...)` and `certify-ed variational`: V1 the
  Rayleigh upper bound λ₁ ≤ θ (unconditional; the rounded quotient is enclosed through `enclosure.rayleigh_interval`,
  the model shift σ of a spec is added), V2 the Theorem 1 existence radius r at θ (+σ by Weyl), V3 Temple's lower bound
  λ₁ ≥ θ − r²/(ρ − θ) for θ < ρ ≤ λ₂ — CERTIFIED when ρ is read from a certificate of a 'lowest' claim on the same
  operator (S2 and S3 CERTIFIED: second smallest lower endpoint of the enclosures for k ≥ 2, S3's
  `next_eigenvalue_lower_bound` for k = 1), CERTIFIED_UNDER_HYPOTHESIS with the named hypothesis `declared_gap` (ρ and
  the producer's source text, repeated in the statement text) when ρ is declared, INCONCLUSIVE when θ_hi ≥ ρ — and V4
  producer-declared stochastic estimates (energy, variance from samples) with status DECLARED (DECLARED_ESTIMATE).
  Adapters: a dense vector; an MPS (`state_from_mps`: open-boundary tensors contracted left to right for dimension
  ≤ 2²², else SIZE_LIMIT) with the entrywise rounding bound γ_M|A⁽¹⁾|⋯|A⁽ᴸ⁾| of the contraction recorded as
  `contraction_error` and the Rayleigh-quotient difference between the source MPS and the contracted vector (Lemma 5)
  — the certified statements are about the contracted vector; a sparse CI vector (`state_from_sparse_ci`, exact scatter,
  duplicate indices refused). The no-underflow scan of the state and operator entries makes V1–V3 INCONCLUSIVE
  (UNDERFLOW_RISK); a norm too small to resolve gives NOT_CHECKED; matrix-free and non-Hermitian operators are refused.
  Mathematics: `docs/proofs/E-05_variational.md` (Rayleigh–Ritz, Theorem 1, Temple 1928 / Kato 1949 with the exact
  hypothesis, the floating-point accounting of θ and r, the MPS contraction bound). Verification: 666 random + 294
  adversarial cases, 0 violations; negative control (ρ = λ₃ > λ₂ declared on two-level mixtures): the bound is broken
  in 66/66 cases while the record stays CERTIFIED_UNDER_HYPOTHESIS and names the hypothesis. Tests
  `tests/test_variational.py` (12): 8-site ring, certificate-sourced ρ (k = 1 and k = 4), false gap hypothesis,
  orthogonal trial state, mismatched certificate, tiny norms (2⁻⁴⁵⁰ valid, 2⁻⁹⁵⁰ UNDERFLOW_RISK), complex data,
  non-Hermitian operator refused, MPS (Neel product state, random D = 3, size limit), sparse CI, declared estimates,
  record schema negative controls, CLI.
- **E-03 generalized eigenproblems A x = λ B x, B positive definite.** `certify_ed.generalized.certify_generalized(A, B,
  eigenvalues, eigenvectors, kind='lowest' | 'subset', lambda_min_B=..., lambda_min_B_source=...)`, dense path (n ≤ 4000):
  G1 a certified lower bound β_c on λ_min(B) from the inertia of B − βI (Bunch–Kaufman LDLᴴ with its backward error; a B
  whose inertia at shift 0 is negative is refused with UNSUPPORTED_MODEL), G2 per pair |λ − μ| ≤ ‖Ax − μBx‖₂/(√β_c ‖x‖_B)
  (Theorem 1 for the similar Hermitian matrix L⁻¹AL⁻ᴴ, ‖L⁻¹‖₂ = λ_min(B)^{-1/2}; residual and xᴴBx with the standard-model
  accounting), G3 completeness of a 'lowest' claim by the inertia of A − σB (Sylvester's law for the congruence
  L(C − σI)Lᴴ; collar b/β_c for the backward error b of the factorization plus the rounding of forming A − σB) with
  λ_{k+1} ≥ σ − b/β_c; overlapping enclosures and ν ≠ k are INCONCLUSIVE with the count recorded (`missing_at_least`). A
  declared λ_min(B) (used only when the inertia is inconclusive) is the named hypothesis `declared_lambda_min_B` and makes
  every statement CERTIFIED_UNDER_HYPOTHESIS. Mathematics: `docs/proofs/E-03_generalized.md`. Verification against
  mpmath ground truth (Cholesky, L⁻¹AL⁻ᴴ, exact B⁻¹-norm residuals): 303 random + 100 adversarial cases, 0 violations;
  negative control (declared λ_min(B) ten times the true one, inertia disabled): the radii undercut the exact residual in
  40/40 pairs while the record names the hypothesis. Tests `tests/test_generalized.py` (8): random pencils against
  `scipy.linalg.eigh(A, B)` (real and complex), perturbed vectors, indefinite B refused, wrong eigenvalue, swapped pairs, a
  missing eigenvalue detected, 'subset', the declared path with a false declaration, size limit, schema.
- **C-07 first part: certified moments and sum rules.** `certify_ed.moments.certified_moments(H, O, X, s, eta, K, level)` and
  `moments_from_certificate(cert, H, O, K, members)`: M1 certified intervals for m_k = tr(P O Hᵏ O)/g, k = 0..K, on a
  CERTIFIED S4 cluster — O applied once and H k times to the stored vectors (Hᵏ is never formed), the rounding of every
  application accounted in the Theorem 1 style (entrywise γ̇_w|H||z| bounds, propagated with ‖H‖; `fp.exact_dot` for the
  quadratic form), plus the projector term (2gs + gη)‖O‖²‖H‖ᵏ from the trace-norm bound on P − XXᴴ; M2 the zeroth-moment
  sum rule m₀ = tr(PO²)/g and M3 the f-sum rule m₁ − tr(PHPO²)/g = tr(P[O,[H,O]])/(2g), each certified by a second route
  (Theorem 6 on the explicitly formed O² and [O,[H,O]] with their product rounding bounds) and reported as CERTIFIED when
  the two intervals overlap and FAILED when they are disjoint (consistency statements, not new theorems; FAILED is
  added to the record status vocabulary for them); M4 the continued-fraction (Lanczos) bounds, NOT_IMPLEMENTED — the
  open part, described in `docs/theory.md` §9.4 and the scope matrix. Mathematics: `docs/proofs/C-07_moments.md`.
  Verification: 418 random + 192 adversarial cases, 0 violations (exact rationals for the rounding term, mpmath for the
  exact projector moments); negative controls: s understated 10⁴× breaks the enclosure in 132/138 moments, a random
  orthonormal X with s = η = 0 claimed in 138/138, a wrong level interval makes M3 FAILED in 40/40. Tests
  `tests/test_moments.py` (6): 8-site ring (ground state, triplet cluster, rotated basis), the negative controls, a
  complex operator with the exact-rational rounding check, underflow and input checks, schema.
### Independent verifier (roadmap B-01; track/verifier)

- **`verifier/`: a second-language re-check of certificates.** `verifier/src/cev.c` (C11, standard library
  only, no code shared with `certify_ed`) reads a certificate and its `.arrays.npz` sidecar with its own JSON,
  SHA-256, ZIP/`.npy` (stored and deflate) and exact decimal conversion, and re-checks: the body hash under
  `certify-ed-canonical-json-1` (shortest round-trip floats reproduced by exact integer arithmetic), every
  array hash, the specification hash, the operator hash (canonical CSR, or the Hermitian part), the per-pair
  enclosure records and exported arrays (model shift included), the recorded Theorem 2 / 2' cluster arithmetic,
  the disjointness of distinct groups, the S3 count-and-ordering logic for `lowest`, `window` and `all` claims
  from the stored enclosures and the recorded inertia counts, the no-underflow hypothesis, and whether a
  CERTIFIED S2/S3 is permitted by those data. With the producer's `operator.npz` and stored vectors
  (`Options(store_eigenvectors=True)`) it recomputes every Theorem-1 radius, the Gram defect and the cross term
  as directed-rounding intervals (`fesetround`; error-free transformations for the Gram matrix) and requires the
  recorded bounds to be at least the upper ends. Exit code 0/1/2, text report, JSON summary. `verifier/build.py`
  compiles it with gcc/clang/cc (`CEV_CC`). What it cannot check (S1, S4-S8, the factorizations behind the
  counts, complex data) is listed in `verifier/README.md`.
- Validation (`verifier/validation/run_validation.py`, standard library only; `RESULTS.md`): 63 bundles (corpus
  + conformance), 8 refused by certify-ed, 55 certificates verified with exit 0; the 18 S2/S3 statuses
  certify-ed set to FAILED are all reproduced from the stored data; 80 forged certificates (20 each: unsound
  radius with resealed hashes, altered array hash, altered body hash, status forged to CERTIFIED) all caught.
- `tests/test_verifier.py` (7 tests; skipped without a C compiler): agreement on the conformance fixture, the
  three negative controls, canonical JSON vs `json.dumps`, deflate and Fortran-ordered sidecars, the `window`
  and `all` S3 paths.
  `.github/workflows/verifier.yml` builds and runs it (syntax only, not exercised here). Documentation:
  `verifier/README.md`, `docs/SCOPE_MATRIX.md` (how to read a verifier report).
### Scale track (roadmap D-01, D-02; track/scale)

Derivations in `docs/proofs/D-01_sparse-residual.md` and `docs/proofs/D-02_matrix-free.md` with verification scripts
`verify_D-01.py` (400 random + 17 adversarial cases, exact rational arithmetic, 0 violations) and `verify_D-02.py`
(182 random specs + 18 adversarial cases at 60 digits, 0 violations); decision D-59, independent re-derivation
pending (D-12). No existing bound became tighter without a proof; the 3.1 a-priori sparse bound is kept, labelled
conditional, and is no longer the default.

- **D-01 a-posteriori backward error for the sparse S3 path (known issue MS-M11).** `inertia.inertia_sparse` now
  measures β: the residual L D Lᴴ − P(A − σI)Pᵀ of the stored SuperLU factors is formed in floating point, row block by
  row block (new module `certify_ed/ldl_residual.py`, `sparse_ldl_residual_bound`; deterministic block partition,
  `threads` for the blocks), and bounded entrywise by |E_c|/(1 − u) + γ_{t+1}(|L||D||L|ᵀ); ‖E‖₂ ≤ ‖E‖_∞. Lemma 4 then
  needs no hypothesis on SuperLU's arithmetic. Method name `sparse-superlu-residual` (was `sparse-superlu-symmetric`;
  `tests/test_planner.py` adjusted); the inertia record carries `residual` (measured residual, rounding and shift
  terms, blocks, threads, seconds). The 3.1 bound (γ_{w+1}‖L‖_F‖U‖_F + …, Higham Thm 9.3) is `inertia_method=
  'sparse-apriori'`, method name `sparse-superlu-apriori`. On the Heisenberg S^z = 0 blocks the measured β is 4–50×
  smaller than the 3.1 bound (`experiments/e2_s3_reach.py`, `results/e2_s3_reach.json`: d = 924 / 3432 / 12870 S3
  CERTIFIED in 3.0 / 15.5 / 95.4 s, β = 9.0e-11 / 2.4e-9 / 1.2e-6 against 3.7e-10 / 7.2e-9 / 5.8e-6; peak 1.55 GB at
  12870 with 8 threads). Memory: `inertia()` refuses a sparse factorization whose predicted peak
  (`cost.sparse_inertia_mb`, fill model plus the new `cost.sparse_residual_mb`) exceeds `budget_mb`
  (`resource_failure`, S3 NOT_CHECKED); d = 48620 is refused at 19 GB predicted; out-of-core factorization is not
  implemented (the bound would carry over unchanged: it needs only the stored factors). Tests
  `tests/test_sparse_residual.py` (46: sandwich on random and planted-inertia sparse matrices, exact rational
  entrywise check, determinism across threads and block sizes, memory gate, adversarial zero/ill-conditioned pivots,
  eigenvalue at σ, overflowing scale; negative controls: a corrupted factor entry, a flipped pivot sign and a wrong
  permutation raise β, an omitted lowest eigenvalue is not certified).
- **D-02 matrix-free residual bounds from the spec.** New module `certify_ed/matrixfree.py`:
  `MatrixFreeOperator(spec, states)` applies the spec term by term (bit-identical to `construct.SpecOperator`; the
  full state set needs no index search) and derives from the spec the rounding count W = w_row + L + ρ + 1 (w_row =
  Σ_t Π_l c(o_l) monomial contributions per output entry — n_terms for spin-1/2 and fermions, where the 3.1 count was
  n_terms·2^L + 2L + 2 —, ρ rounded amplitudes per string), the norm bound Σ_t |c_t| Π_l ‖o_l‖₂ and the named
  amplitude hypothesis. `OperatorAdapter` takes `width = min(3.1 count, W − 2)` and `norm = min(row-sum bound,
  spec bound)`. `Options(matrix_free=True)`: a claim without an operator is certified at any dimension without a
  reference matrix; S1 is CERTIFIED with `model_shift_bound = 0` and `amplitude_hypothesis` in its evidence and
  statement text; S2 radii concern the exact spec operator; S3/S8 NOT_CHECKED (NEEDS_MATRIX). Scale
  (`experiments/d02_matrixfree_scale.py`, Heisenberg chain, one-magnon exact eigenvector as a memmap, S1–S2):
  S2 CERTIFIED at every point with the radius at rounding level and the memory under 3.2 GB: d = 2^16: S2 8 s (one matvec 3 s), radius 3.96e-14, peak 67 MB, W = 51; d = 2^20: S2 169 s (one matvec 40 s), radius 6.34e-14, peak 257 MB, W = 63; d = 2^22: S2 653 s (one matvec 210 s), radius 7.71e-14, peak 869 MB, W = 69; d = 2^24: S2 1896 s (one matvec 734 s), radius 9.21e-14, peak 3160 MB, W = 75. The time is the Python-level term-by-term application (about 60 vectorised passes per product at N = 20–24); the bound itself costs one extra pass (|H|_abs|x|) and the norm pass. Tests `tests/test_matrixfree.py` (14: bit identity, counts, norm bound, radii not wider than the 3.1
  spec path and containing the eigenvalues, end to end on a memmap vector, spin-1 hypothesis, cancellation and
  couplings 1e±150; negative controls: a wrong coefficient and a planted wrong eigenvector fail S2).

### New statements track (roadmap C-03, C-04, E-04, C-12, C-13, E-07; track/new-statements)

Every statement of this track has a derivation in `docs/proofs/<id>_<name>.md` with its verification script
`docs/proofs/verify_<id>.py` (decision D-59: derived here, machine-checked in exact rational arithmetic where the
quantity is rational and at 40-50 mpmath digits where it is not; independent re-derivation pending, D-12). No
existing bound became tighter; new bounds are combined with old ones as min(old, new) only where both are proven.

- **C-03 entanglement entropy and spectrum.** `Options.entanglement = {name: {"sites": [...], "log_base": "e" | 2,
  "max_dim_a": 64}}` adds, to every S4 cluster record, `entanglement[name]`: a certified interval for S(rho_A)
  with rho_A = tr_B(P)/g (the reduced state of the certified eigenvector for g = 1; for a cluster the normalised
  projector, the only basis-independent object), the entanglement spectrum as intervals, the computed value, the
  trace-distance bound T* = s (+ eta/(1 - eta) for g > 1) and the Fannes-Audenaert term. Mathematics
  (`docs/proofs/C-03_entanglement.md`): ||rho_A - rho_hat_A||_1 <= 2 T* from the rank-2g trace-norm bound on
  P - Qhat Qhat^H and the contractivity of the partial trace; |S(rho_A) - S(rho_hat_A)| <= T* ln(d_A - 1) + h(T*)
  (Audenaert 2007; the upper bound T* may replace T only for T* <= 1 - 1/d_A, where the function is increasing:
  outside that range the record is NOT_CHECKED with the reason, never an interval); |lambda_k(rho_A) -
  lambda_k(rho_hat_A)| <= 2 T* (Weyl). The reduced matrix of the stored vectors is formed in exact rational
  arithmetic, its spectrum enclosed by Ostrowski's and Weyl's theorems around a floating-point
  eigendecomposition with exactly computed defects, and -p ln p, h and ln evaluated on dyadic intervals
  (`ivl.py`). New module `certify_ed/entanglement.py`; one hook in the S4 loop; `scope.OUT_OF_SCOPE_QUANTITIES`
  lists the quantity as DEFAULT_SELECTION (not NOT_IMPLEMENTED) and omits it when requested. Symmetry-adapted
  claims are not lifted (UNSUPPORTED_CLAIM). Verification: 1 150 random + 20 026 adversarial cases, 0
  violations; tests `tests/test_entanglement.py` (11) against 40-digit references, planted rotations and the
  negative controls.

- **C-04 correlations for symmetry-adapted claims.** A claim with `sector_isometry` V used to leave
  `Options.correlations` NOT_CHECKED (UNSUPPORTED_CLAIM). Now `correlations.certify_correlations_lifted` builds
  the site operators in the full space and certifies tr(Pi_Q O) through the isometry: Theorem 6 in the block on
  the compressed Hermitian operator (V^H O V)_h, plus g times the compression rounding bound (standard model,
  `compress_operator`), plus the isometry term 2 g ||O|| delta (1 + sqrt(1 + iota)), delta = 1 - sqrt(1 - iota),
  iota = S1's isometry defect, where Pi_Q = Q P_s Q^H is the orthogonal projector onto the lift of the certified
  block eigenspace by the polar factor Q of V (`docs/proofs/C-04_correlation_lift.md`). Each pair record carries
  `bound` (for Pi_Q) and `bound_V` (for Pi_V = V P_s V^H, the exact identity tr(P_s V^H O V) = tr(Pi_V O)), the
  defects and `refers_to`; two-letter requests go through the Hermitian decomposition; structure factors apply
  unchanged. A full-space matrix in `Options.observables` is lifted the same way for sector claims. Without
  S1's audit the records are NOT_CHECKED (DEPENDENCY_NARROWED); when the audit failed they are INCONCLUSIVE.
  The lift does not claim that range(Pi_Q) is an H-eigenspace (that rests on the invariance defect, recorded)
  nor that other sectors are absent from the level. Verification: 240 random + 14 adversarial cases, 0
  violations; tests `tests/test_correlation_lift.py` (7) against full-space values on the 8-site ring (k = 0 and
  parity sectors, S^z S^z and S+ S-, S(q)), with a planted 0.1 % stretch (INCONCLUSIVE), S1 skipped
  (NOT_CHECKED) and a planted iota = 0.05 where only the isometry term makes the interval contain tr(Pi_Q O).

- **E-04 certified parameter intervals.** `certify_ed.sweep.certified_sweep(spec_fn, couplings, k, ...)` certifies
  the k lowest eigenpairs at every grid coupling and assembles eigenvalue tubes between them: with H1 the
  derivative spec (declared, or inferred from the coefficients at the first two couplings) and B >= ||H1||_2 (the
  smaller of the row-sum bound of the built H1 plus the builder shift and the triangle bound over the terms, both
  rounded up), Weyl's inequality per sorted index gives |lambda_j(F_k(c)) - lambda_j(H(c_k))| <= B |c - c_k| for the
  affine interpolant F_k(c) = H(c_k) + (c - c_k) H1 of each segment, so every S2 enclosure widens to a tube and the
  rank certified by S3 is preserved (equivalently: the count below a shifting threshold); the neighbouring
  certificate's tube, shifted by the segment's affinity defect (exactly zero when the coefficients are affine in
  binary64, computed in rationals), is intersected with it (`docs/proofs/E-04_parameter_intervals.md`). `tube_at`,
  `next_level_lower_bound_at`, U(1) blocks (`states_fn`, zero-leak check for H1) and symmetry sectors (`sector_fn`:
  tubes for the stored block family with ranks in the block; the lift to the full operator is certified at the grid
  points only, recorded) are supported. `certified_crossing_interval(scan_a, level_a, scan_b, level_b)` returns the
  coupling runs where two tubes are certified apart ('<' / '>') and the crossing intervals between them, using the
  2B-Lipschitz bound on the margin between sample points so that no coupling is missed. CLI `certify-ed sweep
  --model ... --param ... --values ...`. Verification: 1 049 random + 107 adversarial cases, 0 violations; the tubes
  contain dense-diagonalisation eigenvalues at 100 % of random intermediate couplings; negative controls: a wrong
  B (B/20) is caught at every sampled coupling (violation or empty intersection), a wrong declared H1 is flagged by
  the affinity defect. Tests `tests/test_sweep.py` (7), including the k = 0 / k = pi ground-state crossing of the
  8-site J1-J2 chain bracketed at the Majumdar-Ghosh point J2 = 1/2.

- **E-07 Davis-Kahan alternative for S4.** `davis_kahan.sin_theta_davis_kahan`: with the Ritz matrix H' = Qhat^H A Qhat,
  ||A Qhat - Qhat H'||_F <= ||R||_F / sqrt(1 - eta) and ||H' - Lambda|| <= w' = ||X^H R||/(1 - eta) + delta spread /
  sqrt(1 - eta), the Frobenius form of the sin(Theta) theorem (proved in `docs/proofs/E-07_davis_kahan.md`) gives
  ||Qhat Qhat^H - P||_2 <= s_DK = ||R||_F / (sqrt(1 - eta)(dist - w')), dist the certified distance of the cluster's
  claimed values to every other eigenvalue (S3's window). `certify_eigenspace` now takes both proven bounds and
  uses s = min(s_6, s_DK); the cluster record carries `sin_theta_bounds` = {theorem6, davis_kahan, used, ...}.
  The (||A|| + ||Lambda||) delta term of Theorem 6's rho and its 2.5 sigma model-shift allowance do not enter s_DK, so
  s_DK is smaller in every tested case (2.4x on the 8-site ring; 100/100 random cases in the verification). A cluster
  with s_6 >= 1 but s_DK < 1 is now CERTIFIED at projector level (status change by a proven bound; D-12 pending).
  `enclosure._cluster_bound` exports its ingredients (`R_fro`, `XR`, `delta`, `spread`) in its result dict (additive).
  Negative control: an overstated dist (an eigenvalue inside the claimed gap) undercuts the exact sin(theta) in 20/20
  planted cases, which is why dist comes from S3's certified window.
- **C-12 approximate-symmetry labels.** `Options.approximate_symmetries = {name: (S, lattice[, allowed_values])}`
  (S a matrix or a diagonal in the claim space) adds `quantum_numbers[name]` with `approximate_symmetry: true` to
  every S4 cluster: the commutator bound c >= ||[H, S]||_2 is computed from the stored reference matrix
  (`davis_kahan.commutator_bound`, infinity norm of the anti-Hermitian commutator plus the standard-model rounding)
  and recorded as the hypothesis; every sorted eigenvalue of X^H S X then has an eigenvalue of S within
  D = (2 s + 2 s^2 + eta) ||S|| + (c + ||S|| w/2) / gamma_0 + rounding (w the width of the cluster's level enclosure,
  gamma_0 its midpoint's distance to the rest), and the labels snap to the lattice / allowed values when D is below
  half their spacing (`docs/proofs/E-07_davis_kahan.md`, Proposition 2; the tight case A = diag(0, gamma),
  S = c' sigma_x attains the bound). Without a stored reference matrix the record is NOT-CHECKED (NEEDS_MATRIX).
- **C-13 fidelities.** `davis_kahan.certified_fidelity(X1, s1, eta1, X2, s2, eta2)` and
  `fidelity_from_certificates(cert_a, cert_b, members_a, members_b)` (stored eigenvectors and CERTIFIED S4 clusters
  needed): tr(P_1 P_2) = |<psi_1|psi_2>|^2 for g = 1 (the mean subspace overlap tr(P_1 P_2)/g for g > 1) with the bound
  g (s_1 + eta_1) + g (1 + eta_1)(s_2 + eta_2) + rounding of ||X_1^H X_2||_F^2 (Proposition 3). Typical use: the overlap of
  ground states at two couplings (fidelity susceptibility inputs), two sizes, or two sectors in one basis.
  Verification of the three statements: 529 random + 24 adversarial cases, 0 violations; tests
  `tests/test_davis_kahan.py` (7).
### Figures track (track/figures)

- **Figure set for the manuscript, the report and the docs site.** `experiments/figures/` holds one script per
  figure (listed in `provenance.NON_COMPUTATIONAL`: they read records and documents and draw, none computes a
  bound) and writes PDF + PNG + `<name>.numbers.json` into `docs/figures/`. Concept figures (no data):
  `fig_certificate_anatomy` (blocks and statement dependencies), `fig_enclosure_geometry` (Theorems 1–3,
  Lemma 4, Corollary 5 on the real line), `fig_inertia_completeness` (counting-function sandwich, vectorless
  window count, refusals), `fig_rounding_accounting` (the Theorem 1 accounting of theory.md §2 as a flow).
  Evidence figures from the records of `run_full_20261022` (and `run_full_20261021` for the second stack):
  `fig_failure_matrix` (E1), `fig_cost_memory` (E2, two stacks), `fig_two_stack` (compare CSV, 0 MISMATCH),
  `fig_mutation` (E6 with `classification.json`; the dev/3.2 16-mutant sample from RESULT_integration_3.2.md),
  `fig_corpus_detection` (corpus report), `fig_scope_vs_survey` (survey percentages with Wilson intervals
  against the scope-matrix row status), `fig_roadmap_progress` (78 items by wave and theme; the roadmap CSV
  snapshot with a `wave` column is `experiments/figures/data/`). Applications: `fig_crown_sectors` (E9),
  `fig_aklt_eta` (E10). `docs/figures/INDEX.md` is rendered by `experiments/figures/make_index.py` from the
  numbers files (every number in a caption comes from the data file the entry names);
  `docs/figures/MANUSCRIPT_PLACEMENT.md` proposes the placement in manuscript v4 and the report with
  `\caption` scaffolds naming the existing `make_numbers` macros and the macros still needed. mkdocs nav gains
  a Figures section. Tests: `tests/test_figures.py` runs every script (skipped, not passed, when the record
  files are absent; a negative control checks the data-absent exit code) and checks INDEX.md is in sync.
  Deviations recorded in the captions: the E1 record stores per-statement statuses for the correct result only
  (the statement column is derived from the diagnosis text); the E9 landscape is recorded at the re-optimised
  couplings, not the printed ones, and the named sectors carry no certified interval.
### Backlog proofs (D-59; track/backlog-proofs)

Six items of the UNVERIFIED backlog derived in `docs/proofs/` (one document per statement in the D-59 format:
statement, proof, where the code implements it, computational verification, analytic cross-check, status line) with
verification scripts `docs/proofs/verify_<id>.py` and their recorded outputs in `docs/proofs/runs/`. Every status line
reads "Derived on 2026-10-30; machine-checked (...); independent re-derivation: pending (Phase 2); Sarang's
check (D-12): pending" — nothing is called verified.

- **Theorem 2 with Kahan's constant** (`thm2_polar-factor.md`). The polar-factor lemma (Q̂ = X(XᴴX)^{−1/2} is an
  isometry, ‖X − Q̂‖ ≤ δ, ‖AQ̂ − Q̂Λ‖ ≤ ρ = ‖R‖ + (‖A‖ + ‖Λ‖)δ) and Kahan's inclusion theorem for an *arbitrary*
  Hermitian block (proof: Courant–Fischer interval count plus Hall's theorem) give the cluster radius ρ. The code used
  ε = (w + √(w² + 4ρ²))/2 ≥ ρ (the Weyl-perturbation proof); `enclosure._cluster_bound` now returns min(ρ, ε*), both
  proven, and `bound` carries `rho` (and `eps` = ρ for the schema). `certify._subspace_shift` and
  `sectors.decomposition_shift` return ρ instead of (1 + √5)/2 ρ. Bound change: cluster radii shrink by up to the
  factor 1.618 where ρ was the smaller bound (tests/test_whole_spectrum.py compares them within that bracket; the
  Theorem 1 pipeline is bit-identical to the frozen reference).
- **Theorem 2′** (`thm2prime_eps-star.md`): derived as stated (Kahan for the Rayleigh block of Q̂, Weyl for
  Q̂ᴴAQ̂ − Λ with the commutator identity [M, Λ] = [M − I, Λ − cI]); `_cluster_bound` evaluates every term with
  explicit rounding counts (≤ 6 per `up`) and the INT-05 additive terms.
- **Corollary 5** (`cor5_pairing.md`): the pairing of the sorted claimed values with λ₁ … λ_k is proved through the
  disjoint union intervals of the enclosure groups and a sorted-pairing lemma for a uniform radius (it fails for
  non-uniform radii, hence the group structure); the model shift enters by Weyl. **Theorem 8** (`thm8_rho.md`): the
  sector assembly with radius ρ (Corollary 5 per sector, the K lowest of B, Weyl for the unitary polar factor of W,
  Weyl again for the builder shift). `compose.py` and the sector path of `certify()` symmetrise the built reference
  matrix (`construct.hermitian_part`; a build with irrational local amplitudes can differ from its adjoint in the
  last bit), and `D` is formed with `norm2_upper` instead of `up(sqrt(sum of squares))`.
- **Appendix A model shift** (`appA_model-shift.md`): the builder error (which operations round, Lemma A1), the
  symmetrisation (Lemma A2), ‖E‖₂ ≤ √(‖E‖₁‖E‖_∞) ≤ max(…) (Lemma A3), Δ = max(‖D‖₁, ‖D‖_∞) + Δ_builder (Theorem A4) and
  the Weyl transfer of S2/S3 (Theorem A5). `_builder_shift` divides by (1 − γ_W) where it multiplied by (1 + γ_W)
  (the latter is sufficient only for Wu ≲ 10⁻⁸). `OperatorAdapter.width` for a spec operator is m + 2L_max + 2 (was
  m + L_max + 2, short by L_max − 4 roundings for strings of five or more letters). Its verification script was
  written but not executed at the time (it ran on 2026-11-03); the document records the later run.
- **Theorem 1 accounting** (`thm1_fp-accounting.md`, `appendixA_scaffold.tex`): the INT-04 list as a proof with the
  scalar lemmas behind every factor ((1 − γ₃)(1 + 4u) ≥ 1; the norm guards give a 3u slack; the |A||x| and E guards),
  hypotheses n, w ≤ 2²⁶, and a statement-level LaTeX scaffold for the manuscript's Appendix A.
- **INT-05 closed** (`int05_underflow.md`). Model fl(z) = z(1 + δ) + η, |η| ≤ 2⁻¹⁰⁷⁵, η = 0 for ±, derived from the
  binary64 format. `fp.norm2_upper`/`norm2_lower` carry `norm_underflow_term(N)` ≥ √(N u_min)√((1 + γ_N)/(1 − γ_N));
  `enclosure.residuals` adds `residual_additive_term(n, w, cplx)` ≥ √n c_w u_min to the residual bound and 2 ULP_MIN
  to the radius; `fp.exact_dot` leaves products below 2⁻⁹⁶⁷ out of Dekker's TwoProduct (exact above that threshold
  for normal factors; a subnormal factor is rescaled by 2^±60) and adds n_tiny·2⁻⁹⁶⁶ to its error bound;
  `gram_additive_term` and `+ k ULP_MIN` guard the products of `_cluster_bound`, `compose`, `decomposition_shift`,
  `_subspace_shift` and `kato_temple`. Radii never shrink (Theorem U6; difference ≤ D) and are bit-identical for
  every radius above ≈ 10⁻¹⁴⁵. The UNDERFLOW_RISK scan covers the stored inputs and the model shift only; the
  post-enclosure scan of radii and residual bounds is removed (`test_radius_forced_tiny_by_exact_eigenpair_of_scaled_operator`
  is now CERTIFIED with radii of order 10⁻²⁷⁴ that enclose the exact eigenvalues).
- **Mutation survivors** (RESULT_integration_3.2.md): `sectors.py:240` — a planted label defect two ulps below the
  decision threshold (leak within the rounding allowance rnd) is not certified (`test_label_audit_defect_within_rounding_allowance_of_the_threshold`);
  `certify.py` Kato–Temple `pos > 0` — the second-lowest pair's isolation interval starts at the lowest
  enclosure's upper end; with −∞ the Rayleigh quotient of a ground-state-contaminated vector would be an unsound
  upper end (`test_kato_temple_second_lowest_pair_uses_its_lower_neighbour_as_isolation_end`); `checker.py:261` —
  `_float_vector_to_int` reconstructs the vector exactly (the mutant 2⁵⁴ doubles it; `radius_exact` is scale
  invariant, so only a reconstruction test sees it). The 15 E6 survivors of the 3.1.0 run were not examined (the
  worksheet is not in the clone).
- Tests: `tests/test_backlog_proofs.py` (25); `tests/test_underflow_check.py` and `tests/test_whole_spectrum.py` adjusted
  to the INT-05 and Theorem 2 changes. Computational source changes (enclosure.py, fp.py, certify.py, compose.py,
  sectors.py, construct.py): records are not comparable by `source_hash` with 3.2.0.dev0 before this track.
### Props-proofs track (D-59 backlog: Props 14-16, Lemma 17; roadmap C-06, C-16; track/props-proofs)

- **Derivations (D-59).** `docs/proofs/` holds one derivation document per statement with a verification script
  in exact rational arithmetic or mpmath at 200 digits: `L17_dyadic_exp_ln.md` (dyadic interval arithmetic,
  exp and ln by truncated series with proved remainders), `P16_thermo_intervals.md` (S7), `P14_degeneracy_bracketing.md`
  (S8), `P15_summed_bounds.md` (S4 combinations), `C06_truncated_thermodynamics.md` (Proposition 16'),
  `C16_exact_bracket.md`. Each document has the six sections of D-59 and ends with the status line "Derived on
  2026-10-30; machine-checked (...); independent re-derivation: pending (Phase 2); Sarang's check (D-12):
  pending". `tests/test_proofs_props.py` runs every script at reduced size and pins the code facts the
  proofs use. The statement strings keep the word UNVERIFIED in the D-12 sense (independent re-derivation
  pending) and name the derivation document.
- **Corrections found by the derivations (both make a bound looser, never tighter).** `ivl.py`: the atanh
  remainder constant is 8/7 for arguments up to 0.35 (the rounded upper argument can exceed 1/3 by one grid
  unit; the 3.1 constant 9/8 was stated for u <= 1/3), with a runtime range check; `exp_interval` encloses
  arguments below -1000 by [0, 2^-192] and refuses arguments above 2^16 (a beta*e of 2^190 made the halving loop
  attempt 2^190 squarings). `correlations.combine_certified`: the moduli |a_k|, |v_k| are bounded with an IEEE
  sqrt (`modulus_upper`) instead of a libm hypot and the rounding term is formed with directed rounding; the
  correlation record names the stored-operator hypothesis (D2) and the structure-factor record the
  floating-point-phase hypothesis (D1). `degeneracy.py`: the S8 statement names the open interval.
- **C-06 truncated-spectrum thermodynamics.** `thermo.thermodynamics_truncated`: for a 'lowest' claim with S3
  CERTIFIED (lower bound L on lambda_{k+1}) and the dimension n, the omitted weight is bounded by
  (n - k) exp(-beta L) and the omitted first and second moments by the envelopes of e exp(-beta e) and
  e^2 exp(-beta e) over [L, M] (M the operator norm bound) or [L, inf); two-sided intervals for Z, F, U, C,
  informative when T << L - E_0. S7 is CERTIFIED for such claims with evidence `tail_bound` (schema 2.1 declares
  `tail_bound` and `claimed_count`); a 'lowest' claim with S3 CERTIFIED and no temperatures gets
  NEEDS_TEMPERATURES. `tests/test_thermo_truncated.py` checks against full spectra of chains with negative
  controls (no S3, planted wrong L, dimension too small).
- **C-16 exact bracket.** `certify_ed/exact_degeneracy.py`: the characteristic polynomial of the exact declared
  model (or of a symmetry-sector block), its squarefree factorization and Sturm sequences give, in exact
  arithmetic, the number of eigenvalues in a rational bracket with their multiplicities: "exactly g in [a, b],
  all equal" or "not all equal". With `Options.exact_recheck` every S8 cluster record carries `exact_bracket`;
  a contradicted count makes S8 FAILED. Dimension cap 600 (charpoly cost). `tests/test_exact_degeneracy.py`:
  Heisenberg singlet and triplet exactly degenerate; a field of 2^-30 gives a cluster of three that is certified
  as "not all equal" (negative control); sector counts add up to the k = 0 block.

### Statements track (roadmap C-01, C-11, C-02, C-05, C-09, C-10; track/statements)

- **C-01 gap record.** `body.gaps` (`certify_ed/gaps.py`): for a claim whose S2 and S3 are both CERTIFIED, the
  S2 enclosures (radii including the model shift) are merged into levels (maximal chains of overlapping
  intervals), each holding exactly its count of eigenvalues (Corollary 5 for 'lowest', the window counts for
  'window', count = dimension for 'all', then the pigeonhole step of theory §6), and every difference of
  consecutive levels gets an outward-rounded interval. For 'lowest' claims the gap above the highest claimed
  level has S3's `gap_lower_bound` as lower end and no upper end (the next eigenvalue is not claimed); it is
  repeated as `S3.evidence.gap_interval`. To bound λ_{k+1} − λ_k on both sides, claim k + 1 pairs: the upper
  end is then μ_{k+1} + r_{k+1} − (μ_k − r_k) (Theorem 1). No new statement id (the scope matrix calls this a
  presentation task); the schema has `$defs/gaps_record`. Negative controls: a planted wrong (k+1)-th
  eigenvalue gives S2 FAILED and no record; without S3 there is no record (`tests/test_gaps_crossings.py`).
- **C-11 certified crossings.** `certify_ed.crossings.certified_crossing(cert_a, cert_b, level=0)` and
  `certify-ed crossing A.json B.json [--level L] [--json out]`: the rank-`level` eigenvalue intervals of two
  certificates are compared; relation `<`, `>` or `not separated`, the margin (rounded down), both intervals,
  both certificate hashes and spec hashes, and the caveat when a certificate has no S3 CERTIFIED (then the
  interval is the S2 enclosure of the claimed value at that sorted position and the statement says so). A
  certificate without S2 CERTIFIED is refused (`ValueError`). Pure interval comparison of certified data.
- **C-02 vectorless window count.** An eigenvalue-only claim with `kind='window'` used to leave S3 NOT_CHECKED
  (NEEDS_EIGENVECTORS). Now `_certify_window_vectorless` certifies the number of eigenvalues in (a, b) from
  inertia counts alone: Lemma 4 at the edge, plus two counts at e ± δ whose agreement makes the edge collar
  eigenvalue-free through the count inequality of Proposition 14 (docs/theory.md §3, "Vectorless window
  count"). S3 is CERTIFIED when the count equals the number of claimed values, FAILED otherwise
  (`missing_at_least` / `spurious_at_least`), INCONCLUSIVE when an edge is within the backward error of an
  eigenvalue (the summary says "window edge ... of an eigenvalue"; `next_action` says to move the edge).
  Evidence: `vectorless: true`, `count_in_window`, `edges`, `count_statement`, `pairing`. No claimed value is
  paired with an eigenvalue: S2, S4, S8 stay NOT_CHECKED and the summary says so. Six factorizations per
  window. Tests: `tests/test_vectorless_window.py` (count matches the dense spectrum at four windows, planted
  wrong counts FAILED both ways, edge on an eigenvalue INCONCLUSIVE, random-window negative control, gates).
- **C-05 Hermitian decomposition.** `Options.observables` and `Options.correlations` accept non-Hermitian
  operators: `correlations.certify_observable_general` splits O = H + iK (H = (O + O^H)/2, K = (O - O^H)/(2i)),
  certifies tr(P H) and tr(P K) by Theorem 6 and records the recombination tr(P O) = tr(P H) + i tr(P K) with
  bound b_H + b_K (Proposition 15); the record names both parts (`parts`, `definition`, `recombine`,
  `value` = [re, im]). The parts are checked to be formed exactly in floating point (TwoSum); otherwise the
  record is INCONCLUSIVE. Correlation requests take a two-letter string (`{"letter": "+-", ...}` for
  S+_i S-_j, built as one two-site term from the spec; C_ji = conj(C_ij) in the structure factor). A
  non-Hermitian observable used to reach `certify_observable` unchecked; `certify_observables_batch` used to
  raise. Tests: `tests/test_hermitian_decomposition.py` against the exact N = 4 ring values (-1/3, 1/6, 1/2;
  S(pi) = 4/3), with a rounded-parts negative control.
- **C-09 level statistics.** `certify_ed.levelstats.level_statistics(cert, unfolding='none'|degree, bins, bin_range)`
  and `certify-ed levelstats CERT.json [--unfold poly:D]`: from a kind-'all' certificate with S2 and S3
  CERTIFIED, the levels of `gaps.merge_enclosures` carry ranks, and interval arithmetic (`ivl.py`) gives the
  spacings s_n, the r-ratios r_n = min(s_n, s_{n+1}) / max(s_n, s_{n+1}) (undefined when the larger spacing
  may vanish, as inside a multiplet), the mean r as an interval, and a spacing histogram in units of the mean
  spacing with per-bin at-least / at-most counts. The unfolding is a declared parameter: none, or a polynomial
  fitted to the staircase in floating point, evaluated on the intervals by interval Horner, recorded with its
  coefficients and marked "declared, not certified"; the unfolded spacings are clipped to >= 0 only when the
  derivative of the polynomial is positive on the hull of the spectrum (interval check). A certificate
  without a counted spectrum is refused (`LevelStatisticsError`, CLI exit 2 with a message). The scope block's
  "level statistics" row keeps NOT_IMPLEMENTED (no certificate statement) with the detail naming the tool.
- **C-10 extrapolation report.** `certify_ed.extrapolation.extrapolation_report(certs, model="1/N"|"1/N^2"|callable,
  sizes=None, per_site=False, level=0)` and `certify-ed extrapolate C1.json C2.json ... [--model] [--per-site]`:
  Markdown and JSON listing the per-size certified intervals by certificate hash (through
  `crossings.level_interval`, with the caveat when S3 is not CERTIFIED), a numpy least-squares fit of the
  declared model to the midpoints, and the fitted limit with the sentence that it is NOT certified and
  depends on the declared model. The extrapolated record has no status field and its report section contains
  no status word (test). `certify_ed/extrapolation.py` is in `provenance.NON_COMPUTATIONAL`; `gaps.py`,
  `crossings.py` and `levelstats.py` are not (their intervals are claimed-certified numbers).
- New public names: `certified_crossing`, `level_statistics`, `extrapolation_report` (docs/api.md regenerated).
  Tests: `tests/test_levelstats_extrapolation.py`.
### Whole spectrum, interior windows, streaming vectors, planner, operator text (roadmap C-17, C-14, A-06, D-08, C-15; track/whole-spectrum)
- C-17 whole-spectrum path. `quick(H, w, V, spec, kind="all")` and `certify-ed certify --kind all` use the
  `whole-spectrum` preset unless a preset, `--only` or `--skip` is given (recorded in the scope block as any
  preset); `temperatures=[...]` adds S7. The evaluation of the S2 bounds was reorganised without changing a
  bound: `enclosure.residuals` works in column blocks (bit-identical for sparse and spec operators; a dense
  operator keeps one `gemm` call because OpenBLAS `gemm` is not invariant under column blocking), the rounding
  bound `E` is reduced to its column norms and not stored, the dense `|A|` is formed transiently, the exact
  Gram inner products of a cluster are cached across merges, the Kato-Temple products `H x`, `|H||x|` are
  formed for a block of isolated pairs at once (for a sparse operator the intervals are bit-identical to the
  per-pair ones; for a dense operator they differ in the last bits because `gemm` columns and `gemv` are
  different floating-point evaluations of the same bound), and the S4 per-cluster Python loops over all other
  pairs became array operations. `fp.exact_sum` (cascaded error-free summation, Ogita-Rump-Oishi SumK with
  Knuth's TwoSum) returns `math.fsum`'s value and falls back to it whenever a rounding boundary is within the
  slack; `exact_dot` uses it for long vectors. Timings and peak memory, whole-spectrum preset with two
  temperatures, Heisenberg chain Sz = 0 blocks, dense operator unless noted (8 cores, OpenBLAS; before -> after):
  the 924 block takes 3-4 s either way (the git provenance call dominates);
  dimension 3432 (dense operator): total 34 s -> 22 s, S2 18 s -> 14 s, peak RSS 0.9 GB -> 0.7 GB (radii sha 7b132274 = 7b132274)
  dimension 12870 (sparse operator): total 568 s -> 398 s, S2 536 s -> 366 s, peak RSS 8.7 GB -> 2.9 GB (radii sha def5ba16 = def5ba16)
  dimension 12870 (dense operator): total 798 s -> 635 s, S2 657 s -> 585 s, peak RSS 9.8 GB -> 8.5 GB (radii sha 01b8df55 = 01b8df55)
  (the 12870 sparse runs overlapped with the test suite; the dense ones ran alone). The dense 12870 run of dev/3.2
  needed 10.1 GB on a 16 GB machine and paged; the remaining S2 time is two n^2 k gemms (about 4 TFlop each at
  40 GFlop/s) plus the exact Gram inner products of the 6400 clusters.
  The radii are bit-identical before and after on every fixture (`tests/test_whole_spectrum.py` against the
  frozen `tests/_enclosure_reference.py` and against the recorded radii in `tests/fixtures/`).
- C-14 interior windows everywhere. `Claim` validates `kind` and `window` (`certify.parse_window`: a pair
  a < b of finite numbers, from a tuple, a list or 'a,b' / 'a b'); the same rule applies in
  `claim_from_arrays/npz/hdf5/file/bundle`, in the bundle's `meta.json` and on the command line, where
  `--window A B` (or `--window=A,B`) overrides the bundle. The certificate's `claim.window` is a list.
  Cookbook: `docs/cookbook/shift_invert_window.md` (`eigsh(sigma=..., which="LM")`, executed output).
- A-06 streaming vectors. `claim.eigenvectors` may be a numpy memmap or an h5py dataset: the residuals, the
  Gram matrices and the cluster/Kato-Temple columns are read in blocks of `Options(block_mb=...)` (default
  `budget_mb`, else 512 MB); the certificate is identical to the in-memory one (memmap and HDF5, C and F
  layouts, tested). Limits: a dense operator reads the vectors whole (no restriction: it is larger than the
  vectors); S3 by inertia for `lowest`/`window` claims still factorizes the stored matrix in memory
  (`docs/cookbook/streaming_vectors.md`). `array_sha256` and the underflow scan work in row chunks.
- D-08 planner. `cost.plan_certification` / `plan_for_claim` predict seconds and peak memory per statement from
  n, nnz and k (dense LDL^T workspace 8.5 n^2 entries; sparse LU from a fitted fill model; residual arrays
  counted one by one; rates measured on this machine, `cost.RATES`, `experiments/planner_calibration.py`);
  `Options(plan=True)` / `--plan` print and record it (`body["plan"]`, schema re-rendered); `certify-ed plan`
  prints it without running. `inertia_method="auto"` keeps the 3.1 rule and additionally sends a sparse matrix
  whose dense workspace would exceed `budget_mb` (or the available memory) to SuperLU
  (`cost.recommend_inertia_method`); the S3/S8 memory gate estimates the path that will be taken (3.1 estimated
  the dense path only, so a budget below the dense workspace made S3 NOT_CHECKED even when SuperLU fitted).
  `tests/test_planner.py`: predicted memory within a factor 2 of the measured peak (dense LDL^T at 3432, SuperLU
  at 3432 and 12870, the recorded whole-spectrum runs); statuses of `auto` equal those of the explicit method
  on the fixtures; `plan=True` changes nothing in the certificate. Advisory throughout: nothing here changes a
  status.
- C-15 operator text. `certify_ed.operators.parse_operator`: Pauli strings ("XIZY", "X0 Z2"), letter_site
  shorthand ("Sz_0 Sz_3", "S+_0 S-_3", "n_0 n_1"), linear combinations ("0.5 S+_0 S-_1 + 0.5 S-_0 S+_1"),
  dictionaries and QuSpin-style operator lists become the sparse operators `Options.observables` certifies;
  `Options.correlations` accepts "Sz_0 Sz_3" for `{"letter": "z", "sites": [0, 3]}`. Non-Hermitian results
  ("S+_0 S-_3" alone) are refused with the Theorem-6 message (the C-05 Hermitian split is not in this branch).
  Tests against Kronecker-built matrices on 4 sites.

### Usability (roadmap A-01, A-02, A-09, A-04, A-05; track/core-api)
- `certify_ed.quick(H, w, V=None, spec=None, kind="lowest", **options)`: builds the Claim and Options and calls
  `certify()` (no check of its own). `Certificate.summary()` is now one sentence; the former multi-line text is
  `Certificate.report()`; `_repr_html_` / `_repr_markdown_` render a statement table in Jupyter.
- `Certificate.methods_paragraph(style="plain"|"latex")` and `certify-ed statement CERT.json` (`certify_ed/report.py`,
  outside the fingerprint): a methods-section paragraph whose every number is a certificate field, rounded in the safe
  direction (radii up, gap bounds down), with hypotheses, run-stack caveat, body hash and a BibTeX entry (concept DOI;
  version DOI placeholder).
- `evidence["next_action"]` on every INCONCLUSIVE and NOT_CHECKED statement (`certify_ed/diagnostics.py`).
- New reason code `MISSING_DEPENDENCY`: without python-flint, S6 is NOT_CHECKED instead of an import error; the QuSpin
  importer names the extra to install. `certify_ed.apps` and the exact checker itself still need python-flint.
- `Options(budget_seconds="auto")` / `--budget auto`: a default budget from a cost model fitted to seven E2 numbers of the
  3.1.0 evidence run (`certify_ed/cost.py`; advisory, never changes a status); `Options(progress=True)` / `--progress`.

### Producers (roadmap F-01, A-07, F-02, F-05; track/producers)
- F-01 `certify_ed.integrations.quspin.certify_hamiltonian(H, w, V, basis=None, static=None, spec=None, kind="lowest",
  **options)`: one call from a QuSpin `hamiltonian` and the output of `H.eigsh` / `H.eigh` to a Certificate. The
  basis and the operator-string list are taken from the object; eigenvalues are sorted for `lowest` / `window`
  claims; the Claim and ModelSpec come from `claim_from_quspin`, so a symmetry block (kblock, pblock, ...) keeps
  the S1 sector audit through `basis.get_proj`. Time-dependent Hamiltonians are refused. `spec=` certifies
  against an independently written model. Docs: `docs/integrations/quspin.md`; a draft upstream pull-request
  text proposing `quspin.tools.certify` is `integrations/quspin_PR.md` (text only). Tests:
  `tests/test_integrations_quspin.py` (full, U(1), kblock and kblock+pblock bases give the statuses of the direct
  route; unsorted eigsh output; spec override with a wrong coupling -> S1 FAILED; negative controls: a planted
  eigenvalue and a swapped eigenvector are not certified).
- A-07 producer record hook `certify_ed.record(spec, path, kind=..., window=..., fmt=...)`: `with record(...) as
  rec: ...; rec.capture(w, V, H)` (or the attributes `rec.eigenvalues`, `rec.eigenvectors`, `rec.operator`,
  `rec.basis`) writes a producer bundle (schema 1.0) on exit with `meta.environment` (Python, numpy, scipy,
  certify-ed versions, platform) and `meta.timing` (UTC start/end, wall and process seconds); the decorator
  `certify_ed.recorded(spec, path)` wraps a function returning `(w, V)` or `(w, V, H)`. Nothing is written when
  the block raises; exiting without eigenvalues raises. The bundle schema (`certify_ed/schema.py`,
  `schema/producer-bundle-1.0.schema.json`) documents the two new optional fields. Module `certify_ed/recorder.py`
  (NON_COMPUTATIONAL). Tests: `tests/test_recorder.py` (bundle passes `check_bundle` and the CLI `conform` and
  `certify --from`; statuses equal the direct Claim; decorator; U(1) basis; window kind and csv format; meta
  validates with jsonschema; negative controls: a planted eigenvalue and a planted operator entry written through
  the hook are not certified).
- F-02 file importers for other ED codes (`certify_ed/io/hphi.py`, `diagham.py`, `spinpack.py`, `alps.py`;
  `claim_from_hphi`, `claim_from_diagham`, `claim_from_spinpack`, `claim_from_alps`; docs/integrations/ed_codes.md).
  Layout sources: HPhi `energy.dat` / `Eigenvalue.dat` / binary `eigenvec` (manual 3.5: int iterations, unsigned long
  local_size, complex double x (local_size + 1), first component unused; the 4-byte-long variant is detected from the
  file size); DiagHam binary real vectors (wiki: int dimension + doubles) with complex vectors ASSUMED Re/Im
  interleaved, spectrum text files (quantum-number columns, energy last: observed convention); SPINPACK: ASSUMED
  text layouts (`table`, `keyvalue`), recorded as `layout_status` in the claim's producer record, no vectors; ALPS
  `/spectrum/sectors/<n>/energies`, `quantumnumbers`, and the `SAVE_EIGENVECTORS` eigenvector and basis tables
  (reordered into the spec encoding when a spec is given). Every reader checks header against file size and column
  counts and raises `FormatError`. The basis order of HPhi/DiagHam/SPINPACK relative to a ModelSpec is not
  established: the caller passes `operator=` and `states=`. Fixture generators: `tests/fixtures/ed_codes.py`.
  Tests: `tests/test_io_ed_codes.py` (22: layouts, truncation and header checks, round trips through certify()
  on a 6-site chain with S1-S3 CERTIFIED, MPI rank concatenation, negative controls: planted energy and swapped
  vector in the producer's files are not certified).
- F-05 `ModelSpec.from_pauli_strings({"XXI": 0.5, ...})`, `ModelSpec.from_openfermion(QubitOperator)`,
  `ModelSpec.from_qiskit(SparsePauliOp)` (`certify_ed/integrations/pauli.py`, docs/integrations/pauli.md): spin-1/2
  Pauli-convention specs with character j on site j, basis index = big-endian bit string (the ordering of
  `get_sparse_operator` and `SparsePauliOp.to_matrix()`; Qiskit's little-endian labels give site = n-1-qubit,
  recorded in `parameters`), real coefficients required, identity term kept. The packages are read through their
  object interfaces (`.terms`; `.to_list()`, `.num_qubits`) and never imported. Tests: `tests/test_pauli_specs.py`
  (15: TFIM from strings equals `tfim_chain` entry by entry, a 2-qubit H2-like operator certifies with kind='all'
  against numpy, complex odd-Y operator, OpenFermion/Qiskit-like objects, JSON round trip; negative controls:
  a producer matrix with one coefficient off by 1e-3 -> S1 FAILED, planted eigenvalue not certified, wrong
  endianness -> S1 FAILED).
- `schema/certificate-2.1.schema.json` re-rendered: the file on dev/3.2 lacked the reason codes
  `MISSING_DEPENDENCY` and `UNDERFLOW_RISK` that `scope.REASON_CODES` already carried (the Wave 0 merge did not
  re-render).

### INT-01: the no-underflow hypothesis is enforced (E-06; design decision D-57, conservative option)
- The standard model behind every floating-point bound assumes no underflow: nonzero operands, radii and
  residual bounds of magnitude at least 2^-900 (`fp.UNDERFLOW_THRESHOLD`). 3.1.0 stated this and probed
  flush-to-zero, but never looked at the input. `certify()` now scans, before S2, the claimed eigenvalues,
  the eigenvector entries, the operator's stored entries (sparse data array; for a spec or matrix-free
  operator the norm bound and one matvec on a seeded random probe) and the model shift, and after the
  enclosure the radii, existence radii, residual bounds and residual norms. Exact zeros are fine.
- Any finding makes S2 INCONCLUSIVE with the new reason code `UNDERFLOW_RISK` (evidence: where, first
  indices, minimal magnitude, threshold; the summary keeps what the status would otherwise have been), and
  S3, S4, S7, S8 INCONCLUSIVE with the same code, since each rests on the S2 enclosure. S1 and S6 (exact
  arithmetic) are not affected. Statuses of inputs without a finding are identical to a run without the
  check (test `test_standard_fixtures_unchanged_by_underflow_check`); the existing fixtures have none.
- This is the conservative choice and it is reversible: `Options(underflow_check=False)` (CLI
  `--assume-no-underflow`) skips the scan and records `underflow_check: false` in the certificate's
  `scope.options` and `arithmetic.underflow_check.performed`; the certificate then carries the hypothesis
  as the user's. Rescaling the input instead of rejecting it was not implemented (it would need a
  statement about the rescaled operator). Alternatives remain open to Sarang (D-57).
- `docs/theory.md` section 1 names the hypothesis and the enforcement; `docs/SCOPE_MATRIX.md` and
  `scope.REASON_CODES` carry the code. Tests: `tests/test_underflow_check.py` (19: planted subnormal
  eigenvector entry, planted 2^-950 dense and sparse matrix entries, a radius of 1e-274 from an exact
  eigenpair of a 1e-258-scaled operator with eigenvectors of norm 1e125, tiny claimed eigenvalue,
  matrix-free probe, spec operator probe, complex components, opt-out recorded, CLI flag, fixtures
  unchanged, LAPACK numerical zeros not flagged, negative control: a finding never leaves S2 or a
  dependent statement CERTIFIED).
- **INT-05 (new known issue, found while implementing INT-01; needs a design decision).** The scan covers
  the stored inputs and the reported outputs. The *intermediate* quantities of the Theorem 1 bound are not
  covered by the hypothesis as stated, and routine inputs violate it there: `scipy.linalg.eigh` returns
  eigenvector entries of order 1e-265 (numerical zeros of a symmetry sector; above 2^-900), for which the
  residual vector R and the entrywise rounding bound E = gamma (|H||x| + |x||mu|) have entries of order
  1e-278 (below 2^-900), and their squares in `np.linalg.norm` underflow to zero. The lost mass is tiny
  compared with the guards (1 + 8u) of `fp.norm2_upper`, but saying so is a bound the theory does not
  contain (D-12): either the hypothesis is strengthened to cover the intermediates (which would make
  almost every LAPACK input INCONCLUSIVE), or the standard model is replaced by the underflow-tolerant
  model fl(a op b) = (a op b)(1 + delta) + eta, |eta| <= u lambda (Higham 2002, eq. 2.6; Demmel 1984)
  with an absolute term carried through `norm2_upper`, `residuals` and the Gram bounds. An early version
  of this branch scanned R and E and flagged `test_wrong_bond_sign_is_localized`; it was withdrawn. Test
  `test_lapack_eigenvectors_with_numerically_zero_entries_are_not_flagged` pins the observation.

### INT-04: code-facing accounting of the Theorem 1 radius (documentation)
- `docs/theory.md` section 2 now lists, line by line, how `enclosure.residuals` evaluates the Theorem 1
  radius in floating point: three roundings each covered by a factor (1 + 4u), the norm bounds of
  `fp.norm2_upper` / `fp.norm2_lower` with their (1 + gamma_{n+2}) and (1 + 8u) guards, and the model shift
  added afterwards with `add_up`. The code's bound is unchanged. The manuscript's Appendix A (k <= 6
  roundings, 1 + 8u, shift multiplied in) is to be rewritten from this list by Sarang (D-16).
  Test `tests/test_theorem1_accounting.py` recomputes the radius of a fixed 3 x 3 case with `Fraction`
  arithmetic and pins the code's value between the exact radius and the documented-factor evaluation.

### Merged from `fix/3.1.1` (f441227)

Two of the known issues of 3.1.0, fixed without touching what any statement asserts (merged with a merge commit;
under D-44 a version the paper cites needs its own full run).

- **INT-02.** `Certificate.verify_scope()` checks the scope block: every statement id exactly once (in scope, narrowed,
  or out of scope), known reason codes, every statement in scope present, a narrowed statement that is present is
  `NOT_CHECKED`, nothing reported outside the scope lists; `None` for certificates written before the scope block.
  `verify_integrity()` reports `scope_ok`/`scope_problems` and fails on `False`, so `Certificate.load()` refuses such a
  certificate even when its body hash was recomputed.
- **INT-03.** The exported `radius` and `existence_radius` arrays add the model shift with upward rounding (`add_up`), as
  the statements do; without a shift the radii are exported unchanged. The builder's rounding bound makes the shift
  nonzero for almost every certificate, so this changes almost every exported radius by at most one ulp.
- Tests: `tests/test_fix_3_1_1.py` (12; including a writer that drops a statement and recomputes the hash).
  Full suite 556 passed, 1 skipped; ruff clean.
### Format, packaging and governance (roadmap B-02, F-09, A-03, H-01, H-05, B-09, G-05, G-12; track/format-packaging)

No statement, bound or number changes in this track; the version is bumped in the known-issues track.
`certify_ed/schema.py` and `certify_ed/conformance.py` are listed in `provenance.NON_COMPUTATIONAL`.

- **B-02.** Published JSON Schema (draft 2020-12) of the certificate body, `schema/certificate-2.1.schema.json`,
  and of the producer bundle, `schema/producer-bundle-1.0.schema.json`, rendered from `certify_ed/schema.py`
  (the enumerations are the code's; a test keeps the files in sync). `Certificate.load(validate_schema=None|True|False)`
  validates when `jsonschema` is installed (extra `schema`) and otherwise runs the structural checks (every
  statement id exactly once in the scope block, reason codes declared and known, in_scope statuses equal to the
  statements); a non-conforming body raises `SchemaValidationError`. This also closes INT-02 independently of
  `fix/3.1.1`. `docs/schema.md`: field by field, stability promise, how a third-party writer conforms.
- **F-09.** `certify-ed conform DIR...` (`certify_ed/conformance.py`): bundle schema, import, certify, certificate
  schema, expected statuses. Three reference bundles under `conformance/reference/` (dense text, npz, matrix-free)
  with `expected.json`; `conformance/README.md` for third-party writers. Negative controls: unknown status,
  unknown reason code, CORROBORATED outside S5, duplicated/missing scope entries, tampered files with a recomputed
  hash, a bundle with a planted wrong eigenvalue.
- **A-03.** Extras `exact`, `quspin`, `hdf5`, `plots`, `schema`, `all` (the union), `dev`; `MANIFEST.in` ships the
  schemas, the reference bundles, docs and tests in the sdist. `python -m build` gives an sdist and a wheel; the
  wheel installs into a fresh venv and `certify-ed env` runs. `packaging/conda-forge/meta.yaml` (noarch draft),
  `packaging/RELEASE_CHECKLIST.md` (version bump, annotated tag, full run per D-44, checksums, sigstore, Zenodo
  new version under 10.5281/zenodo.20066565, GitHub release; never a force-push).
- **H-01.** `.github/workflows/ci.yml` replaces `tests.yml`: lint, build, schema sync; ubuntu/macos/windows x
  Python 3.11/3.12 with `.[all]` and QuSpin 1.0.1 (`--no-deps` after its real dependencies; the wheel declares the
  obsolete `importlib` backport; documented in `docs/reproducibility.md`), test log uploaded; `nightly-mutation.yml`
  runs a 32-mutant E6 sample without a failure gate.
- **H-05.** `containers/Dockerfile` and `containers/certify-ed.def` pin the 3.1.0 evidence-run stack (Python 3.11,
  numpy 2.4.4, scipy 1.17.1, python-flint 0.9.0, QuSpin 1.0.1, h5py, matplotlib, mpmath).
- **B-09.** `packaging/SIGNING.md`: keyless sigstore signing and verification of release assets and `SHA256SUMS`.
  The certificate schema reserves `environment.distribution_sha256`; 3.1 does not write it (the hash of an installed
  distribution is not well defined; `source_hash` identifies the code from a checkout).
- **G-05 / G-12.** `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `GOVERNANCE.md` (maintainers,
  decisions, release cadence, deprecation policy: schema fields never removed within a major version),
  `docs/SCHEMA_RFC_PROCESS.md`, issue templates (bug, feature, *I could not certify X* feeding `docs/SCOPE_MATRIX.md`),
  `ROADMAP.md` summarising the scored expansion roadmap.
- Tests: `tests/test_schema_conformance.py` (17), `tests/test_packaging.py` (7).

### Viewer and corpus (roadmap A-08, B-07; track/viewer-corpus)
- `certify-ed view CERT.json [-o CERT.html]` and `certify_ed.viewer.view_file` (A-08): one self-contained HTML
  page per certificate (inline CSS, no scripts, no external resources): header (model, claim kind and k,
  version, hashes, environment, floating-point probe, no-underflow scan), the statements in plain words
  (status, summary, next action, key evidence), the scope block (in scope / narrowed with the user's reason /
  not checked and out of scope with the reason code and its scope-matrix explanation), the enclosure table
  (per pair: claimed value, radius and existence radius for the producer operator and, from the sidecar, with
  the model shift; enclosure interval; cluster), the Kato-Temple intervals, the S3 gap and inertia data, the
  S4/S8 cluster tables, S7 intervals, S6 exact data, the methods paragraph of `report.py`, and an integrity
  footer (body hash stored and recomputed, array hashes, `verify_scope`, schema validation). Every number is
  the certificate's value rounded by `report.round_decimal` in the safe direction (radii and error bounds up,
  gap and separation bounds down, certified windows inward, enclosures outward; claimed values and counts
  exact) and carries the exact value in `data-exact`. A tampered body, a modified or missing sidecar, or a
  scope block that drops a statement produces a red INTEGRITY CHECK FAILED banner and exit code 1 (the page is
  still written). User strings are HTML-escaped. `certify_ed/viewer.py` is in `provenance.NON_COMPUTATIONAL`.
  Tests: `tests/test_viewer.py` (20: every schema fixture certificate renders with every statement id and
  status; every displayed number checked against its exact value and direction; enclosure rows against the
  body and the sidecar; tampered body / sidecar / scope block banners; `<script>` in the narrowing reason and
  the claim description escaped; pre-2.1 certificate without scope block; CLI exit codes). `docs/viewer.md`.

- Planted-error corpus `corpus/` (B-07): `corpus/make_corpus.py` writes 60 producer bundles (1.7 MB; Heisenberg chain
  N = 8 and 10, J1-J2 chain N = 8 at J2 = 0.5, TFIM N = 8; dense `eigh` references, deterministic) with one planted
  error each in fourteen classes (wrong eigenvalue by 1e-5 and past the next level, unnormalised isolated vector and
  cluster member, swapped pairs, missing multiplet member, duplicated vector, wrong coupling, wrong matrix entry,
  non-Hermitian producer matrix, NaN eigenvector entry and eigenvalue, mislabeled sector, subnormal entry, wrong
  window count) plus one control per model, each with an `expected.json` naming the statements a correct checker
  must not certify (derived from the statement definitions, not from a checker). `corpus/run_corpus.py` runs any
  checker command on every case, reads a certificate or a flat `{statement: status}` result, and scores it
  (detected / unsound / silent / refused / conditional / error; false and weak alarms on the controls) into
  `results/<name>/report.md` and `report.json`. `corpus/README.md` describes every class, what a correct checker
  must say, the scoring rules, the revision history of the expectations and how to submit a case.
  Score of CERTIFY-ED 3.2.0.dev0 on the corpus (`corpus/results/certify-ed/`): detected 53 / missed 0 (unsound 0,
  silent 0, error 0) / false alarms 0 (weak 0) of 53 planted cases, 7 controls clean; the 8 NaN cases are detected
  by refusal at import. Disclosure: the first run, with `unnormalised_cluster_member` expecting only S4, scored
  detected 49 / missed 4 (silent 4: S4 NOT_CHECKED behind an INCONCLUSIVE S3, S2 INCONCLUSIVE on distinctness);
  the expectation was then revised to S2 and S4 (Theorem 2 and Theorem 3 share the near-orthonormality
  hypothesis, as the case note already said) and both reports are committed
  (`results/certify-ed_expectations-before-revision/`). No change was made to the certifier for the corpus.
  Tests: `tests/test_corpus.py` (71: every committed case is a readable bundle with a consistent expectation,
  index hashes, in-process determinism, the planted changes are present in the arrays, scorer verdicts, summary
  counts, result reader, runner end to end with a checker that certifies everything (unsound) and one that
  refuses, certify-ed on one planted case and its control, the committed report has no unsound case).
  `docs/corpus.md`. `corpus/` is outside the computational source fingerprint (it is neither `certify_ed/` nor
  `experiments/`); `experiments/e1_failure_matrix.py` is unchanged.

## [3.1.0] - 2026-10-22

`__version__` = 3.1.0 (tag `v3.1.0`; evidence run `results/run_full_20261022`, made from the tagged commit on the
Windows workstation with the reference library versions, D-54). Two soundness fixes found
while writing the proofs for the manuscript scaffold (`ms_v3`), sharper application bounds, and the
fixes of the independent review of 2026-10-21 (ids IMP-xx: code audit; SS-xx: second stack; MS-Nxx:
manuscript check). The computational source hash changes with this release, so the records of the run
of 2026-10-21 (source 7fb63586baf7ea6f) are superseded by the next full run.

### Known issues of 3.1.0 (found while filling the manuscript's evidence pointers, 2026-10-22)
- **INT-01.** The no-underflow hypothesis of the floating-point statements is assumed, not enforced: `fp.py` probes
  gradual underflow and denormals-are-zero, but no input check rejects operands or radii below 2^-900 (the
  manuscript said it did). Needs a design decision (reject, rescale, or state the hypothesis as the user's).
- **INT-02.** No validator rejects a certificate whose scope block omits a statement: `verify_integrity` checks the
  hashes only, and the completeness check of the scope block exists only as a test helper. Fixed on `fix/3.1.1`.
- **INT-03.** The exported `radius` and `existence_radius` arrays are `enc.radius + eps_shift` in round-to-nearest
  (`certify.py` 1161-1162) and can understate the sum by half an ulp; the statements themselves use `add_up`.
  Fixed on `fix/3.1.1`.
- **INT-04.** Appendix A's accounting of the Theorem 1 radius (k <= 6 roundings, factor 1 + 8u, model shift
  multiplied in) does not describe the code (three roundings, factor 1 + 4u, model shift added with upward
  rounding). The code's bound is sound; the text is to be rewritten (D-16).

### Evidence run of 3.1.0 (2026-10-22)
- `results/run_full_20261022`: tag `v3.1.0` (`e860a83`), computational source `acbef11af991c860` for every step, no step
  dirty; Windows workstation, Python 3.11.17, numpy 2.4.4, scipy 1.17.1, python-flint 0.9.0
  (FLINT 3.6.0), QuSpin 1.0.1 (the library versions of the Linux 3.0.0 run). Tests: 541 passed, 1 skipped, 1 warning.
  E0–E10 ok. Numbers: 61/61 and 45/45 checks, after one change to `make_numbers.py` (`55c2ef9`): the W4 check
  asserted the Linux outcome for the 4×4 J2 = 0.5 completeness (NOT_CHECKED); here S3 is CERTIFIED (gap ≥ 0.2870)
  because a job object counts committed memory where RLIMIT_AS counts address space. E6: 38 of 64 mutants killed;
  15 survivors await the human verdict of MS-N03 (`results/run_full_20261022/E6_inspection_worksheet.md`).
- Two stacks: against `run_full_20261021` (Linux, 3.0.0) `compare_runs.py` finds no MISMATCH leaf
  (`RESULT_evidence_run_3.1.0.md`). With the library versions pinned, the E9 exact lower bound and every E10
  factorization residual are bit-identical across the two operating systems (the up-to-6 % differences of the
  candidate run came from library versions); E7 exact radii still differ (ratios 0.25–1.47).
- `compare_runs.py`: named classes for prose with run-stack digits (floating-point numbers only; counts stay strict),
  records extended by a newer version, records drawn from the stack (E5 ARPACK rows, E6 mutant samples; compared by
  their invariants in the RESULT document), explained differences (`EXPLAINED`, with reasons), and timing/memory
  leaves; negative controls in `tests/test_compare_runs.py`.

### Windows portability (2026-10-22, found by the first attempt of the evidence run)
The first full run on the Windows workstation (`results/run_full_20261022_attempt1`, kept with an ATTEMPT_NOTE)
failed in four places that the Linux runs never exercised. None touched a certified statement.
- **Matrix-free importer.** scipy 1.17's `LinearOperator.matmat` calls the producer's `matvec` with (n, 1)
  columns, which a function written for vectors broadcasts to (n, n). `certify_ed/io/formats.py` now always calls
  the producer's `matvec`/`rmatvec` with a vector of shape (n,), checks that n numbers come back (FormatError
  naming the file otherwise) and builds `matmat` column by column. Test: `test_matrix_free_matvec_is_called_with_vectors_and_checked`.
- **E2, E4: memory cap and peak memory.** `resource` and `preexec_fn` do not exist on Windows. New
  `experiments/portable.py`: RLIMIT_AS on POSIX (unchanged), a job object with a per-process memory limit on
  Windows; peak working set on Windows; CPU model and RAM from the registry and GlobalMemoryStatusEx (the harness
  recorded neither on Windows, and `make_numbers.py` read /proc unguarded). E2 rows and E4 settings record the cap
  mechanism (`memory_cap`). Tests: `tests/test_portable.py` (a capped child must raise MemoryError).
- **E6: the mutants face the shipped suite.** The mutation harness copied only `certify_ed/`, `tests/`,
  `examples/`; six 3.1.0 tests read `pyproject.toml` or `experiments/` (so the baseline failed on every platform) and
  25 tests skipped in the copy against 1 in the repository. The copy is now every tracked file (`git ls-files`).
  `tests/test_driver.py`'s `needs_repo` also requires a git checkout, as `test_imp06` already did.

### Candidate run and integration (2026-10-22)
- `release/3.1.0` at `v3.1.0-candidate`: fix track + scope framework + survey/scope generators + v4 macro emission +
  `compare_runs.py` + `make_result_candidate.py` + E9 named-sector step. Full suite on the Windows integration stack
  (Python 3.12.15, numpy 2.5.4, scipy 1.18.1, python-flint 0.8.0): 502 passed, 31 skipped (30 need QuSpin, 1 needs gcc);
  ruff clean. Computational source `1d4e33529dfce716`.
- `results/run_candidate_20261021` (E7, E9, E10, E8 with the pre-merge source `e707838f6852d474`) reproduces every statement
  of `run_full_20261021`; see `RESULT_candidate_run.md`. The 3.1.0 evidence run (all experiments, tests enabled, one
  commit, no edits in flight) is still to be made on the reference stack.

### Fixed (review of 2026-10-21)
- **IMP-18 (critical).** `checker.radius_exact` returned radius 0 for a zero test vector, so a wrong
  eigenvalue claimed with a zero vector (or, in `exact_recheck_sector_lowest`, with a vector from another
  sector whose exact projection vanishes) was CERTIFIED "with no floating-point assumption". The function
  now returns None for ‖x′‖ = 0 and `exact_recheck_lowest`, `exact_recheck_sector_lowest` and S6 report
  INCONCLUSIVE; the hypothesis x ≠ 0 is stated in the docstrings.
- **IMP-21, IMP-22 (critical).** A NaN claimed eigenvalue passed every comparison: `certify()` reported S2
  and S3 CERTIFIED for a full-spectrum claim and `enclose_spectrum` returned `complete=True` with an
  eigenvalue in no interval. `enclose()` and `enclose_spectrum()` refuse non-finite claims (ValueError);
  `certify()` and the exact re-checks report S2/S3/S6 INCONCLUSIVE; the accuracy comparison is written
  fail-safe (`not (radius <= target)`); a group with a non-finite radius is never 'distinct'. A zero
  claimed vector no longer crashes S3 (IMP-23): INCONCLUSIVE with the pair named.
- **IMP-13 (major).** A correct claim with valid but non-orthogonal eigenvectors of a degenerate level was
  S2 FAILED (cluster radius 4.9 against a target 4.5e-8). Theorem 2′ (`docs/theory.md`, UNVERIFIED, D-12)
  gives the cluster radius ε* = ‖R‖/√(1−η) + ‖XᴴR‖/(1−η) + δ·spread(Λ)/√(1−η); `_cluster_bound` uses
  min(ε, ε*) and records both. Every cluster member keeps its Theorem-1 radius as `existence_radius`
  (records, arrays); the cluster radius remains the radius of the distinct matching and of every
  indexed statement. When only the cluster radius misses the accuracy target, S2 is INCONCLUSIVE with
  the diagnosis, not FAILED. The review's case is now CERTIFIED (radius 8e-14).
- **IMP-12 / IMP-20.** `compose.certify_low_energy` uses ε = ρ (Weyl for the square W) instead of
  (1+√5)/2·ρ, and records symmetrised producer blocks (`hermitian_part` per sector, `symmetrised_blocks`).
- **IMP-08.** The certified window of S3 'window' claims is rounded inward (`add_up(a, β_a)`,
  `sub_down(b, β_b)`); the same window feeds Kato–Temple and the S4 separations.
- **IMP-14.** `inertia_dense` checks that the permuted LDLᵀ factor is lower triangular, as
  `inertia_exact` does.
- **IMP-24.** `fp.probe_float_environment` detects round-toward-zero (1 + 3·2⁻⁵⁴ must give 1 + 2⁻⁵²,
  and the mirror). The rounding-mode tests run on Windows through `ucrtbase` as well as on glibc.
- **IMP-05 / SS-02.** Provenance calls git with `core.filemode=false`: a lost executable bit (Windows
  checkouts) no longer marks the computational source as dirty.
- **IMP-06.** The numbers step records its provenance (`provenance.numbers_fingerprint`: commit, blob
  hashes of `make_numbers*.py`, source and tests hashes) in `manifest.steps.numbers.provenance`.
- **IMP-07 / MS-N02.** `\NtestsTotal`, `\NtestsVtwo` (and new `\NtestsPassed`, `\NtestsSkipped`) come
  from the run's tests step (`manifest.steps.tests.summary`), not from a live collection.
- **IMP-26.** `__version__` = 3.1.0.dev0 (pyproject, `.zenodo.json`); every certificate's `environment`
  carries `source_hash`, `source_dirty`, `git_commit`, `python_flint` and `flint_c_library`.
- **SS-04.** `cli.NEEDS["E3"]` includes QuSpin (part d imports it); `experiments/harness.Run` logs
  "ABORTED" and records `_aborted` when the experiment raises, instead of "finished".
- **MS-N12.** The FLINT C-library version (`flint.__FLINT_VERSION__`) is recorded in
  `environment.json`, `certify-ed env` and certificates; macros `\FlintCVersion`, `\PythonFlintVersion`,
  `\CertifyEdVersion`.
- **MS-N03.** `e6_recheck.py` (`_provenance`) and `e6_classify.py` (`provenance`) stamp their outputs with
  the commit, `source_hash` and `tests_hash`; `make_numbers_apps.py` requires the stamps on
  `classification.json`, `recheck.json` and `inspection.json` (CHECK FAILED otherwise), checks that they
  refer to the E6 run's source, and that every "test added, mutant now killed" verdict has a recheck
  entry (`\MutRecheckKilled`, `\MutRecheckTestsHash`).
- **IMP-28 / MS-N01.** `\AKLTCritMin` is rounded down (0.44, was 0.45); a check verifies that the
  printed range contains every criterion value.
- **IMP-27 / SS-15.** The AKLT agreement check tests exactly the printed `\AKLTMaxExcess` (the fixed
  5e-9 threshold is gone).
- **MS-N04 / MS-N05.** E2 text macros (`\CSoneUoneMax`, `\CStwoMax`, `\CkTwentyTwoSone`,
  `\CkTwentyTwoMem`) come from the same run as the table cells; `\CSoneUoneMax` is the maximum over
  all S^z rows (new `\CSoneUoneAtMaxDim` for the largest block).
- **MS-N06.** S3 feasibility is stated through nnz/fill: `\CnotFitAtOrBelowMaxDim`, `\CnotFitDim`,
  `\CnotFitNnzMin` and a check that every block of dimension ≤ `\CmaxFeasibleDim` whose S3 did not fit
  has more nonzeros than the largest certified block.
- **MS-N07.** `\TcShiftFraction` names the 0.9 of E3(c) as the shift-placement fraction; the check says so;
  `\TcCasesRecorded` keeps the count of recorded rows (one duplicate) next to `\TcCases`.
- **MS-N13.** `\VaMatricesGenerated` (matrices with and without an Arb reference) next to `\VaMatrices`
  and `\VaNoRef`; `\TbN` gives n for the E3(b) ratios, whose range is now rounded outward.
- Statement check "same computational source" falls back to the records' `source_hash` when the
  recorded commits are not in the repository (rewritten history).

### Added (review of 2026-10-21)
- `tests/test_adversarial.py`: the 14 attack cases of the review (7 failed on the reviewed HEAD).
- `tests/test_review_fixes.py`: one or more regression tests per finding above.

### Added (E9 named sectors, branch feat/e9-named-sectors; changes the computational source hash)
- `e9_pyrochlore.py` step S1N: the lowest eigenvalue of the two pair-spin sectors Kranitz & Penc name,
  S~ = (0,0,0,2,0,2) and (0,2,2,0,2,2), at the printed couplings (S^z = 0 block, ARPACK, floating point),
  recorded under `spin1_printed.named_sectors`; `make_numbers_apps.py` emits `\CrownOneNamedSectorA/B`
  from it (review B3-2) and checks that both reproduce the published value to 1e-5 and lie above the
  certified all-singlet eigenvalue. `tests/test_e9_named_sectors.py`. To be merged after the candidate
  run at source e707838f6852d474 has finished (the step adds about half a minute to E9).

### Added (manuscript v4 macros, branch feat/v4-macros; post-processing only, source hash unchanged)
- `make_numbers.py` / `make_numbers_apps.py` emit every macro the v4 scaffold used from its hand-written
  `generated/numbers_todo.tex`, each with a comment naming the record and field it comes from:
  `\AKLTCritMinDown`, `\AKLTMaxExcessObserved`, `\AKLTExcessCheck` (the check's own threshold, RA-23),
  `\TbRatioMinDown`, `\TbRatioMaxUp`, `\TbPairs`, `\TcCasesUnique` (MS-N13, MS-N07), `\CSoneSzMaxTable`,
  `\CkTwentyTwoSoneTable`, `\CnnzSquareJtwoNotChecked` (MS-N04/05/06), `\NtestsRun`,
  `\NtestsAddedAfterRun` (MS-N02), `\FnPoneOrPtwo`, `\FnBothMissed`, `\FnBothMissedList` and the
  "P1 or P2" column of Table e1 (MS-H02), `\CrownOneRingEzero`, `\CrownOneRingRadiusExact`,
  `\CrownOneRingRadiusFP` (RA-09), `\CrownOneMinClassDim`, `\CrownOneBigClassDim`,
  `\CrownOneBigClassAbove` (MS-N09), `\SourceHashNew` (IMP-26), `\FlintLibVersion` (MS-N12),
  `\ExactCheckerLines` (+ per-file, MS-N11), `\DecSquareNoSymDim` (from the E10 run.log),
  `\SymveigPtwoOutside` (from docs/symveig_audit.md, RA-32), the literature values
  `\CrownHalfReducedPaper`, `\CrownHalfHeadlinePaper` (marked as such, B2-4/RA-21) and, when the record
  carries them, `\MutGapsClosedStamped` (MS-N03) and `\CrownOneNamedSectorA/B` (B3-2).
- `generated/numbers_todo.tex` is now written by `make_numbers_apps.py`: the macros whose value no record of
  the run contains, as `\todo{reason}` (nothing is substituted); empty when every macro has a record.
- `make_numbers.py` checks that no macro is defined twice across the generated files; the environment
  macros that both scripts know are written by `make_numbers_apps.py` with `\providecommand` (before this,
  `\FlintCVersion`, `\PythonFlintVersion` and `\CertifyEdVersion` were defined twice, which would have stopped LaTeX with "command already defined"; found by the duplicate-macro check, no LaTeX build was run).
- `tests/test_make_numbers_helpers.py`: the helpers behind these macros (code-line counter, pytest collection
  parser, duplicate detection, P1-or-P2 verdicts, E10 log and symveig-audit parsers,
  pending-file writer).

### Added (scope framework, branch feat/scope-framework)
- **Universal producer import** (`certify_ed.io`, `docs/producer_bundle.md`): eigenvalues, eigenvectors,
  operators and sector bases from .npy, .npz (dense, `save_npz`, CSR/COO triplets), HDF5, CSV/TSV/text,
  JSON and Matrix Market; matrix-free operators from a Python file (opt-in `--allow-code`); the
  *producer bundle* directory convention (`eigenvalues.*`, `eigenvectors.*`, `operator.*`, `basis.*`,
  `spec.json`, `meta.json`) so that any code is certified by writing files; `claim_from_file`,
  `claim_from_bundle`, `write_bundle`; non-finite input is rejected at the door (review IMP-21).
  `certify-ed certify --from DIR` / `certify-ed import DIR`.
- **Statement selection and presets** (`presets.py`, `docs/presets.md`): `Options.preset / only / skip /
  narrowing_reason / budget_seconds / budget_mb`; presets `lab-minimal`, `benchmark`, `proof-lemma`,
  `whole-spectrum`, `labels`, `full` as data; `certify-ed presets`. Budgets turn statements into
  NOT_CHECKED (reason `BUDGET_TIME` / `BUDGET_MEMORY`), never into exceptions.
- **Scope block** (`scope.py`, `docs/SCOPE_MATRIX.md`): every certificate (schema 2.1) carries `scope`
  with the preset, the statements in scope, the narrowed statements with the user's reason, and the
  out-of-scope quantities with reason codes; `Certificate.summary()` prints it.
- **New statements, all UNVERIFIED (D-12) with proofs written before the code (D-46, `docs/theory.md` §9):**
  `S7.thermodynamics` (Prop 16: interval bounds on Z, F, U, C from a complete whole-spectrum enclosure,
  dyadic interval arithmetic with enclosed exp/ln, `ivl.py`, `thermo.py`); S4 extensions (Prop 15:
  batches of observables, two-point functions, static structure factors, `correlations.py`,
  `Options.correlations`); `S8.degeneracy` (Prop 14: number of eigenvalues in each cluster by bracketing
  inertia counts, `degeneracy.py`). `spectrum.intervals_from_enclosure` / `merge_intervals` expose the
  Prop 9 interval list, recorded as `spectrum_enclosure` for whole-spectrum claims.
- Tests: 58 (import round trips), 18 (presets/scope), 8 (S7), 8 (S4 extensions), 8 (S8).

### Fixed
- **Exact 'k lowest' re-check (S6, `exact_recheck_lowest`, `exact_recheck_sector_lowest`).** A component
  of overlapping residual intervals with m ≥ 2 claimed values was taken to hold m eigenvalues
  whenever one count above it agreed. Residual intervals give *an* eigenvalue each, not distinct
  ones: two copies of the first-excited vector, claimed as "the two lowest", were certified although
  the ground state is missing. Such components are now bracketed by counts on both sides, and their
  eigenvalues are certified inside the bracket ("level enclosure"). Single-value components keep
  their residual interval: the counts on the two sides pin the index. Results carry `enclosures`
  and `next_lower_bound`. FAILED now means an unclaimed eigenvalue lies under a claimed one; a cut
  multiplet is INCONCLUSIVE (it was FAILED). `checker.certify_by_counts` is shared by both routines.
- **Outward rounding of reported endpoints.** μ − r, μ + r, σ ∓ β, separations and cut comparisons
  are formed with `fp.sub_down` / `fp.add_up` (one ulp outward). Round-to-nearest could place an
  endpoint half an ulp inside the exact interval. This affects enclosures and their records,
  cluster merging, S3 margins and gaps, Kato–Temple, S4 separations, sector assembly and
  whole-spectrum intervals.
- `inertia_exact` checks that the permuted LDLᵀ factor is exactly unit lower triangular.

### Changed
- AKLT: thresholds are placed just above the floating-point η² (margins 1e-9, 1e-7, 1e-5). The
  certified η now exceeds the published values by 2e-11 to 2e-9 (it was about 2e-6). On the cross
  and the decorated square, the remaining excess comes from the factorization term t′ − t (β/μ, β/ν).
  Reported η and the square-octagon sum are floats rounded upward from the exact rationals.
- Pyrochlore S = 1/2 crown: a ladder of shifts (relative margins 1e-10, 1e-9, 2e-8). The certified bound
  is λ_min ≥ −0.550158299 (it was −0.550158314), within 1e-9 of the Lanczos value.
- Provenance: the post-processing scripts left the computational fingerprint; the test suite has its
  own `tests_hash`, and `--resume` re-runs E6 when the tests changed. E6 is classified
  automatically after it runs.
- `make_numbers_apps.py`: E6 table, E8 width-scaling figure (`fig_widths.pdf`), criterion values for
  AKLT, run-manifest table, tighter statement checks.
- Tests: 370 before the review fixes; 7 of them close the 8 test gaps found by the mutation analysis of
  the run of 2026-10-21: 2×2 pivots with det > 0, the Dekker splitter, exact residuals with huge entries,
  the round-up probe, the SU(2) check in mixed Pauli letters, the sector compression diagnostic and the
  TFIM bonds. The review fixes add `test_adversarial.py` (14) and `test_review_fixes.py` (see the
  README for the current count).

## [3.0.0] - 2026-10-18

One package for the combined CERTIFY-ED / symveig paper.

### Added
- **Exact re-check layer** (no floating-point assumption), for every local space:
  - `checker.exact_matrix`: the declared model in the scaled basis D⁻¹HD with integer weights;
    spin-S binom(2S, k), bosons k!.
  - `exact_eigenpair_radii`, `exact_recheck_lowest`.
  - `exact_sectors.exact_recheck_sector_lowest` and `exact_count_below`: symmetry sectors with
    Gaussian characters, non-abelian groups allowed when the irreps met are one-dimensional.
  - `checker.inertia_exact`: lean exact LDLᵀ check.
- **S6.exact_recheck** statement (`Options(exact_recheck=True)`).
- **`certify_ed.spectrum.enclose_spectrum`**: whole-spectrum enclosure by sectors (formerly
  symveig). Counts are certified by the cluster theorem, conservation and Hermiticity are checked
  exactly, and rounding bounds use |A||x|.
- **`certify_ed.compat.symveig`**: the symveig 1.0.0 API on the new engine, with symveig's tests ported.
- **`certify_ed.apps.aklt`**: certified Pomata–Wei criteria for five lattices, one pipeline;
  kernel-lemma checks.
- **`certify_ed.apps.pyrochlore`**: exact S = 1/2 crown bound (now through `exact_count_below`);
  S = 1 printed-coupling check; pair-spin landscape.
- **CLI** `certify-ed` (`env`, `certify`, `spectrum`, `list`, `test`, `reproduce`, `numbers`) and
  `run.py`.
- Experiments E7 (exact benchmarks), E8 (symveig comparison), E9 (pyrochlore), E10 (AKLT).
  `make_numbers_apps.py` reads their records.
- `fp.probe_float_environment` is recorded in every experiment's environment.
- Run-time float probe, total-spin and momentum label certification, manufactured and metamorphic
  tests, mutation analysis E6 with recheck and inspection tooling (2026-10-17).
- **Provenance** (`certify_ed.provenance`): every experiment record and every reproduction step
  carries a fingerprint of the computational source (`certify_ed/` and `experiments/` without the
  command line, test helpers and this module). Both numbers scripts check that all records they read
  share one fingerprint, with no uncommitted changes.
- `certify-ed reproduce` / `run.py`:
  - `--jobs N` runs experiments in parallel, longest first; E2, E6 and E8 always run alone;
  - `--resume` keeps the steps of an interrupted run that finished with the same source;
  - unknown experiment names are rejected.
- `apps.pyrochlore.spin_one.printed_coupling_check` also re-derives the six-ring energy in exact
  arithmetic (scaled spin-1 basis). The S = 1 contradiction now needs no floating-point assumption.
- Tests (356) for every AKLT lattice geometry, the spin-1 pair-spin tools, the sector-decomposition
  audits (coverage, orthogonality, trace moments, certified spectral shift) and the driver
  (parallel jobs, resume, numbers on partial runs), and for six gaps found by mutation analysis of the
  final tree (internal builder-disagreement path, 1-D eigenvectors, dense non-Hermitian producers,
  fermionic translation sign, float-model caveat, square-lattice default).
- Tooling: `ruff check .` is clean (configuration in `pyproject.toml`). CI runs lint, builds the
  wheel, runs the suite on Python 3.10–3.12 and does a quick reproduction. SPDX license metadata.

### Changed
- Package metadata in `pyproject.toml` (`setup.py` removed). Version 3.0.0. Authors: Sarang Vehale,
  Ritu Goel.
- Tests moved from `tests/v2/` to `tests/`. Helpers moved to `certify_ed.testing`.
- `Certificate` is the v2 certificate class (`CertificateV2` is kept as an alias).
- Experiment results can be directed with `CERTIFY_RESULTS`.

### Removed (moved to `legacy/`)
- v1 modules (`hamiltonian`, `oracles`, `certificates`, `observables`, `symmetries`), `validators/`,
  v1 tests and examples. Tag `v1.0.0-baseline`.
- symveig 1.0.0 (kept unchanged in `legacy/symveig_1_0_0` for E8).
- The script versions of the applications and their certificate files (2026-10-17).

### Fixed
- The numbers step compared whole commits, so a run that crossed a commit touching only the command
  line failed its provenance check. It now compares computational sources.
- The E2 check "the N=22 momentum block has the largest S1 time" compared runs instead of blocks. It
  failed when the same block's run with S3 took longer than its run without.
- Mutation workspaces now include `examples/`, which the test suite runs.

### Fixed (found while merging symveig; see docs/symveig_audit.md)
- Merged-interval multiplicities are reported as certified counts only when proved.
- Sector decompositions are rejected when the quantity is not conserved.

## [2.0.0.dev0] - 2026-10-04
v2 verification core S1–S5, sector assembly, importers, certificate v2, experiments E0–E5.

## [1.0.0] - 2026-05
CERTIFY-ED v1 (arXiv:2605.11787), now in `legacy/v1`.
