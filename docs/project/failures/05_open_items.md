# Open items: known gaps that are not yet closed

This document lists what is known to be open at the state of archive v5 (6 November 2026): defects and gaps found but
not yet closed, and checks that only a person can make. Each entry says why it is open and what would close it.
Sources: `project_docs/SESSION_HANDOVER_2026-11-06.md` (section 2, "What remains"), `report/08_defects.md`,
`code/certify-ed/E6_inspection_worksheet_3.2.0.md`, `code/certify-ed/docs/proofs/VERDICTS.md`, and decisions D-57 to
D-61.

## The check of the derivation documents by Sarang Vehale

All 22 documents in `code/certify-ed/docs/proofs/` are derived, machine-checked and independently re-derived (a second
derivation written before the original proof was read, not a human check), with Sarang's check pending (decisions D-12
and D-59). They are open in this sense until he has re-derived them or, since decision D-62 of 3 December 2026, until
they have the status `Verified under D-62` (machine check, independent re-derivation and review, none of them a check by
a person); no document has that status at the merge of the decision. The handover suggests an order: first the documents
that changed bounds (`thm2_polar-factor`, `thm1_fp-accounting`, `int05_underflow`, `appA_model-shift`), then the ERROR
and GAP rows of `VERDICTS.md` (`int05`, `E-04`, `thm1`, `C-04`, `E-07`, `E-05`, `D-02`), then the rest. Each document
ends with a status line, and a test accepts "done" with a date once the check is made. Two consequences hang on this
check. If the check of `docs/proofs/D-01_sparse-residual.md` finds a gap, the two E3 lower bounds that 3.2 tightened
revert to the a-priori bound and a 3.2.2 needs its own run (decision D-61). The five GAP rows need proof text that only
Sarang writes (decision D-59).

Added in 3.3.0.dev0 and open in the same sense: `docs/proofs/C-07b_spectral_bounds.md` (statements M5 and M6, the
Chebyshev moments and the bounds on the spectral distribution; machine check `docs/proofs/verify_C-07b.py`). It has no
independent re-derivation yet. The points to check first are Lemma 7 (the error of the shifted and scaled product
fl(s(fl(Hz) − fl(cz))), the constant γ̇_{w+2}), Lemma 5 (b) (the lowest eigenvalue read from a certificate whose S2 and
S3 are CERTIFIED) and Lemma 8 (c) (de Casteljau with rounding down).

## The E6 survivors

The mutation survivors that need inspection, 15 of the 26 survivors of the 3.1.0 run and 18 of the 28 survivors of the
3.2.1 run (finding RA-25), have verdicts written on branch `fix/e6-verdicts` (see below); no person has checked those
verdicts yet. The worksheets in the code repository carry suggested readings, not verdicts. The suggested readings for
the 3.2 sample name seven soundness-relevant test gaps, places where a mutant changes a bound or count that no test
pins:

| Site | What the mutant changes |
|---|---|
| `sectors.py:57` | the real or complex flag of `audit_sector`: real rounding constants would be used for complex arithmetic |
| `eigenspace.py:151` | the rounding term of the label bound scaled by 1/g instead of g |
| `eigenspace.py:147` | κ computed with √(1 − η) instead of 1/√(1 − η) |
| `eigenspace.py:129` | the main term of the Theorem 6 bound on observables |
| `exact_sectors.py:202` | ν times the factor instead of ν divided by it in the real embedding of a complex block |
| `localops.py:189` | the amplitude vector of the fermion lowering letter |
| `spectrum.py:103` | a merged interval marked counted when only one side is |

None of them changes a statement of an evidence run, because the records were produced by the unmutated code. The
remedy proposed in the worksheet is a test that pins each formula, as `tests/test_backlog_proofs.py` does for the
cluster bound; the tests belong to a 3.2.2 together with the verdicts. One further survivor (`checker.py:535`) is a
test gap through which a false FAILED, never a false CERTIFIED, would be possible. The 3.2.3 run drew a different sample
of 64, because the number of mutation sites grew: 37 of its mutants were killed, and `make_numbers_apps.py` counts 19 of
the 27 survivors as awaiting a verdict.

On branch `fix/e6-verdicts` (from `8a60887`, 3.3.1.dev0) every survivor that needed inspection has a verdict with its
reasoning in `code/certify-ed/docs/results/E6_verdicts.md`: 15 of the 3.1.0 run, 18 of the 3.2.1 run, 19 of the 3.2.3
run and 10 of the 3.3.0 run, 62 rows for 54 distinct sites. Over the 62 rows the verdicts are equivalent 9, benign 6,
test gap 24 and soundness-relevant 23; for the cited 3.3.0 run they are equivalent 2, benign 0, test gap 1 and
soundness-relevant 7. A mutant is a test gap only when what it states is shown true by an argument in the reading or
it ends in an exception or a refusal; a shown false statement, or a certified number that is neither shown true nor
refuted, makes it soundness-relevant, and so do a wrong FAILED, a wrong 'not consistent' of a public check, a
CERTIFIED against the documented accuracy target and a false interval in a record's statement text. Last-bit
differences of a floating-point bound that stays valid, caused only by another blocking or summation order are benign.
For most soundness-relevant rows the reading gives an input and the false statement (for example the mutants of
`checker.py:403` in the 3.2.3 run and of `exact_sectors.py:141` in the 3.1.0 run certify a lowest eigenvalue that is
not the lowest, and that of `fp.py:597` in the 3.3.0 run makes `exact_sum` return 1.75 for a sum of 1.25). None of
these changes a statement of an evidence run, since the records were produced by the unmutated code, and no defect of
the code was found. Every test gap and every soundness-relevant survivor has a test that kills its mutant, in
`tests/test_e6_verdicts.py` or among the 3.2.2 pins of `tests/test_e6_pins.py`, and so has every such survivor of the
rule-classified table of the 3.3.0 run. `experiments/e6_pin_check.py` finds each of the 54 mutants of its table by
module, source line text and operator, runs the tests on the unmutated copy first, and counts a kill only when a named
test of the row fails (`docs/results/e6_pin_check.json`). The one counted site that no longer exists at the head, the
S3 memory estimate of 3.1.0, is pinned in its rewritten form, and so are the two label-bound sites of the 3.2.1 sample
(`eigenspace.py:151` and `:147`) that the head writes differently. `make_numbers_apps.py` reads the verdicts of a run
without `inspection.json` from that file, checks them against the run's classification and hashes, and writes the
stamped count only when the pin-check record was made on the same clean tree.

A rule class of `e6_classify.py` is not a verdict. Of the nine rule-classified survivors of the 3.3.0 run, four are
soundness-relevant (`compose.py:235` and `fp.py:329`, two rounding terms that the mutant makes smaller,
`eigenspace.py:142`, a false interval in a statement text, and `spec.py:201`, a wrong FAILED after a wrong import),
and the rules misread four of the nine lines; the class 'rounding allowance in a worst-case bound' does not tell the
direction of a change. The 3.2 worksheet had likewise suggested three of the ten rule-classified survivors of the
3.2.1 run as soundness-relevant (pinned since 3.2.2). What stays open, as a follow-up owned by the E6 track: the
rule-classified survivors of the 3.2.1 run (10) and of the 3.2.3 run (8) have no verdicts, so their rule classes must
not be read as checked; the 11 rule-classified survivors of 3.1.0 cannot be named because that record is not in the
repository. The check of the verdicts by Sarang remains open in the same sense as the check of the derivation
documents.

The 3.4.1 run (16 December 2026, record `e6_mutation_20261216_115233`) recorded 63 of 64 mutants killed, but for 26 of
the kills the first failing test was the check of the pin table's source text (`tests/test_e6_pin_table.py`), which
fails for every mutant of a module with a pinned site because E6 writes a mutant's module through `ast.unparse`. Run
again without that file (`docs/results/e6_recheck_pin_20261216.json`), 12 of the 26 survive, so the run counts 51 of 64
killed and 13 survivors. The survivor of the record, `sectors.py:175`, has a verdict (soundness-relevant) and a test
that kills it. The 12 others have no verdict: `checker.py:398`, `checker.py:590`, `certify.py:1777`, `certify.py:2299`,
`certify.py:2319`, `compose.py:169`, `fp.py:436`, `fp.py:437`, `fp.py:516`, `fp.py:579`, `fp.py:598` and
`spectrum.py:70` (lines of the tag). From their source lines some may be soundness-relevant: `fp.py:436` and `fp.py:437`
make the additive underflow term smaller, as `fp.py:329` did in the 3.3.0 run. Until they are read, the run is cited as
51 of 64 killed with 13 survivors, 12 of them unread. Since 3.5.0.dev0 E6 leaves the pin-table file out and runs its
baseline on the target modules written through `ast.unparse`, so that a test of the source's formatting stops the
baseline instead of killing mutants; the list of files left out is kept by hand, and the record does not yet name it
(reviewer C, F25b-C-3). The E6 block of `experiments/make_numbers_apps.py` reads the summary of the record only: it
should read a re-run record of the same run when one exists and hold the score pending until every survivor is
classified (reviewer B, F25b2-B-3).

## The memory gate

The E4 crash of the 3.2.0 run showed that a multi-threaded allocation failure under a cap on committed memory can end
the process. 3.2.1 avoids it by computing the residual on one thread by default. What remains open is a memory gate
that uses the process's memory cap when no memory budget (`budget_mb`) is given, so that a statement whose estimated
memory exceeds the cap is NOT_CHECKED before it starts (handover of 6 November 2026, item 3).

## The cited version

The manuscript cites 3.1.0 and its run `run_full_20261022`. Whether 3.2.1 becomes the cited version is Sarang's
decision after reading `code/certify-ed/RESULT_evidence_run_3.2.1.md` (decisions D-60 and D-61). The manuscript macros
of the archive are already generated from the 3.2.1 run, with the 3.1.0 set kept beside them, so the choice is made by
swapping two directories.

## The known issues of 3.1.0

INT-01 and INT-04 were left open for 3.1.0 by decision D-57. INT-01 is enforced conservatively in 3.2
(`UNDERFLOW_RISK`), but the choice among rejecting, rescaling and stating the hypothesis as the user's is Sarang's.
INT-04 needs Appendix A of the manuscript rewritten to describe the accounting the code implements, which is prose
under decision D-16. INT-02 and INT-03 are fixed on `fix/3.1.1` and in 3.2, but not in the cited 3.1.0
(`02_integration_findings.md`).

## Items outside the code

Several open items are decisions or acts of the authors. The note to Kránitz and Penc (version 0.3) waits for Sarang's
check of three statements against the arXiv text before it is sent, and nothing about the S = 1 discrepancy is stated
publicly before their reply (decisions D-34 and D-51). The corrected replacement of the symveig preprint and the
deprecation of its public code (decision D-53) have not been carried out. The push of the rewritten history to GitHub
waits for a credential with write access and for Sarang's word (decisions D-56 and D-60), and the Zenodo version after
it; since 18 November 2026 the push of the joined repository also waits for the reply of Kránitz and Penc, because its
history states the S = 1 discrepancy (D-34). The question of whether the Zenodo DOI 20066565 or 20066566 is the concept
DOI of v1, and a threat model for the authenticity of certificates, are open from the audit of v1
(`01_defect_ledger.md`). The PDFs of manuscript v4 and report v1.2 have not been built from the archive v5 sources
(`04_failed_runs_and_attempts.md`). The manuscript prose is Sarang's (decision D-16): v4 carries scaffold captions only,
and every section except Appendix D still names 3.1.0.

## Items found while writing these documents

Writing these documents found a few inaccuracies in the record and limits of one instrument. They are listed in
`06_found_while_documenting.md`; none changes a statement or status of any run.

## Items found by the Lean formalization

The Lean re-verification found that the code does not check the size range under which the floating-point guards of
Theorem 1 hold: `_rounding_bound` in `certify_ed/enclosure.py` and the norm guards of `certify_ed/fp.py` accept any row
width w and dimension n, while Lambda6 and Lambda4 are established for w and n up to 2^26 only (finding L-3 of
[07_found_while_formalizing.md](07_found_while_formalizing.md)). No stored operator comes near that size, so no
certificate is affected; a check that refuses to certify above the range, with a test, is a candidate for 3.2.2 together
with the E6 pinning tests and the memory gate. The other findings of that document are corrected by documentation
commits or need no change. The statements that the formalization left partial or did not take up are listed in
`docs/lean/VERIFICATION_REPORT.md`; whether a Lean theorem can stand in for Sarang's re-derivation is the
subject of the proposal `docs/project/decisions/05_proposed_d62_lean.md`, which decision D-62 of 3 December 2026
superseded.

## After the first development phase (11 to 13 November 2026)

The first phase of [the development roadmap](../roadmap/DEVELOPMENT_ROADMAP.md) closed three items of this document in
code and opened others. Sources: the sections [3.2.2] and [3.3.0.dev0] of `CHANGELOG.md` on the code branches
`fix/3.2.2` and `dev/3.3` (`docs/project/sources/SOURCES.md`), and `docs/lean/NONHERMITIAN.md`, `LEAN_PRODUCT.md`,
`APPS_NEXT.md` and `VERIFICATION_REPORT.md`.

Version 3.2.2 (tag `v3.2.2`) adds the range check of finding L-3, the pinning tests of the E6 survivors and the memory
gate. Outside w and n at most 2^26 the floating-point guards form no bound, and S2 with the statements that rest on it
is INCONCLUSIVE with the reason code `FP_GUARD_RANGE`. `tests/test_e6_pins.py` pins the seven survivors of the table
above and the `checker.py:535` gap, and each of the eight mutants fails it. Without `budget_mb`, the memory left under
the process memory cap now gates statements and factorizations (NOT_CHECKED with `BUDGET_MEMORY`). The pin tests do not
replace the verdicts on the survivors, which remain Sarang's, and the worksheet's reading of `localops.py:189` does not
hold: that mutant changes no built matrix, so its test pins the contract of `shift_components` instead. The evidence run
of 3.2.2 (`run_full_20261112`) did not complete: the memory gate refused S1 in two cases that the 3.2.1 run had
certified (for the chain N=22 at k = 0 it estimated 16896 MB, where the 3.2.1 certifier peaked at 2989 MB), and the E6
baseline failed because git could not create a repository under the temporary directory of the restricted environment
(`docs/results/RESULT_evidence_run_3.2.2.md`). Version 3.2.3 (tag `v3.2.3`) exempts S1 from the gate derived from the
cap (an explicit `budget_mb` still gates it) and makes E6 copy next to the repository. Its evidence run
`run_full_20261112b` completed on 13 November 2026 at source `bfc115e824386443`, after a change of the number script
alone (`5dedf9d`). Against the 3.2.1 run no record reached the guard range and no statement changed status, except one
E2 point whose 3.2.1 certifier had reached the time limit and which now ends with S1 and S2 CERTIFIED and S3, S4 and S8
NOT_CHECKED by the gate; the other differences are the summary texts of statements NOT_CHECKED in both runs and the size
of the E6 copy (`docs/results/RESULT_evidence_run_3.2.3.md`). Which version the manuscript cites (3.1.0, 3.2.1 or 3.2.3)
stays Sarang's decision.

Two new derivation documents are on `dev/3.3`. `docs/proofs/E-02_non_hermitian.md` (non-Hermitian eigenpairs:
backward errors, a bound on the inverse of the eigenvector matrix, Bauer-Fike discs and a count per group of discs) is
derived, machine-checked (`docs/proofs/runs/verify_E-02.txt`: 2696 random and 547 adversarial cases, 0 violations) and
independently re-derived (verdict AGREES-WITH-REMARKS in `docs/proofs/VERDICTS.md`), with Sarang's check pending; the
claim kind stays UNVERIFIED until then. `docs/proofs/D-03_ozaki_draft.md` (error-free residual and Gram products) is a
draft without an independent re-derivation, and no default path uses it.

The applications left open questions for Sarang. At the nine couplings that Kránitz and Penc print, the floating-point
layer gives -0.5498329145683885 <= lambda_min <= -0.5498329144473251 for the crown. The exact re-check, stopped after 3
of 8 blocks in its first run, was completed on 22 November 2026 with one process per block
(`lean/results/apps_next/n11_crown_nine_exact_8_blocks.json`): every count is 0, and lambda_min >= -0.5498329145062226
without a floating-point assumption, resting on the lemmas of the exact layer, which are marked UNVERIFIED. The printed
-0.549832(8), with its digit in parentheses appended, lies above that interval; whether this concerns the note to
Kránitz and Penc (decisions D-34 and D-51) depends on how the digit is meant. The honeycomb criterion of Pomata and Wei
needs a block of 1293292 rows and was not run, and the manuscript sentence that names only the companion paper for the
honeycomb criterion is incomplete (prose under decision D-16).

The Lean work left four mechanical gaps (Theorem U5 and D-01 part (c) for complex data, C-12 part (a), E-07 Lemma 5),
the count theorems of the three kernel certificates and the refinement of `CertifyCore.K.bareiss`
(`LEAN_PRODUCT.md`). It also found that the kernel checks `checkLowest` and `pairOK` of
`CertifyCore/Kernel/Defs.lean` accept an asymmetric matrix and a zero vector, which `cecheck` rejects; no stored
certificate is affected, and adding the two tests to the kernel checks is open. nanoda could not finish
`npz_S2` and `npz_theorem1` under the limit of 4096 MiB.

Branch `fix/records-3.4` (3.4.0) closes the item of the kernel checks: `checkLowest` tests exact symmetry of the
decoded matrix and `pairOK` the length and a nonzero squared norm of each vector, the refinement theorems lose the
two hypotheses, and `CertifyCore/Kernel/Controls.lean` holds an asymmetric matrix and a zero vector that the checks
of 3.3.1.dev0 accepted and the new ones reject. The project built on the Linux host on 3 December 2026 at d0ff608
with exit 0 and an axiom audit without other axioms (`docs/lean/LEAN_PRODUCT.md`, section 3); nanoda was not rerun,
so `npz_S2` and `npz_theorem1` stay where they were.

On the side of scale, the worker pool of D-04 was measured on 22 and 27 November 2026 on 16 pinned cores of a shared
Linux host (`docs/results/RESULT_d04_speedup.md`, two runs, each configuration once per run): on eleven sector claims
of the chain of 16 sites it gives a speed-up of 1.77 with 2 workers and 2.75 with 8 (second run: 1.77 and 2.80),
bounded by the longest claim, and the certificates equal the one-worker ones. The
thresholds of the performance tests (`pytest --perf`) were not tried on an idle machine; the baseline is to be recorded
again on an idle machine, since the 3.2.2 and 3.2.3 runs shared the machine with other work. One comparison at a
relative tolerance of 1e-12 in `tests/test_whole_spectrum.py` failed once on the loaded machine and passed when run
again, which marks it as a test that can fail by chance.

Branch `fix/records-3.4` (3.4.0) closes the item of that comparison and the item of the baseline. The
comparison involves no iterative solver; the dense products of OpenBLAS change with the thread count (up to 2e-19
from the recording with 1 to 8 threads), which a relative-only 1e-12 comparison does not cover and explains its one
failure; the 1e-16 absolute term added later was fitted to the 2.9e-17 seen across stacks and passes at every thread
count tried. Neither margin was derived. The tolerance is now derived from the bound of Theorem 1: twice the norm of
the entrywise error bound of the residual plus 1e-12 relative, 68 to 5100 times the old one. Where the limits of
`pytest --perf` come from is documented (`docs/results/RESULT_perf_baseline_3.4.md`: round margins set in 3.3.0, a
baseline copied from the 3.2.1 run); on the loaded Windows machine on 8 December 2026 three
of the four points took 2.6 to 3.6 times the baseline and failed the time limit. The baseline on four pinned cores of
the Linux host was recorded on 9 December 2026 (`tests/fixtures/perf_baseline_linux.json`, the smallest of five runs
per point) and five checks against it passed: three idle, one with a busy loop on each core (at most 0.80 of a time
limit) and one against the Windows baseline (`docs/results/perf_linux_20261209/`). The limits were checked against
it but not re-derived from its spread; they stay the round margins of 3.3.0.

## Non-finite claimed values in certificates

Since `fix/small-followups` (November 2026) a claimed value with a non-finite real or imaginary part is a non-finite
value at every entry point: S2 and the exact re-checks are INCONCLUSIVE ("claim contains non-finite values"). Three
things remain open. For a claim with eigenvectors, S3, S4 and S8 give `NEEDS_EIGENVECTORS` with the reason "the claim
has eigenvalues only", which is not true of such a claim; closing it needs a reason code (`scope.REASON_CODES`,
`docs/SCOPE_MATRIX.md`). A certificate whose claim holds a non-finite value does not load under the default schema
validation, because the items of `claim.eigenvalues` are plain numbers in schema 2.1; and a certificate with an
enclosure of method `existence-only` (claimed vectors scaled by about 1e-170 or 1e155) does not either, because the
method enumeration lacks that value. Both were so before the branch, and both are schema decisions
(`docs/SCHEMA_RFC_PROCESS.md`). Until they are made, such certificates are read with
`Certificate.load(path, validate_schema=False)`.

The record of dropped finite imaginary parts (`dropped_imaginary_parts`) is made by `certify`, its two wrappers and the
sector composition and, since the changelog section "Dropped imaginary parts: records at the remaining entry points", by
`certify_generalized` (in the claim of its record), `exact_recheck_lowest`, `exact_recheck_sector_lowest`,
`exact_eigenpair_radii` and `corroborate` (in their result) and the ALPS reader (`read_alps_spectrum`,
`claim_from_alps`). The functions that return numbers only (`enclose`, `residuals`, the Ozaki residuals,
`arb_residual_radii`, `spectrum_invariants`) make no record; a direct call with complex values gets numpy's
ComplexWarning, as in 3.x. `write_bundle` (a bundle holds the real parts only) still drops such parts without a record;
a bundle manifest field would close that, which is a schema decision (`docs/SCHEMA_RFC_PROCESS.md`).
`tests/test_dropped_parts_records.py` keeps this list complete.

Branch `fix/records-3.4` (3.4.0) closes the first item and the bundle part of the last, and leaves the schema items
to `docs/rfcs/0001-schema-2.2.md` (status proposed; by the decision of 8 December 2026 it is announced with 3.4.0 and
decided for 3.5.0, with its reference implementation on branch `feat/schema-2.2`). S4, S8 and, for a `lowest` or
`all` claim, S7 of such a claim are NOT_CHECKED with the existing code `NOT_APPLICABLE`, which is true of it; S2, S3
and S6 stay INCONCLUSIVE without a code (S3 had in fact no code before either). The certificate stays 2.1, so a
certificate with a non-finite claimed value or an `existence-only` enclosure still does not load under the default
validation, nor one with an `estimate` enclosure, an `"inf"` accuracy target or a null norm bound (found to fail 2.1
too): a known issue of 3.4.0 (`docs/limitations.md`), read with `validate_schema=False`. The producer bundle gains
the field `dropped_imaginary_parts`, which `write_bundle` writes and `read_bundle` passes on.

## Packaging

The `test` and `dev` extras of `pyproject.toml` do not list mpmath, although four test files use it for
high-precision references (`tests/test_entanglement.py`, `test_nonhermitian.py`, `test_proofs_props.py`,
`test_thermo.py`) and skip those tests without it, so an install with `pip install .[test]` runs fewer tests. The
container recipes install it. Adding `"mpmath>=1.2"` to both extras is open.

Branch `fix/records-3.4` (3.4.0) adds `"mpmath>=1.2"` to both extras. The container recipes install the whole `test`
extra now (hypothesis was missing from both), CI installs `.[all,test]` (the `all` extra lists neither mpmath nor
hypothesis), and `tests/test_packaging.py` checks the three. The conda recipe `packaging/conda-forge/meta.yaml` runs
no tests of the suite and needs no change for this; its version line still says 3.1.0.

## Follow-ups of round 8 of the review (27 November 2026)

Two items of round 8 are left for later. Part A of `docs/proofs/verify_C-07b.py` checks the M5 enclosure on tilted
vectors; a control that isolates the rounding term (exact eigenvectors, s = eta = 0, the rounding term removed) needed a
separate oracle for the floating-point products. Resolved on `fix/numerics-3.4` (2026-12-08): part R of the script takes
H as a direct sum of 4 × 4 blocks diagonalised by the Hadamard or Fourier matrix, so that its eigenvectors (entries
±1/2, ±i/2) are exact binary64 vectors, with s = eta = 0 and O scaled down to 2⁻⁵³⁰, and computes the exact moments in
Fractions with no floating-point product; every exact moment lies in its interval, and with the rounding term removed
the interval misses it in 717 of 755 moments (`docs/proofs/runs/verify_C-07b_r15.txt`; since round 15 also two graded
controls: with the rounding term halved it misses in none of 755, and at O near 2⁻⁵³⁰ without the additive parts of the
term in 186 of 186). Since 3.3.1.dev0
`spectral_bounds.distribution_bounds` compares the `record_sha256` of a record whose M5 is CERTIFIED with its body and
refuses a changed record; `check_record=False` is the entry for negative controls that change intervals on purpose.

## Follow-ups of round 9 of the review (28 November 2026)

`enclosure._cluster_bound` formed the square of the Frobenius bound of the stored vectors with the library power
(`fro_upper(Xg) ** 2`) under an `up`, which covers it as long as the power is within about one ulp. Since 3.3.1.dev0 it
is a product, `xf * xf`, as in `moments._gram_defect_bounds` since 3.3.0, and so are the squares of the same form in
`compose.certify_low_energy`, `sectors.audit_sector` and `sectors.audit_label`. On the Windows workstation the library
power was one ulp off the correctly rounded square in 2 of 2000 random cases, so certificates on these paths can change
in their last bits. Two powers under an upward rounding remained, in `eigenspace.certify_quantum_numbers` and in
`variational.py`. In the bound of the S4 quantum numbers, `up(2 sin_theta^2 S + (2 kappa + kappa^2)(1 + eta) S + rnd)`,
`kappa = 1/sqrt(1 - eta) - 1` was evaluated by round to nearest with cancellation: for eta below 2^-54 the computed
kappa was 0 while the exact one is about eta/2, and in general it was short by a few u in absolute terms, which a
relative factor cannot cover; and the path of the kappa term had seven operations (ten with those of kappa), among them
the library square of kappa, whose error has no established bound, under one `up` that covers about six roundings. The
round-12b readings found no input with a wrong bound: the allowance `rnd` (documented for the eigensolver, 10 g^2 u S)
carried the shortfall, with a thin margin in the smallest case (a shortfall up to about 3.5 u S against an allowance of
16 u S for g = n = 1). Since 3.3.1.dev0 the bound is evaluated upward (`eigenspace.quantum_number_bound`): 2
kappa + kappa^2 is formed as eta/(1 - eta), which equals it, and every operation takes one step outward; in
`variational.py` the denominator `(xl - e) ** 2` of the Lemma 5 term is formed from `sub_down` and a product bounded
below. The account is `docs/proofs/s4_quantum-numbers.md` (new mathematics, UNVERIFIED until Sarang's check, D-12; its
independent re-derivation is recorded in `docs/proofs/VERDICTS.md`). Round 13 of the review noted what remained outside
that account: the label decision after the bound (`bound < half_gap`, `|snapped - est| <= bound`) used differences and
`est / lattice` rounded to nearest, exact for the lattices 1/2 and 1 and the S(S+1) values the library passes but not
for a general lattice or general allowed values; the commutator bound of `commutator_bound` (Lemma 5 (a) of E-07) kept
one guard over relative errors, which does not cover a product |H||S| in the subnormal range; and both label corollaries
(S4 and C-12) assumed the part of the no-underflow hypothesis that the scan of S and the cluster vectors does not see.
Resolved on `fix/numerics-3.4` (2026-12-03, `docs/proofs/labels_underflow.md`, UNVERIFIED, D-12): the decision is made
in exact rational arithmetic for any lattice or values (Lemma X; the records of the library's lattices and values are
unchanged, except that a label 0 is written as 0.0 where 3.3.1 wrote -0.0),
`commutator_bound` is evaluated upward with an additive term per product and is +∞ for inputs that are not
exactly Hermitian or products that are not finite (Lemma K), and the formation lemma suggested by reviewer C in round
14 is proved (Lemma F: with every nonzero component of S at least 2⁻⁹⁰⁰ in modulus and M̂ finite, the unused part of
the rounding term covers the products that underflow, for vectors of any magnitude; the cluster vectors are no longer
scanned). The eigensolver allowance 10 g^2 u ||S|| stays an assumption on LAPACK.

Open (found by the independent re-derivation of `labels_underflow.md`): the complex constant 2γ_{k+4} of `gamma_dot`
for an inner product of k terms holds when the BLAS forms each complex product and then sums (or accumulates the four
real sums separately), with the constant √2γ_{k+1} (Assumption C of `labels_underflow.md`), but not when it evaluates
each component as one chain of 2k real multiply-adds (√2γ_{2k}, above 2γ_{k+4} for k ≥ 10). The library does not
check the order; every complex inner-product bound that uses `gamma_dot` rests on it (Lemma 5 of E-07, whose statement
that the two products of (b) compose to γ̇_{w_S+n} needs it for complex data, Lemma E of `s4_quantum-numbers.md`,
Lemma D of `c12_labels.md`, Lemma 3 of C-07, Lemma 7 of C-07b and the bounds of INT-05). It is now stated as an
assumption where it is used; a probe of the BLAS at run time, or a constant valid for every order, would remove it.

The moments kept the no-underflow hypothesis for their intermediate quantities (`docs/limitations.md`) until 3.3.1:
the scan of the bounds on ‖H‖ᵏ in M1 (3.3.0) was a partial proxy, and `tests/test_underflow_observations.py` recorded
three regimes in which inputs that pass every scan made quantities of the M1 and M5 bounds subnormal while every exact
moment stayed in its interval. Resolved on `fix/numerics-3.4` for M1 and M5 (2026-12-03,
`docs/proofs/moments_underflow.md`, UNVERIFIED, D-12): every bound is evaluated one step up per operation, each
application of O, H and of the Chebyshev step carries an additive term for the products that underflow, the projector
term and M_norm_upper are formed by `mul_up`, the scan of the h_k is removed, and the three regimes are instances of
Lemmas M1 and M5. Open: M2 and M3 keep the hypothesis for their intermediate quantities, and the scan of the inputs
checks it only in part (O = 2⁻⁶⁰⁰Ô passes the scan while the entries of the formed O² underflow, and the code applies
relative widenings to quantities that can then be subnormal or zero); the scan also makes M1 and M5 INCONCLUSIVE where
their proofs would not need it (conservative).

Resolved in round 16 (2026-12-08, 18e18f7, 4af383a and 835f3e9; found in round 15b by the third independent
re-derivation of `docs/proofs/labels_underflow.md`, remarks R-1, R-5 and R-7 of
`docs/proofs/independent/labels_underflow_r15b.md`): Appendix A is corrected for entries of any magnitude (the
correction of 2026-12-08 in `docs/proofs/appA_model-shift.md`, Lemmas A1′ to A3′; `_builder_shift` keeps the value of
3.3.1 bit for bit where the product of the row and column sums is a normal number and the additive terms lie within
its slack, and adds them otherwise), the leak of `build_bitwise` is at least 2⁻¹⁰⁷⁴ for a leaving contribution of any
size, and S1 tests that the declared model is Hermitian (Hypothesis H). Open conditions of Hypothesis H, where S1 does
not test it: above `Options.exact_max_dim` states a departure below 2Δ_builder, and every departure when Δ_builder is
+∞; the paths without a stored reference (D-02, and the matrix-free reference above `reference_max_dim`); the sector
path when the caller supplies the full reference; `compose`, `variational` and `sweep`. The leak (leak = 0) is not
tested on the same paths without a stored reference, nor in `compose`, `variational` and `sweep`, and on the sector
path with a full reference supplied by the caller neither the leak nor that this matrix is CERTIFY-ED's build is
tested (found by further re-derivations: remark R-4 of `docs/proofs/independent/appA_model-shift_r16g.md` for the
paths without a stored reference, R-20 of `appA_model-shift_r16f.md` for `compose`, `variational` and `sweep`, R-2 of
`appA_model-shift_r16i.md` for the reference supplied by the caller; they predate the branch; kept as an open item and
as a limitation of 3.4.0 in `docs/limitations.md` by the ruling of 2026-12-08). In `compose` and `variational` the
arithmetic model (gradual underflow, round to nearest) is not probed, and `compose` does not scan its build shift
against 2⁻⁹⁰⁰. Resolved on
`fix/review-dec22` (23 December 2026): every path of S1, `compose`, `variational` and `sweep` test Hypothesis H and the
leak from the terms of the spec (`certify_ed/declared.py`, Lemmas H1 and H2 of `docs/proofs/appA_model-shift.md`), the
caller's full reference is no longer accepted by `check_model_fidelity` and its distance from the build is added in
`compose`, and `compose`, `variational` and `sweep` probe the arithmetic (`09_found_by_the_review_of_december_23.md`).

Open (found in round 16 by the second independent re-derivation of `docs/proofs/appA_model-shift.md`, remarks R-10 and
R-11 of `docs/proofs/independent/appA_model-shift_r16.md`; they predate the branch): step (v) of E-05 (`variational`)
applies Weyl's inequality to the build H_ref, which need not be Hermitian, so its eigenvalues are not controlled by
the shift; the bounds of V1 and V2 can be taken for H_spec directly (‖(H_spec − θ)ψ‖/‖ψ‖ ≤ r + σ for real θ), V3
(Temple) needs a new argument, and `variational` does not check the leak. `sweep.h1_norm_bound` uses ‖·‖₂ ≤ ‖·‖∞ for
the stored H1, which holds when H1 is exactly Hermitian as stored; otherwise max(‖·‖₁, ‖·‖∞) is needed. Moved to the
proofs track (`docs/d62-proofs`) by the ruling of 2026-12-08.

Resolved in round 16 (ruling of 2026-12-08; found by the third independent re-derivation of
`docs/proofs/appA_model-shift.md`, remarks R-11 and R-13 of `docs/proofs/independent/appA_model-shift_r16b.md`; it
predated the branch): a model shift that is not finite makes S1 INCONCLUSIVE (NONFINITE_BOUND, the shift named),
`certify` takes the shift as +∞, so that no statement that rests on S1 is CERTIFIED (S2 also not against an accuracy
target of +∞), and the exported radii are +∞, also for a sector lift shift that is not finite;
`crossings.level_interval` refuses them and the sweep forms no tube from them (tests in
`tests/test_model_shift_underflow.py`).

Open (found in round 16 by further independent re-derivations of section 1 of `docs/proofs/appA_model-shift.md`,
remark R-4 of `docs/proofs/independent/appA_model-shift_r16d.md` and R-7 of `appA_model-shift_r16e.md`; it predates
the branch): when a probe of the floating-point environment fails, `certify` makes the CERTIFIED statements
INCONCLUSIVE at its end, after it has formed them, but the records formed with them (the enclosures, the Kato-Temple
bounds, the gap, spectrum and truncation records, the exported arrays) stay in the certificate. A remedy is to
withdraw them, or to mark them as resting on the failed probe. Resolved on `fix/review-dec22`: the
records formed with the statements are withdrawn, with the reason.

Open (found in round 16 by the thirteenth and fourteenth independent re-derivations of section 1 of
`docs/proofs/appA_model-shift.md`, `docs/proofs/independent/appA_model-shift_r16l.md` and `appA_model-shift_r16m.md`;
it predates the branch): S4 grows its cluster bounds with the model shift (ρ by 2.5 times it, ε by lip times it, after
Theorems 2′ and 4 for the operator used), an argument that is only in a comment of `certify`, with the unstated
hypothesis √(1 + η) + δ < 2.5; it has no derivation document. Its rounding is covered (at most seven relative
roundings under `up` for normal operands). The declared-model case of Corollaries S4′ and C12′
(`docs/proofs/labels_underflow.md`) and section 1 of `docs/proofs/appA_model-shift.md` rest on this statement
(reviewer A, round 15b; ruling of 2026-12-08): until it is derived, it is to be named under "rests on" in their status
lines (D-62), and the proofs track (`docs/d62-proofs`) carries it there. Resolved on `fix/review-dec22`:
derived as Lemma S of `docs/proofs/thm6_projector.md` and formed by `eigenspace.shifted_cluster_bounds`.

Open for 3.5.0 (reviewer A, round 15b, finding A F31b-2; ruling of 2026-12-08; it predates the branch):
`certify._builder_shift` takes its branch (c), the expression of 3.3.1, whenever the product fl(r̂ ĉ) of the row and
column sums is not finite, and so returns +∞ where r̂ and ĉ are finite but their product overflows (couplings of size
about 10¹⁵⁴ and above; a Heisenberg chain of 6 sites with couplings scaled by 10¹⁵⁴ or 10¹⁵⁵), although the form of
its branch (b), G·√(r̂ + X)·√(ĉ + X) + E, is finite there. This is a loss of use, not of soundness: with the shift +∞,
S1 is INCONCLUSIVE (NONFINITE_BOUND, round 16b) and no statement that rests on it is CERTIFIED. A remedy is to take
branch (b) whenever r̂ and ĉ are finite and fl(r̂ ĉ) is not, keeping 3.3.1 bit for bit wherever the product is finite
and normal; only records whose shift is +∞ today would change.

## Follow-ups of round 19 of the review (8 December 2026)

The scope block of a certificate body and one summary depend on the hash seed of the Python process, so the same
call can give different body hashes in two processes. `presets.resolve_selection` closes the selection over
dependencies by iterating over a set: with `only`, the statement named in `in_scope[].implied` is the first one met
("required by S4" under PYTHONHASHSEED 0 to 2 and "required by S3" under 3 for S2 with only S3 and S4), and with
`skip` the list in the summary of DEPENDENCY_NARROWED depends on which statement was removed first ("needs S2, S3,
which is not selected" for S4 with S2 skipped under seed 0, "needs S2, which is not selected" under 1 to 3).
Reviewer B found this at main (not caused by `fix/records-3.4`): without a fixed seed two runs of the grid of the
differential check differ in 220 of 1628 keys (132 scope blocks, 88 dependency summaries). The fix is to iterate in
statement order (`ORDER`) where `implied` and the dependency list are built and to test the result under several
seeds; it changes the recorded text of some bodies and is left for a later release. Until then a comparison of bodies
across processes sets PYTHONHASHSEED.

The structural check of the 2.1 schema file (`tests/test_records_3_4.py`) assumes that an added property names a key
no 3.3.0 writer emitted; a stored certificate written from a spec without a producer matrix (S1 evidence with
`operator_source`) is to be added for 3.5.0, so that such keys are exercised (reviewer C, round 19).

## The proof-gap track of 3.4.0 (8 December 2026)

Branch `docs/d62-proofs` completes the ten GAP and ERROR rows of `docs/proofs/VERDICTS.md`: the proofs of C-04, thm1,
D-02 and int05 (upper moduli and the overflow case), E-07 (Lemma 1′ and the model shift), E-05 (Lemma 3 (v) for the
declared model directly, with r ≥ r_stored + σ) and E-04 (Lemma 3 for eigenvalue branches, Lemma 3′ with the affinity
defects, the crossing statement, Bound (i), the hypothesis of Lemma 4 and the sector family of Hermitian parts, with
five changes in `certify_ed/sweep.py`), and re-derives the resolutions of fp_modulus-up, s4 and c12. Each completion
and each resolution has a re-derivation written before the completed proof was read, an adversarial script and a run
record; the verdicts are in the rows. `docs/proofs/C-07b_spectral_bounds.md` and `docs/proofs/D-03_ozaki_draft.md` now
have independent re-derivations (both AGREES-WITH-REMARKS; for D-03 after the stored `upper` of Theorem R was rounded
up in `certify_ed/ozaki.py`), so the two paragraphs above that say otherwise describe the state before this branch.

Decision D-62 was adopted on 3 December and entered in the decision log on 8 December, on the branch docs/d62-adopt,
which is to be merged before this branch. Review round 17 of this branch (head 65fed71) ended with one APPROVE and two
REQUEST_CHANGES verdicts, so no document of the branch has the status of D-62 yet. As of 8 December, eleven of the
twelve derivation documents that the branch changes state in their Status line, in the form of D-62 as amended on the
branch docs/d62-adopt (d4dcfcf), that legs (1) and (2) hold: a run record of the verify script made by
`tools/run_record.py` at 1e0fff0, 06d6731 or 92e94b3, commits whose content and mapped functions equal those of the
head for that document (command, commit, exit status, the result with every counted negative control detected, and
fingerprints of the script, of the content of the document and of its mapped functions), the chain of independent
re-derivations with the commit of the content each covered, the last one at the content of the head, and the statements
without a negative control named with their reasons as machine-check exceptions; leg (3) awaits round 17b.
`tests/test_d62_records.py` checks each such line against its record, the fingerprints of the tree and the VERDICTS
row, and accepts the status phrase of D-62 only in a Status line of the form the decision gives whose round is listed
in `docs/proofs/REVIEW_ROUNDS.md` with three APPROVE verdicts. A further re-derivation of 8 December found the general
sentence on trees of the corollary of `fp_modulus-up.md` false as closed in 074da9b (a count taken along one path fails
for a product of two compound factors, with an exact instance); the count is now defined recursively, its re-derivation
agrees, and since round 17 `verify_modulus-up.py` checks it. Lemma U2b of `int05_underflow.md` (2026-11-21) now has its
independent re-derivation (AGREES-WITH-REMARKS), and the corrected stored `upper` of D-03 has one (AGREES). In E-04 a
crossing interval is now given only where the ranks of both eigenvalues are certified on the two runs and between them;
otherwise the record lists the interval under `crossings_withheld` with the reason.

Still open after the branch as of 8 December (the Stage 2 paragraph below supersedes what this paragraph and the one
above say on c12 and on the evidence commits): `c12_labels.md` stays UNVERIFIED (D-12), since the no-underflow
hypothesis INT-01 for the products formed later (the label matrix of C-12, the iterates of M5) is checked by the 2⁻⁹⁰⁰
scan only in part; the markings UNVERIFIED (D-12) in the headers and dated corrections of the changed documents are
left to the relabelling after the merge; the code of E-04 does not check negative or non-finite defects in a scan
record built by hand; `C-07b_spectral_bounds.md` has sections 1 to 3 only. In the final runs of the re-derivations two
counted negative controls detected nothing and one fell short: `u3_no_T_N` (0 of 9 768) cannot fire as written, since
it removes T_N from the lower bound only where the computed norm is already below the exact one, and T_N is covered
since round 17 by two controls of `verify_int05_underflow.py` (50 of 50 each); `NC-B2′` (0 of 4 000) is left open by
the re-derivation of s4 (the sampler may not reach the tight corner; no counterexample); `u5_old_norm2_lower` was
detected in 9 of 100 cases. The two E-05 controls of the completions script without σ in r (0 of 160 each) are
informational since round 17 (each single edit keeps slack to first order), and `verify_E-05.py` now detects the edit
that removes both σ terms (66 of 66). The run records say so.

Round 17, item 1 (8 December): the changes made after the last re-derivation of each document (the round-17 content of
E-04, E-07, D-03, fp_modulus-up and s4, and the helpers and constants added to every code mapping at 83b6907 and
b1e3e76) were re-derived; the results are in the last sections of the independent documents and in the VERDICTS rows,
with records of the five scripts in `docs/proofs/runs/adversarial_round17_*.txt`. Four findings led to changes that
were re-derived again at 06d6731 or 92e94b3: hypothesis H-cdot on the complex inner products of the kernels is now
stated in C-07b and E-05 (the complex constant of `gamma_dot` dominates Higham's bound only under it); the proof of
Lemma 4 of E-04 charges the product roundings of `term_norm_bound` to the slack of `inf_norm_upper`; every product and
the quotient of `sin_theta_davis_kahan` take one step outward, since the bound was 0.0 where s_DK lies below the
subnormal range; the Code paragraphs of thm1 and int05 no longer say that the bounds contain every constant of fp.py.
One reported ERROR against (Λ5′) of thm1 was withdrawn by its re-derivation as an algebraic error of that leg. Open for
round 17b: H-cdot is assumed and not checked by the package; C-07b counts the headroom of `fp.up` without stating that
its arguments are normal numbers; whether `invariants.spec_invariants` counts the roundings of the products formed in
`_site_factors`; section 1 of int05 does not say that the two routes of `exact_sum` agree; and the machine-check
exceptions named in the Status lines, for which negative controls can still be added.

Stage 2 (9 December): after the merges of integ/final and of main at 81835ab, c2af9f1 and 9eaa775, all twelve documents
of the branch state that legs (1) and (2) of D-62 hold, c12 included, since Lemma F of `labels_underflow.md` replaces
the no-underflow hypothesis INT-01 by a condition the code enforces; the final Status lines wait on
`docs/d62-proofs-final` for round 17b. Open for round 17b: Assumption C (complex data) is assumed and not checked by
the package; S1 does not test Hermiticity on the sector path with a caller-supplied H_full_ref nor on the matrix-free
path, so Hypothesis H of `appA_model-shift.md` is an open condition there; a commutator bound given by the caller to
the label checks is tested for sign and real type only; no test reaches g < 2²⁴ of S4 and Lemma D; the growth of the S4
cluster bounds with the model shift still has no derivation document and is named under "rests on"; and the open
conditions and machine-check exceptions that the final Status lines name.

Stage 3 (9 to 12 December), the answer to review round 17b: four changes of the code. `sweep.affinity_defect` bounds the
modulus of each coefficient residue from above without squaring it, so a residue below about 2⁻⁵³⁷ no longer counts as
0, and `sweep.matrix_affinity_defect` adds 3 u_min per stored entry for the products of the blocks that underflow; the
adapter of a matrix-free operator keeps the width W − 2 of `D-02_matrix-free.md` also for complex spin-1 strings with x
and y letters, where the count of the spec branch was smaller; the corners of `enclosure.rayleigh_interval` step outward
by 8u, which the rounding count of Lemma 3 of `E-05_variational.md` needs; and the S1 assumption string of the
matrix-free path names the hypothesis H-uf of D-02. Each document names, under "rests on", the statements of other
documents that it cites by label (Theorems 2, 2′ and 8, Corollary 5, Proposition 15, and Theorems 4 and 6 and
Proposition 7 of `docs/theory.md`, which have no derivation document), and `tools/run_record.py` checks a cited label
like a named file. New open conditions: no underflow of the products of C-04 and of the matrix-free passes of D-02,
gradual underflow in the kernel threads for D-03, and the bounds a caller supplies to C-07b. Eleven documents have new
evidence commits (24b72fa, E-05 at d9cce03) with run records and further re-derivations; s4 keeps 3cd2d34. Round 17b
ended with no document approved by three reviewers and did not carry leg (3) for any document, since its reviews read
the mapped functions in part; round 17c reads every document and its mapped functions in full, and the final Status
lines wait on `docs/d62-proofs-final` for it.

Stage 4 (12 December), the answer to review round 17c: two changes of the code. `sweep.affinity_defect` and
`sweep.matrix_affinity_defect` use the exact spacing c_{k+1} − c_k (a dyadic rational) of the interpolants F_k in
place of its binary64 rounding, whose error had made the tube miss λ(F_0) by about 4·10⁻¹⁷ (reviewer A); the block
defect adds |Δc − fl(Δc)|·‖H₁‖ and refuses a block that is not exactly Hermitian. `variational.gap_from_certificate`
accepts a certificate only of the operator of the record (the same matrix hash, or for a spec operator the same spec
hash, the whole space and radii of the declared model, with the model shift subtracted from ρ for a stored matrix);
before, a certificate of another matrix of the same dimension gave V3 CERTIFIED with a false bound (reviewers A and C).
The documents that map the changed functions (E-04, E-05, fp_modulus-up and s4_quantum-numbers, the last through
`certify_variational`) have new evidence commits, run records and re-derivations and wait for round 17d.

Open for 3.5.0 (reviewer B, round 17c): `tools/run_record.py` checks the 'rests on' field against the documents the
content names; a document that a mapped function cites in its docstring or in the comments above it (for example
`fp.umin_term`, Lemma A of `labels_underflow.md`, which E-04 uses) is not seen. The tool should scan those docstrings
and comments and treat each name like a name in the content (named under 'rests on', declared as a user, or with the
final status). For this round the scan was made by hand for the twelve documents of `docs/d62-proofs`: E-04 and E-05,
whose evidence is renewed, name under 'rests on' the statements they use that it found (Lemma A of
`labels_underflow.md` for E-04; Lemmas C and N of `s4_quantum-numbers.md` for `fp.upper_float` and `fp.mul_up`, and
Lemma V for E-05); for fp_modulus-up and the other documents it found references of the same kind (`fp.mul_up`, `fp.upper_float`, `fp.lower_float`,
`enclosure.rayleigh_interval`, `certify._subspace_shift`, `certify._cluster_bound`, `_underflow_operands`, the
label functions of `davis_kahan.py`), some of them to documents that use the function rather than prove it; their
classification is part of this item, and no bound of an approved document changes with it.

Open for 3.5.0 (round 17d; none changes a bound, and each change of a mapped docstring or of a verify script renews the
evidence of its document). The docstring of `sweep.affinity_defect` gives as an example a field that enters one
coefficient linearly on a grid of exact binary64 spacings, which is a typical case and not a guarantee (F-3′ of the
re-derivation at bba2abe, reviewer B F17d-2). Part K of `docs/proofs/verify_E-04.py` should compare an interior grid
point with the eigenvalues of the left interpolant, count a raised error as a violation and assert its number of
checks (reviewer A F17d-A-1, reviewer B F17d-3), and `tests/test_sweep_e04.py` should pin the size of the remainder
term with a block whose exact defect is positive (reviewer C F38-C-38). The docstring of
`variational.gap_from_certificate` should name the S1 requirement, and its reasons should name the condition that
failed (F1 to F3 of the re-derivation of E-05 at 3f7d41b, reviewer C F38-C-39); a certificate whose model shift is not a
number should be refused rather than raise, and a test should cover a sector certificate (reviewer B F17d-6, F17d-7).
`tools/run_record.round_documents` splits a row that names a part of a document ('E-04_parameter_intervals (sections 1
and 3)') into names that match no document; REVIEW_ROUNDS.md should say how a part is written and the tool should read
it (reviewer A F17d-A-2). Section 3 of `fp_modulus-up.md` gives the count of the moduli in
`tests/abs_audit_allowlist.txt` of 18 November (157; 192 at 3.4.0) without its date (reviewer C F38-C-40).

Closed in 3.4.1 for the repository (rehearsal of the 3.4.0 evidence run, 12 December, and the 3.4.0 run): when E6
aborts (its unmutated suite failed in the copy), its record has no summary, and `experiments/make_numbers_apps.py`
stopped with KeyError 'summary' instead of reporting a CHECK FAILED for E6. In 3.4.1 it reports the failed check with
the reason the record gives, and E6 records and names the first failing test of an aborted baseline. The cause of both
aborts, nine tests that need a git checkout and failed in the copy, which has none, is closed in 3.4.1 as well
(`docs/results/RESULT_evidence_run_3.4.0.md`). The paper's `paper/make_paper_numbers.py`, which is not part of the
package, had the same KeyError; its repair is commit 015ada0 on the paper branch (`docs/paper-int`).

Open for 3.5.0 (found while the paper was moved to 3.4.0, 16 December; completed in review round 24): `docs/theory.md`
has no statement numbered Theorem 4 in any version (its numbering runs Theorem 3, Lemma 4, Corollary 5), yet a Theorem
4 of `docs/theory.md` is cited for the containment of a cluster's eigenvalues in J = [a − ε, b + ε], or for the growth
of the S4 cluster bounds with the model shift ("Theorems 2′ and 4"), in these places: the Status lines of C-04, C-07b,
E-07, c12_labels and s4_quantum-numbers, five documents with the status of D-62; the content of c12_labels (sections 1
to 3), labels_underflow and appA_model-shift; the rows of appA_model-shift, C-04, E-07, s4_quantum-numbers, c12_labels
and C-07b in `docs/proofs/VERDICTS.md`; three comments of `certify._certify`; `docs/schema.md` (the field
`eigenvalue_bound`); the docstring of a test in `tests/test_davis_kahan.py`; the list `THEORY_ONLY` of
`tools/run_record.py`; the independent re-derivations `independent/c12_labels.md`, `independent/E-07_davis_kahan.md`
(which also names a Proposition 1 of `docs/theory.md`, which has none) and `independent/appA_model-shift_r16k.md`,
`_r16l.md` and `_r16m.md`; the items above on the growth of the cluster bounds and on the gate's list; and the
introduction of the 3.4.0 entry of the CHANGELOG. The containment is true: the cluster radius is min(ρ, ε*), so it
follows from Theorem 2 of `thm2_polar-factor.md` (UNVERIFIED) and Theorem 2′ of `thm2prime_eps-star.md` with the count
of S3. No event that ends a status under D-62 has occurred (nothing changed and there is no counterexample), so the
five statuses stand; but their "rests on" fields name a statement that does not exist in place of the ones used, and
those of C-04, C-07b, c12_labels and s4_quantum-numbers do not name Theorem 2 of `thm2_polar-factor.md` (only E-07
does), so they meet the "rests on" clause of D-62 to the letter only once corrected (reviewers A and B, round 24;
rounds 17c and 17d missed it). What a correction costs: the Status paragraph is not part of the content of a document,
so the Status lines of the five can be corrected without ending their status, through a review round; the content of
c12_labels cites Theorem 4, so correcting it ends that status until it is renewed; the three comments lie inside
`certify._certify`, which C-04, E-04, E-07, c12_labels and int05_underflow map, so correcting them ends those five
statuses, E-04 and int05_underflow included; and "Theorem 4" can leave `THEORY_ONLY` only together with the content of
c12_labels. The corrected fields name Theorem 2 of `thm2_polar-factor.md` and Corollary 5 of `cor5_pairing.md` (both
UNVERIFIED), each at its evidence commit, Theorem 2′ of `thm2prime_eps-star.md` and the count of S3.
`tools/run_record.check_rests_on` should then require that each label of `THEORY_ONLY` is a statement of
`docs/theory.md` (reviewer C, round 24). The fix of c12_labels and of the comments is planned with the next evidence
of c12_labels, C-04, E-04, E-07 and int05_underflow. The Theorem 4 of E-02_non_hermitian is that document's own and is
not meant.

Open for 3.5.0 (round 24, the scripts around E6; none affects a number of a complete run): the E6 record does not hold
the summary line of the baseline, so it does not show which suite decided the kills (in a copy without git fourteen
tests that need git skip), and no test covers the abort path with a replaced `run_tests` (reviewer C F24-C-6,
F24-C-12); `experiments/make_result_candidate.py` prints a score of 0.000 for an E6 record without a summary, which no
run measured, and `experiments/e6_classify.py` and `experiments/figures/fig_mutation.py` stop with KeyError on such a
record (F24-C-7); and in a copy of the tracked files that lies inside another git checkout,
`provenance.source_fingerprint` runs `git ls-files` in the outer repository and returns the hash of an empty list and
the outer commit instead of None (F24-C-9; the marker of `tests/test_d62_records.py` compares the top level with the
root and is not affected).

Open for 3.5.0 (round 24, `experiments/compare_runs.py`): the rule that classes a different memory figure in the reason
of a NOT_CHECKED S3 as explained does not cover the S8 summaries, which carry the same text, so the comparison of the
3.3.0 and 3.4.0 runs lists four of them as MISMATCH; and the radius printed in the reason of E1's F8 depends on an
`eigsh` result with `tol=1e-4` that varies from one process to the next, so that leaf should be classed as
sample-dependent (`docs/results/RESULT_evidence_run_3.4.0.md`).

Open for 3.5.0 (release review of 3.4.0, round 23): the assumption strings and comments of the code still read
UNVERIFIED (D-12) for documents that have the status of D-62 in 3.4.0 (for example `spectral_bounds.DERIVATION`, named
in the assumptions of every M5 and M6 statement, for C-07b); they claim less than the status, and a change of a mapped
function ends the evidence of its document, so the relabelling waits for the next evidence of those documents. The
header line of `docs/project/CODE_INDEX.md` names the commit it was written from, so `make_code_index.py --check`
reports "out of date" at every later commit, and in a clone without the default checkout path it stops with "code
checkout not found"; the check should compare the entries and leave the commit out (reviewer A, F23-A-5). The user
documents `docs/limitations.md` and `docs/schema.md` say "since 3.4.0.dev0" or "since 3.3.1.dev0" where 3.4.0 is meant
(reviewer B, F23b-3).
