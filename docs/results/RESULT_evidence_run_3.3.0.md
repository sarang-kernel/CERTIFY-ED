# RESULT: the 3.3.0 evidence run (results/run_full_20261128) and its comparison with 3.2.3

Date: 2026-11-28. Machine: the shared Linux host (Linux 6.17, glibc 2.39, Intel Xeon Platinum 8481C, as the run records
them; Ubuntu 24.04, as the host reports it; 16 pinned cores of 208, nice 10, one BLAS thread per experiment). The
evidence runs of 3.2 were made on the Windows workstation (D-54); this one departs from that because on 28 November the
workstation had 1.5 GB of memory free, while `--jobs 4` needs about 10 GB. Sarang left the choice of the platform open
that day; this is not yet entered in the decisions log, and the departure from D-54 awaits his confirmation. Stack:
Python 3.11.16 (built with Clang 22.1.3, a python-build-standalone build as the host reports it; no build of 3.11.17,
the interpreter of the workstation, was available for the host) with the package versions of the workstation's
environment `certifyed-311`: NumPy 2.4.4 (with the BLAS of its wheel; its version is not recorded by the run), SciPy
1.17.1, python-flint 0.9.0 / FLINT 3.6.0, QuSpin 1.0.1 (quspin-extensions 0.1.8, parallel-sparse-tools 0.2.5), h5py
3.16.0, matplotlib 3.10.9, mpmath 1.4.1; a C compiler (gcc 13.3) is present, so the tests of the C verifier run.
Command: `python run.py --full --with-mutation --jobs 4 --out results/run_full_20261128` from a clean clone of tag
`v3.3.0` = 35760b6 (detached); computational source `ba23c806f5b559f2` at every step (`source_dirty = False`), tests
fingerprint `99820fa5001e5eb5`. The run went from 03:16:43 to 09:49:41 UTC (23 578 s by the manifest); `git status`
showed no change afterwards. Floating-point standard-model probe: holds (nine checks). This is the one evidence run of
3.3.0 (D-44).

## What the run is evidence for

The run reproduces E0 to E10, the experiments of the 3.2 evidence runs, and the test step, at the computational source
of the tag. Every step is ok at one source; no certificate status differs from the 3.2.3 run except twelve statuses of
four E5 rows (seeds at which ARPACK misses a member), whose totals are the same (194 of the 206 status leaves of the
comparison are equal). The absolute outcomes of the soundness experiments are those of 3.2.3: E0 has no violation
(interval, group count, residual bound, inertia); in E1 the correct result F0 is CERTIFIED in every statement, the
planted errors F1 to F6 and F8 to F11b are FAILED, F7 (Lanczos ghosts) gives S2 and S3 INCONCLUSIVE, and F12 (per-vector
multiplet data) is CERTIFIED as designed; in E3 the radius and the Kato-Temple interval contain the exact value in 9 of
9 cases.

The run is not evidence for the statements and paths that are new in 3.3.0, which no experiment of the driver exercises:
the numbers of M5 and M6 rest on `docs/results/RESULT_m6_spectral_bounds.md` and its records (made at development
commits before rounds 8 to 10 of the review, with reruns of the ring check at 35c0156 and a7c8e4c) and on
`docs/proofs/verify_C-07b.py`, rerun at the tag (below); the worker pool of D-04 on `RESULT_d04_speedup.md` (at
f5864761); the GPU products of D-05 on `RESULT_D-05.md` and on the GPU test files and device probe at 3530ce8 (966
passed, 52 skipped, probe holding); the other new paths on their own documents and on the test step. The test step of
the driver records totals only, so its 73 skipped tests are not itemised here; the 13 tests of `tests/test_gpu.py` that
need a device are presumably among them (no GPU library in the run's environment). Whether experiments for the new paths
are added to the driver and run at the tag, which version the manuscript cites, and the verdicts on the ten E6 survivors
that need inspection remain Sarang's decisions (D-12, D-61).

## Steps

| step | status | seconds | records |
|---|---|---|---|
| tests | ok | 621.3 | 2271 passed, 73 skipped, 17 warnings in 617.87s (0:10:17) |
| E7 | ok | 688.5 | e7_exact_benchmarks_20261128_032707 |
| E9 | ok | 1185.3 | e9_pyrochlore_20261128_032707 |
| E0 | ok | 272.5 | e0_verifier_validation_20261128_034653 |
| E1 | ok | 26.5 | e1_failure_matrix_20261128_035126 |
| E4 | ok | 862.9 | e4_workflows_W1W2W3W4_20261128_033836 |
| E3 | ok | 82.7 | e3_tightness_20261128_035152 |
| E10 | ok | 2695.3 | e10_aklt_20261128_032707 |
| E5 | ok | 14213.3 | e5_arpack_multiplet_20261128_032708 |
| E2 | ok | 1454.9 | e2_cost_20261128_072401 |
| E6 | ok | 7134.7 | e6_mutation_20261128_074815 |
| E8 | ok | 145.5 | e8_symveig_comparison_20261128_094711 |
| numbers (provenance) | commit `35760b6988bc53fc9fdbf008b648c3b1ee74f0fb` | | make_numbers.py 79f0c30e9ef9ed16d55342e34b7d6a323050eea7, make_numbers_apps.py e67808a203d0a6c3d2609f7d5b47aff959c97ecf |
| make_numbers_apps.py | ok | | 61/61 checks pass; skipped E6 inspection (10 survivors await a human verdict) |
| make_numbers.py | ok | | 44/44 checks pass |

Step times are those of another machine than the 3.2.3 run and are not a comparison of versions (tests 621 s here,
1138 s in the resumed step of 3.2.3; E5 14 213 s against 42 493 s).

## Comparison with the 3.2.3 run (results/run_full_20261112b, Windows workstation)

`python experiments/compare_runs.py results/run_full_20261112b results/run_full_20261128 <csv>` at 35760b6. Leaves per
class:

| experiment | same | float-differs | stack-dependent | fp-statistic | text-numbers | sample-dependent | explained | timing | missing | MISMATCH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 74 | 0 | 2 | 4 | 0 | 0 | 0 | 4 | 0 | 0 |
| E1 | 124 | 5 | 1 | 1 | 3 | 0 | 0 | 30 | 0 | 0 |
| E2 | 235 | 14 | 21 | 0 | 14 | 0 | 8 | 111 | 0 | 31 |
| E3 | 98 | 89 | 46 | 6 | 0 | 0 | 0 | 13 | 0 | 0 |
| E4 | 112 | 55 | 10 | 7 | 4 | 0 | 5 | 17 | 0 | 1 |
| E5 | 165 | 9 | 0 | 0 | 0 | 212 | 0 | 2 | 0 | 0 |
| E6 | 66 | 0 | 0 | 0 | 0 | 392 | 12 | 2 | 1 | 1 |
| E7 | 320 | 12 | 4 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| E8 | 180 | 1 | 50 | 13 | 0 | 0 | 0 | 35 | 0 | 0 |
| E9 | 794 | 95 | 4 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| E10 | 319 | 14 | 0 | 0 | 0 | 0 | 0 | 11 | 0 | 0 |

This compares two versions on two stacks at once (3.2.3 on Windows with Python 3.11.17, 3.3.0 on Linux with Python
3.11.16), so a difference in floating-point digits cannot be assigned to the version or to the platform from these two
runs; by the rule of D-54, statements must agree and digits need not. Every MISMATCH leaf and every missing leaf is
explained by the platform or by the repository, none by a statement:

- E2 (31 MISMATCH): the fields `memory_cap` of the producer and certifier rows, and the S8 summaries of the rows whose
  sparse LU the memory gate refuses, name the mechanism of the process memory cap: "job object" on Windows, "RLIMIT_AS"
  on Linux, with the memory in use under the cap. Statuses and estimates (18 714 MB, 8 167 MB, 100 733 MB against the
  cap of 4 608 MB) are the same. Of the 8 explained leaves, six are S3 summaries of the same rows that name the cap
  in the same way, and two are summaries of a CERTIFIED S3 that print the point of the inertia count inside the
  certified gap, which depends on the computed eigenvalues (-6.321129354 against -6.32112935, -8.803586128 against
  -8.803586037), with the same counts (5 and 7) and the same gap bounds to the printed digits (the stored bounds differ
  by 4.1e-9 and 9.1e-8 relative); the rule printed for the e2 leaves in the generated list fits the six others only.
  The point square N = 16, J2 = 0.5 reaches the 900 s limit of the full certifier in both runs (its row reads
  'error / error'; S1 and S2 CERTIFIED without S3), so the generated sentence 'identical on 11 of 11 points' counts it:
  10 of 10 points with an S3 outcome are the same. That the generator counts a point without an S3 outcome, and that
  its rules for the explained leaves test the path and not the status, is an open item of
  `experiments/make_result_candidate.py` and `experiments/compare_runs.py`.
- E4 (1 MISMATCH): `settings.memory_cap`, "job object" against "RLIMIT_AS". The 5 explained leaves: two levels of W1
  listed in the other order, and the W4 gap lower bound 0.28704072776169015 against 0.287040727741445 (7e-11
  relative), a floating-point difference: S3 is CERTIFIED in both runs, so the rule printed for this leaf in the
  generated list (a factorization that fits under one cap and not the other) is not its cause here.
- E6 (1 MISMATCH, 1 missing): `copy.files` is the number of tracked files that E6 copies, 942 at v3.2.3 and 1534 at
  v3.3.0 (`git ls-tree` of the two tags gives the same counts); `cleanup.copies` is a key that the 3.2.3 records do not
  have. The 12 explained leaves are the mutation sites per module, which grow with the code, and the three counts
  of the summary.

E6: 64 mutants, 45 killed, 19 survived, 0 timeouts (3.2.3: 37 killed, 27 survived); the classification files 3 survivors
as without effect on statements, 5 as rounding allowances of a worst-case bound, 1 as strict against non-strict
comparison, and 10 as needing inspection, which is why the numbers step skips the E6 inspection (open item: survivor
verdicts). The mutants are drawn from the sites of each version, so the two scores are not a like-for-like comparison
(the 392 sample-dependent leaves).

The ten E6 survivors that need inspection: fp.py 543 `probe_float_environment` (constant 3 -> 4), construct.py 222
`hermitian_part` (constant 0 -> 1), checker.py 541 `certify_by_counts` (And -> Or), certify.py 849 `_edge_count_exact`
(And -> Or), fp.py 597 `_two_sum_seq` (Sub -> Add), certify.py 780 `_certify_window` (And -> Or), eigenspace.py 65
`commutes_signed_permutation` (Sub -> Add), inertia.py 100 `_count_block_diagonal` (constant 0 -> 1), construct.py 140
`_popcount` (constant 1 -> 2), exact_sectors.py 349 `_exact_recheck_sector_lowest` (Add -> Sub). Several are in code
that decides statements; their verdicts are the open item on E6 survivors.

E7: every benchmark CERTIFIED in both runs with the same ground energies; the floating-point radii differ by factors of
0.68 to 3.95, classed as stack-dependent or float-differs. E9: the exact S = 1/2 lower bound -0.5501582988212038 and
the S = 1 upper bound -1.6380246425131773 are bit-identical. E10: the exact quantities are the same; 14 floating-point
leaves differ in their last digits (relative differences up to 2.7e-15); the kernel table of the generated section
lists decorated_honeycomb twice because the script runs that check twice. E5: the 212 sample-dependent leaves come from
the random starts of ARPACK. E8: for the model 2D Heisenberg 4x3 PBC the residual interval of symveig excludes the
reference eigenvalue by 4.44e-14 in this run and by nothing in 3.2.3 (classed float-differs); the intervals of
certify_ed contain the reference in both runs.

## The C-07b check at the tag

`docs/proofs/verify_C-07b.py` with its defaults (60 cases, seed 20261124) at 35760b6, after the run: 755 random + 393
adversarial (A), 480 + 520 (B), 53 + 96 (C), 1288 random + 1009 adversarial cases in all, 0 violations; the negative
controls break the M5 enclosure in 33/962 and 442/962 moments and move the M6 bound in 221/260 queries, 17 with the
exact F outside. These are the numbers of `docs/proofs/runs/verify_C-07b.txt`, made at be9c6aa before the M5 body moved
into `_chebyshev_moments`, so the move changes none of them (reviewer C, round 10b). The run file of
`docs/proofs/verify_C-07.py`, also made at be9c6aa, stands at the tag without a rerun: neither
`certify_ed/moments.py` nor the script changed between be9c6aa and 35760b6.

## Numbers

`make_numbers.py` 44/44, `make_numbers_apps.py` 61/61 at 35760b6, without changes to the number scripts. The run
directory (tar.gz, 104 550 bytes) is kept with the run folder on the Linux host and with the project records; it is
the evidence, not the code, and is not in the repository. Its logs carry the absolute path of the run folder on the
host, which names a personal account folder; the archive stays with the project records, and before any publication
as a release asset that prefix is to be replaced by a neutral placeholder.

## Re-derived numbers of both runs

Generated by `experiments/make_result_candidate.py` from the records of the two runs (reference = 3.2.3, candidate =
3.3.0); copied, not typed.

### E7 — benchmark ground energies, exact re-check

| system | U(1) dim / block dim | status ref / cand | E0 ref | E0 cand | exact radius ref | exact radius cand | ratio |
|---|---|---|---|---|---|---|---:|
| Heisenberg chain, N=20, PBC (Sz=0,k=0 block) | 184756 / 9252 | CERTIFIED / CERTIFIED | -8.90438653 | -8.90438653 | 3.719e-14 | 3.635e-14 | 0.98 |
| J1-J2 chain, J2=0.5 (Majumdar-Ghosh), N=20, PBC (Sz=0,k=0) | 184756 / 9252 | CERTIFIED / CERTIFIED | -7.5 | -7.5 | 3.393e-14 | 4.205e-14 | 1.24 |
| Heisenberg square 4x4, PBC (Sz=0) | 12870 / 12870 | CERTIFIED / CERTIFIED | -11.22848321 | -11.22848321 | 1.769e-14 | 1.203e-14 | 0.68 |
| J1-J2 square 4x4, J2=0.5, PBC (Sz=0) | 12870 / 12870 | CERTIFIED / CERTIFIED | -8.457923351 | -8.457923351 | 1.100e-14 | 4.347e-14 | 3.95 |

### E9 — pyrochlore crown

S = 1/2 reduced model (n1 = 381414, n3 = 817957; 128 sectors, largest 3890): lower bound rounded down -0.550158299 (ref) / -0.550158299 (cand); exact lower bound -0.5501582988212038 / -0.5501582988212038; delta 8.5824e-10 / 8.5824e-10; no_floating_point_assumption True / True; 3246 s / 903 s.

S = 1 at the printed couplings (all-singlet sector): eigenvalue upper bound -1.6380246425131773 (ref) / -1.6380246425131773 (cand) — bit-identical; published -1.632985; contradiction True / True; margin 5.039643e-03 / 5.039643e-03; exact re-check CERTIFIED / CERTIFIED; E0 radius (exact) 5.093e-15 / 4.661e-15.

S = 1 landscape (floating point) at c1 = 0.05397514068, c3 = 0.08288267138: 92 / 92 classes; lowest class [0, 4, 4, 0, 4, 4] at -1.6343596 (ref) / [0, 4, 4, 0, 4, 4] at -1.6343596 (cand).

S = 1 at the printed couplings, the two pair-spin sectors the paper names (floating point; new in 3.1.0): [0, 0, 0, 2, 0, 2] (dim 2495, multiplicity 6): -1.6329867; [0, 2, 2, 0, 2, 2] (dim 51315, multiplicity 3): -1.6329849. Both lie above the all-singlet bound -1.6380246425.

### E10 — Pomata–Wei AKLT gap criteria in exact arithmetic

| lattice | pencil | largest block | positive pivots ref / cand | eta upper ref / cand | beta ref / cand | criterion holds |
|---|---:|---:|---|---|---|---|
| star | 128 | 70 | 32 / 32 (need <= 32) | 0.111043022 / 0.111043022 | 4.146296237e-05 / 4.146296237e-05 | True / True |
| square_octagon_par | 1024 | 420 | 256 / 256 (need <= 256) | 0.1061446859 / 0.1061446859 | 0.6491835829 / 0.6491835829 | None / None |
| square_octagon_perp | 1024 | 420 | 256 / 256 (need <= 256) | 0.1589663312 / 0.1589663312 | 0.506310935 / 0.506310935 | None / None |
| cross | 4096 | 1584 | 256 / 256 (need <= 256) | 0.1997384507 / 0.1997384507 | 6121684912 / 6121684912 | True / True |
| decorated_honeycomb | 2592 | 673 | 216 / 216 (need <= 216) | 0.1530329086 / 0.1530329086 | 2.050491414 / 2.050491414 | True / True |
| decorated_square | 27648 | 4034 | 1728 / 1728 (need <= 1728) | 0.2203543193 / 0.2203543193 | 5.451273301e+13 / 5.451273301e+13 | True / True |

Square-octagon combined criterion 4 eta_perp + 2 eta_par: upper 0.8481546964 (ref) / 0.8481546964 (cand); holds True / True.

Kernel checks (H U = 0, rank U, nullity of H mod p, kernel = VBS range):

| lattice | sites | dim | VBS rank ref / cand | nullity mod p ref / cand | kernel = VBS range ref / cand |
|---|---:|---:|---|---|---|
| star | 6 | 4096 | 16 / 16 | 16 / 16 | True / True |
| square_octagon | 8 | 65536 | 64 / 64 | 64 / 64 | True / True |
| decorated_honeycomb | 9 | 62208 | 36 / 36 | 36 / 36 | True / True |
| decorated_honeycomb | 9 | 62208 | 36 / 36 | 36 / 36 | True / True |

### E8 — comparison with symveig

17 benchmark models; elapsed 248.0811026 s (ref) / 144.9540343 s (cand).

| model | L | dim | complete ref / cand | counted claims ref / cand | reference outside ref / cand | max half-width symveig / certify_ed (ref) | (cand) | ratio ref / cand |
|---|---:|---:|---|---|---|---|---|---|
| 1D Heisenberg OBC | 4 | 16 | True / True | 14 / 14 | 0, 0 / 0, 0 | 9.33e-15 / 1.24e-14 | 9.33e-15 / 1.24e-14 | 0.75 / 0.75 |
| 1D Heisenberg OBC | 6 | 64 | True / True | 59 / 59 | 0, 0 / 0, 0 | 6.22e-14 / 3.38e-14 | 6.26e-14 / 3.38e-14 | 1.842105263 / 1.855263158 |
| 1D Heisenberg OBC | 8 | 256 | True / True | 242 / 242 | 0, 0 / 0, 0 | 4.54e-13 / 1.19e-13 | 4.56e-13 / 1.19e-13 | 3.817164179 / 3.828358209 |
| 1D Heisenberg OBC | 10 | 1024 | True / True | 982 / 982 | 0, 0 / 0, 0 | 3.44e-12 / 4.98e-13 | 3.44e-12 / 4.99e-13 | 6.91087344 / 6.897686833 |
| 1D Heisenberg OBC | 12 | 4096 | True / True | 3964 / 3964 | 0, 0 / 0, 0 | 2.64e-11 / 2.13e-12 | 2.64e-11 / 2.13e-12 | 12.41142143 / 12.41142143 |
| 1D Heisenberg PBC | 4 | 16 | True / True | 15 / 15 | 0, 0 / 0, 0 | 1.15e-14 / 1.51e-14 | 1.15e-14 / 1.51e-14 | 0.7647058824 / 0.7647058824 |
| 1D Heisenberg PBC | 6 | 64 | True / True | 61 / 61 | 0, 0 / 0, 0 | 6.93e-14 / 4.02e-14 | 6.88e-14 / 4.45e-14 | 1.72137931 / 1.548064919 |
| 1D Heisenberg PBC | 8 | 256 | True / True | 250 / 250 | 0, 0 / 0, 0 | 4.88e-13 / 1.40e-13 | 4.88e-13 / 1.39e-13 | 3.492063492 / 3.503184713 |
| 1D Heisenberg PBC | 10 | 1024 | True / True | 1014 / 1014 | 0, 0 / 0, 0 | 3.64e-12 / 6.24e-13 | 3.64e-12 / 6.23e-13 | 5.827107791 / 5.840998217 |
| 1D Heisenberg PBC | 12 | 4096 | True / True | 4076 / 4076 | 0, 0 / 0, 0 | 2.77e-11 / 2.73e-12 | 2.77e-11 / 2.72e-12 | 10.11565952 / 10.14895698 |
| 1D J1-J2 PBC | 4 | 16 | True / True | 16 / 16 | 0, 0 / 0, 0 | 1.20e-14 / 2.26e-14 | 1.20e-14 / 2.26e-14 | 0.5294117647 / 0.5294117647 |
| 1D J1-J2 PBC | 6 | 64 | True / True | 64 / 64 | 0, 0 / 0, 0 | 7.28e-14 / 5.33e-14 | 7.42e-14 / 5.13e-14 | 1.366666667 / 1.445887446 |
| 1D J1-J2 PBC | 8 | 256 | True / True | 254 / 254 | 0, 0 / 0, 0 | 5.32e-13 / 2.33e-13 | 5.30e-13 / 2.30e-13 | 2.278914802 / 2.302796528 |
| 1D J1-J2 PBC | 10 | 1024 | True / True | 1016 / 1016 | 0, 0 / 0, 0 | 3.99e-12 / 6.67e-13 | 3.99e-12 / 6.78e-13 | 5.980026631 / 5.878058761 |
| 1D J1-J2 PBC | 12 | 4096 | True / True | 4070 / 4070 | 0, 0 / 0, 0 | 3.05e-11 / 3.60e-12 | 3.05e-11 / 3.67e-12 | 8.45681524 / 8.301379811 |
| 2D Heisenberg 3x3 PBC | 9 | 512 | True / True | 512 / 512 | 0, 0 / 0, 0 | 1.67e-12 / 7.44e-13 | 1.67e-12 / 8.36e-13 | 2.240406152 / 1.993627191 |
| 2D Heisenberg 4x3 PBC | 12 | 4096 | True / True | 4072 / 4072 | 0, 0 / 4.440892099e-14, 0 | 3.84e-11 / 5.86e-12 | 3.84e-11 / 6.99e-12 | 6.549119151 / 5.492057441 |

The half-widths are LAPACK residual norms and the ratio is their quotient: run-stack statistics (SS-19), reported, not compared by tolerance.

Models where symveig's intervals exclude the reference eigenvalue: 0 (ref: none) / 1 (cand: 2D Heisenberg 4x3 PBC L=12); where certify_ed's do: 0 (ref) / 0 (cand). Whether a residual-only interval misses the reference is itself stack-dependent; the record reports the distance, and the statements compared strictly are completeness and the counted claims.

### E2 — cost and memory of certification (each child capped at the same memory)

| point | dim | S3 ref / cand | certify s ref / cand | peak MiB ref / cand | cap mechanism (cand) |
|---|---:|---|---|---|---|
| chain N=12 u1 J2=0.0 | 924 | CERTIFIED / CERTIFIED | 1.9 / 0.2 | 66.8 / 81.2 | RLIMIT_AS (preexec_fn) |
| chain N=14 u1 J2=0.0 | 3432 | CERTIFIED / CERTIFIED | 14.8 / 3.7 | 165.2 / 183.7 | RLIMIT_AS (preexec_fn) |
| chain N=16 u1 J2=0.0 | 12870 | CERTIFIED / CERTIFIED | 297.6 / 95.2 | 963.4 / 1047.1 | RLIMIT_AS (preexec_fn) |
| chain N=18 u1 J2=0.0 | 48620 | NOT_CHECKED / NOT_CHECKED | 4.6 / 0.7 | 171.9 / 184.5 | RLIMIT_AS (preexec_fn) |
| chain N=16 k0 J2=0.0 | 810 | CERTIFIED / CERTIFIED | 2.2 / 0.3 | 80.5 / 89.6 | RLIMIT_AS (preexec_fn) |
| chain N=18 k0 J2=0.0 | 2704 | CERTIFIED / CERTIFIED | 9.0 / 1.8 | 169.9 / 194.4 | RLIMIT_AS (preexec_fn) |
| chain N=20 k0 J2=0.0 | 9252 | CERTIFIED / CERTIFIED | 95.7 / 29.0 | 834.7 / 922.7 | RLIMIT_AS (preexec_fn) |
| chain N=22 k0 J2=0.0 | 32066 | NOT_CHECKED / NOT_CHECKED | 70.5 / 16.1 | 2047.5 / 2150.9 | RLIMIT_AS (preexec_fn) |
| chain N=24 k0 J2=0.0 | 112720 | NOT_CHECKED / NOT_CHECKED | 97.7 / 22.8 | 3622.8 / 3818.5 | RLIMIT_AS (preexec_fn) |
| square N=16 u1 J2=0.0 | 12870 | CERTIFIED / CERTIFIED | 875.9 / 310.7 | 1650.5 / 1715.9 | RLIMIT_AS (preexec_fn) |
| square N=16 u1 J2=0.5 | 12870 | error / error |  /  |  /  |  |

S3 outcome identical on 11 of 11 points. NOT_CHECKED means the inertia count did not fit under the cap; the certificate says so and S1+S2 are measured alone.

### E5 — ARPACK misses a multiplet member (rows depend on the stack; invariants)

Which seeds make ARPACK miss a member of the fourfold level depends on the floating-point stack, so rows are not compared one by one. What must hold on every stack is that no incorrect result is certified.

| | ref | cand |
|---|---|---|
| ARPACK runs | 12 | 12 |
| incorrect results (a member missed) | 3 | 3 |
| incorrect results certified (must be 0) | 0 | 0 |
| S3 of the full claim | [('FAILED', 3), ('INCONCLUSIVE', 9)] | [('FAILED', 3), ('INCONCLUSIVE', 9)] |
| S3 of the k lowest | [('CERTIFIED', 9), ('INCONCLUSIVE', 3)] | [('CERTIFIED', 9), ('INCONCLUSIVE', 3)] |

### E6 — mutation analysis (a sample of the code that ran)

| | ref | cand |
|---|---|---|
| mutation sites | 3690 | 4051 |
| copy given to the mutants | git ls-files | git ls-files |
| baseline | survived in 2312 s | survived in 477 s |
| mutants | 64 | 64 |
| killed | 37 | 45 |
| timeouts | 0 | 0 |
| survived | 27 | 19 |
| score | 0.578 | 0.703 |

The two samples are drawn from different code (the mutation sites differ), so the scores describe two test suites against two codes; survivors await the human verdict of MS-N03 (e6_classify / e6_recheck).

### Record-by-record comparison (experiments/compare_runs.py)

| experiment | leaves | same | float within 1e-9 | stack-dependent (within STACK_RTOL) | max rel. diff of stack-dependent | fp statistics | max rel. diff of fp statistics | prose with run-stack digits | extended | sample-dependent | explained | timing | missing | MISMATCH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| e0 | 84 | 74 | 0 | 2 | 2.369e-07 | 4 | 8.155e-02 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| e1 | 164 | 124 | 5 | 1 | 6.439e-15 | 1 | 1.498e-02 | 3 | 0 | 0 | 0 | 30 | 0 | 0 |
| e10 | 344 | 319 | 14 | 0 | 0.000e+00 | 0 | 0.000e+00 | 0 | 0 | 0 | 0 | 11 | 0 | 0 |
| e2 | 434 | 235 | 14 | 21 | 9.050e-08 | 0 | 0.000e+00 | 14 | 0 | 0 | 8 | 111 | 0 | 31 |
| e3 | 252 | 98 | 89 | 46 | 4.084e-10 | 6 | 1.421e-01 | 0 | 0 | 0 | 0 | 13 | 0 | 0 |
| e4 | 211 | 112 | 55 | 10 | 6.614e-11 | 7 | 5.541e-02 | 4 | 0 | 0 | 5 | 17 | 0 | 1 |
| e5 | 388 | 165 | 9 | 0 | 0.000e+00 | 0 | 0.000e+00 | 0 | 0 | 212 | 0 | 2 | 0 | 0 |
| e6 | 474 | 66 | 0 | 0 | 0.000e+00 | 0 | 0.000e+00 | 0 | 0 | 392 | 12 | 2 | 1 | 1 |
| e7 | 345 | 320 | 12 | 4 | 3.247e-14 | 0 | 0.000e+00 | 0 | 0 | 0 | 0 | 9 | 0 | 0 |
| e8 | 279 | 180 | 1 | 50 | 1.128e-12 | 13 | 1.614e-01 | 0 | 0 | 0 | 0 | 35 | 0 | 0 |
| e9 | 895 | 794 | 95 | 4 | 5.266e-16 | 0 | 0.000e+00 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |

Explained differences (experiments/compare_runs.py EXPLAINED):

* e2 (8 leaves): the reason text of a NOT_CHECKED S3 names the allocation failure as the platform reports it (MemoryError vs SuperLU's gstrf error); the status is compared strictly
* e4 (4 leaves): quantum numbers of a degenerate level at the cut: which member of the multiplet is listed is a tie
* e4 (1 leaves): 4x4 J2=0.5: the S3 factorization fits under a committed-memory cap (job object) and not under an address-space cap (RLIMIT_AS) of the same size
* e6 (12 leaves): the mutation sites and the sampled mutants belong to the code that ran; between two versions of the code they differ, and so do the counts and the score (a version difference, reported, not a reproduction failure)

Fields present in one record only (fields added or removed between the versions): e6 1 (candidate only).

MISMATCH leaves:

* e2 `rows[0].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[0].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[10].certifier_without_S3.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[10].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[1].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[1].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[2].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[2].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[3].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[3].certifier.statements.S8.degeneracy.summary`: estimated 18714 MB for sparse LU factorizations (estimate from the fill model, c vs estimated 18714 MB for sparse LU factorizations (estimate from the fill model, c
* e2 `rows[3].certifier_without_S3.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[3].certifier_without_S3.statements.S8.degeneracy.summary`: estimated 18714 MB for sparse LU factorizations (estimate from the fill model, c vs estimated 18714 MB for sparse LU factorizations (estimate from the fill model, c
* e2 `rows[3].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[4].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[4].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[5].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[5].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[6].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[6].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[7].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[7].certifier.statements.S8.degeneracy.summary`: estimated 8167 MB for sparse LU factorizations (estimate from the fill model, ce vs estimated 8167 MB for sparse LU factorizations (estimate from the fill model, ce
* e2 `rows[7].certifier_without_S3.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[7].certifier_without_S3.statements.S8.degeneracy.summary`: estimated 8167 MB for sparse LU factorizations (estimate from the fill model, ce vs estimated 8167 MB for sparse LU factorizations (estimate from the fill model, ce
* e2 `rows[7].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[8].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[8].certifier.statements.S8.degeneracy.summary`: estimated 100733 MB for sparse LU factorizations (estimate from the fill model,  vs estimated 100733 MB for sparse LU factorizations (estimate from the fill model, 
* e2 `rows[8].certifier_without_S3.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[8].certifier_without_S3.statements.S8.degeneracy.summary`: estimated 100733 MB for sparse LU factorizations (estimate from the fill model,  vs estimated 100733 MB for sparse LU factorizations (estimate from the fill model, 
* e2 `rows[8].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[9].certifier.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e2 `rows[9].producer.memory_cap`: job object vs RLIMIT_AS (preexec_fn)
* e4 `settings.memory_cap`: job object vs RLIMIT_AS
* e6 `copy.files`: 942 vs 1534

### Numbers step of the candidate run

* `make_numbers_apps.py`: returncode 0; 61/61 checks pass; skipped E6 inspection (10 survivors await a human verdict)
* `make_numbers.py`: returncode 0; 44/44 checks pass

### Coverage

Every experiment of the reference run (E0–E10) was reproduced.
