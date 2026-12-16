# Numbers of the combined paper that come from an evidence run

The paper `certify_ed_paper.tex` reads every number of the cited evidence run from `numbers_run.tex`, which
`make_paper_numbers.py` writes from the run directory, and the comparison of the cited run with the previous runs from
`numbers_manual.tex`, which also names the modules of the survivors of the E6 re-run record. This file and both number
files are written by one command:

```
python paper/regenerate_numbers.py results/run_full_<date> --prev <previous run> [--prev-e6 <run for E6>] [--build]
```

`make_paper_numbers.py` copies the macros of the run's `paper/numbers.tex` and `paper/numbers_apps.tex` (written by
`experiments/make_numbers.py` and `experiments/make_numbers_apps.py` in the run), computes the others from the run's
`data.json` records, `classification.json` and `manifest.json`, and from the repository's latest corpus report
`corpus/results/certify-ed/report.json`, and checks statements of the text against the records. A failed check is
printed as `CHECK FAILED` and written as a comment into `numbers_run.tex`; the sentence it names must then be reworded
by hand. `regenerate_numbers.py` then compares the previous run with the cited run (`experiments/compare_runs.py`) and
writes the sentence `\PrevRunComparison` of `numbers_manual.tex` from the counts; a previous run whose E6 aborted is
replaced for E6 by the run named with `--prev-e6`. `numbers_hand.tex` holds the values that the generator cannot read
from the run directory: the counts of the E6 re-run without the check of the pin table, whose record
(`docs/results/e6_recheck_pin_20261216.json`, named in the file) was made after the tag. They are typed by hand, and the
command checks them against the E6 record of the cited run and against the re-run record: its commit, its mutants, its
counts and its survivors. The table below lists every macro the text uses, in the order of first use: its line in the
source, the experiment it comes from, its value in the committed file and its record.

This file was written from the 3.4.1 run `results/run_full_20261216`
(source hash c22105411c89cfb0, commit eab8969d3c79);
checks: 38 of 38 hold.

Hand-kept values of `numbers_hand.tex`: 12 of 12 checks against the E6 record of the run and the re-run record hold.

Comparison: run_full_20261215 against run_full_20261216, 4 MISMATCH and 0 missing leaves of 3403; E6 from
run_full_20261128, 1 MISMATCH and 0 missing of 474 (CSV files in the work folder of the command).

Besides these macros, three things depend on the run and are not generated. First, the data figures
(`fig_failure_matrix`, `fig_corpus_detection`, `fig_crown_sectors`, `fig_aklt_eta`) were drawn from the 3.1.0 run and
the corpus run of 29 October 2026; their captions say so, and `make_paper_numbers.py` checks that the E1 outcomes of the
cited run are those of the figure. They can be redrawn from the cited run with `experiments/figures/*.py`. Second, the
static row of Table `tab:e6` for the 3.3.0 run is printed only when the cited run is not 3.3.0; the run of 3.4.0 has no
E6 score (E6 aborted before its first mutant) and no row. Third, the corpus numbers come from the corpus report in the
repository, which `python corpus/run_corpus.py` rewrites; the corpus is not a step of the evidence run.

| macro | line | experiment | value (3.4.1 run) | record |
|---|---|---|---|---|
| `\VaPairs` | 89 | E0 | 6,391 | numbers.tex |
| `\FnErr` | 90 | E1 | 13 | numbers.tex |
| `\VbChecks` | 90 | E0 | 2,400 | numbers.tex |
| `\FnPone` | 91 | E1 | 2 | numbers.tex |
| `\FnPtwo` | 91 | E1 | 9 | numbers.tex |
| `\EonePtwoMissed` | 122 | E1 | four | E1 count of wrong rows that P2 accepts |
| `\FnPoneMissed` | 122 | E1 | 11 | numbers.tex |
| `\EfMembersSeen` | 125 | E5 | 3 | numbers.tex |
| `\EfLevelMult` | 126 | E5 | fourfold | numbers.tex |
| `\EfPtwoTruncPhrase` | 126 | E5 | all 3 | E5: P2 flags among incomplete runs |
| `\EfPtwoFlagCorrect` | 127 | E5 | 2 | numbers.tex |
| `\CrownOneMarginMin` | 130 | E9 | 5.038e-3 | smaller margin below the published bound over the two readings, rounded down |
| `\RunVersion` | 775 | run (manifest) | 3.4.1 | manifest environment.certify_ed |
| `\LOCcore` | 776 | run (code) | 20,900 | numbers.tex |
| `\NcoreModules` | 776 | run (code) | 60 | numbers.tex |
| `\ExactCheckerLines` | 809 | run (code) | 762 | numbers.tex % code lines of certify_ed/checker.py + exact_sectors.py (checker.py 472 + exact_sectors.py 290), counted by code_lines() in this repository checkout |
| `\ExactCheckerLinesChecker` | 809 | run (code) | 472 | numbers.tex % code lines of certify_ed/checker.py |
| `\ExactCheckerLinesSectors` | 810 | run (code) | 290 | numbers.tex % code lines of certify_ed/exact_sectors.py |
| `\NtestsPassed` | 821 | run (tests) | 2794 | numbers.tex |
| `\NtestsTotal` | 821 | run (tests) | 2871 | numbers.tex |
| `\NtestsSkipped` | 822 | run (tests) | 77 | numbers.tex |
| `\RunDateText` | 862 | run (manifest) | 16 December 2026 | manifest started |
| `\RunName` | 862 | run (manifest) | run_full_20261216 | directory name of the run |
| `\RunPlatform` | 862 | run (manifest) | Linux | manifest environment.platform |
| `\GitCommit` | 863 | run (manifest) | eab8969 | numbers.tex |
| `\MachineCPU` | 863 | run (environment) | Intel Xeon Platinum 8481C CPU @ 2.70GHz | numbers.tex |
| `\SourceHash` | 863 | run (manifest) | c22105411c89cfb0 | numbers_apps.tex |
| `\CmemCap` | 864 | E2 | 4.5 | numbers.tex |
| `\PrevRunComparison` | 864 | manual | (sentence) | numbers_manual.tex: comparison of the cited run with the previous run (RESULT_evidence_run_<version>.md) |
| `\RunHours` | 864 | run (manifest) | 5.0 | manifest finished minus started, hours |
| `\WcapGiB` | 864 | E4 | 5.0 | numbers.tex |
| `\VaMatrices` | 872 | E0 | 273 | numbers.tex |
| `\VaMatricesGenerated` | 872 | E0 | 300 | numbers.tex |
| `\VaBallW` | 873 | E0 | 1.4e-14 | numbers.tex |
| `\VbMatrices` | 873 | E0 | 300 | numbers.tex |
| `\VbBetaMax` | 875 | E0 | 2.1e-7 | numbers.tex |
| `\VbBetaMedian` | 875 | E0 | 3.4e-12 | numbers.tex |
| `\VbOrdersWord` | 877 | E0 | four | E0 b_inertia.beta_max against 5.4e-3 of the 3.1.0 run (E0_verifier_validation.md) |
| `\VcModels` | 877 | E0 | 280 | numbers.tex |
| `\VcMaxDiff` | 878 | E0 | 3.2e-16 | numbers.tex |
| `\VdConserving` | 879 | E0 | 40 | numbers.tex |
| `\VdDisagree` | 879 | E0 | 40 | numbers.tex |
| `\VdModels` | 879 | E0 | 80 | numbers.tex |
| `\FnN` | 886 | E1 | 12 | numbers.tex |
| `\EoneTableRows` | 903 | E1 | (text of 1285 characters) | E1 data.json rows: P1_residual_only, P2_recomputation, P3_certify_ed, P3_localizes |
| `\EonePoneList` | 908 | E1 | F8 and F9 | E1 rows flagged by P1 |
| `\EonePtwoMissedList` | 909 | E1 | F3, F9, F10b and F11b | E1 wrong rows that P2 accepts |
| `\FnPthreeFailed` | 912 | E1 | 12 | numbers.tex |
| `\EoneIncList` | 913 | E1 | F7 | E1 rows with P3 INCONCLUSIVE |
| `\EoneLocated` | 913 | E1 | 11 | E1 wrong rows with P3_localizes true |
| `\FnFtwoScale` | 914 | E1 | 4.000 | numbers.tex |
| `\FnFtwelveBound` | 916 | E1 | 9.0e-13 | numbers.tex |
| `\FnFtwelveSpread` | 916 | E1 | 0.059 | numbers.tex |
| `\CorpusCases` | 935 | corpus | 60 | corpus report rows |
| `\CorpusClasses` | 936 | corpus | 14 | corpus report rows: distinct classes other than correct |
| `\CorpusDate` | 940 | corpus | 29 October 2026 | corpus/results/certify-ed/report.json started_utc |
| `\CorpusDetected` | 940 | corpus | 53 | corpus report summary.detected |
| `\CorpusPlanted` | 941 | corpus | 53 | corpus report summary.planted |
| `\CorpusRefused` | 941 | corpus | 8 | corpus report summary.detected_by_refusal |
| `\CorpusControls` | 942 | corpus | 7 | corpus report summary.controls |
| `\TaCases` | 958 | E3 | 9 | E3 a_tolerance_sweep: number of tolerances |
| `\TaKTDecades` | 958 | E3 | 10 | numbers.tex |
| `\TaKTRatioMax` | 959 | E3 | 7 | numbers.tex |
| `\TbPairs` | 959 | E3 | 6 | numbers.tex % E3 b_float_vs_arb: number of eigenpairs compared with Arb |
| `\TbRatioMaxUp` | 960 | E3 | 5.3 | numbers.tex % E3 b_float_vs_arb.ratio_bound_over_arb maximum, rounded up |
| `\TbRatioMinDown` | 960 | E3 | 2.5 | numbers.tex % E3 b_float_vs_arb.ratio_bound_over_arb minimum, rounded down |
| `\TcCasesUnique` | 962 | E3 | 11 | numbers.tex % E3 c_gap: distinct (model, k) cases; the record may hold a duplicated row (MS-N07) |
| `\TcShiftFraction` | 962 | E3 | 0.9 | numbers.tex |
| `\TdRadius` | 963 | E3 | 1.3e-10 | numbers.tex |
| `\TdSectors` | 963 | E3 | 134 | numbers.tex |
| `\TdActual` | 964 | E3 | 4.6e-14 | numbers.tex |
| `\TdLooseExp` | 964 | E3 | 3 | numbers.tex |
| `\EfDim` | 972 | E5 | 12,870 | numbers.tex |
| `\EfLevel` | 977 | E5 | -8.88644241 | numbers.tex |
| `\EfSeeds` | 977 | E5 | 12 | numbers.tex |
| `\EfTrunc` | 977 | E5 | 3 | numbers.tex |
| `\EfNextLevel` | 978 | E5 | -8.79437891 | numbers.tex |
| `\EfPoneFlag` | 978 | E5 | none | numbers.tex |
| `\EfCorrect` | 980 | E5 | 9 | numbers.tex |
| `\EfFailFact` | 982 | E5 | 4 | numbers.tex |
| `\EfPthreeFailed` | 982 | E5 | 3 | numbers.tex |
| `\EfKcorrect` | 986 | E5 | 7 | numbers.tex |
| `\EfKtrunc` | 986 | E5 | 6 | numbers.tex |
| `\MutN` | 994 | E6 | 64 | numbers_apps.tex |
| `\MutKilled` | 996 | E6 | 63 | numbers_apps.tex |
| `\MutSites` | 996 | E6 | 4,314 | E6 sites_per_module, summed |
| `\MutKilledPinTable` | 997 | E6 | 26 | E6 mutants killed with first_failure in tests/test_e6_pin_table.py |
| `\MutScoreExact` | 997 | E6 | 0.984375 | E6 summary killed / n |
| `\MutTimeouts` | 997 | E6 | 0 | numbers_apps.tex |
| `\MutRecheckRun` | 1002 | E6 re-run | 26 | numbers_hand.tex (by hand): mutants re-run: the kills of the E6 record first detected by the pin-table check |
| `\MutRecheckKilled` | 1003 | E6 re-run | 14 | numbers_hand.tex (by hand): re-run: killed by a behavioural test |
| `\MutRecheckSurvived` | 1004 | E6 re-run | 12 | numbers_hand.tex (by hand): re-run: survived |
| `\MutBehaviourKilled` | 1005 | E6 re-run | 51 | numbers_hand.tex (by hand): MutKilled - MutKilledPinTable + MutRecheckKilled + MutRecheckTimeouts |
| `\MutBehaviourScore` | 1005 | E6 re-run | 0.796875 | numbers_hand.tex (by hand): MutBehaviourKilled / MutN |
| `\MutBehaviourSurvived` | 1006 | E6 re-run | 13 | numbers_hand.tex (by hand): MutN - MutBehaviourKilled (E6 counts a time-out as killed) |
| `\MutRecheckSurvivorModules` | 1020 | E6 re-run | (text of 96 characters) | numbers_manual.tex (regenerate_numbers.py): E6 re-run: modules of its survivors |
| `\CStwoMax` | 1072 | E2 | 0.03 | numbers.tex |
| `\EtwoLimit` | 1072 | E2 | 900 | E2 settings.certifier_timeout_s |
| `\CSoneUoneMax` | 1073 | E2 | 0.53 | numbers.tex |
| `\CSoneUoneMaxDim` | 1073 | E2 | 48,620 | numbers.tex |
| `\CkTwentyTwoSoneTable` | 1073 | E2 | 15.2 | numbers.tex % E2 data.json: S1.model_fidelity seconds of the chain N=22 (S^z=0, k=0) row, from the certificate Table e2 prints (MS-N05) |
| `\CkTwentyTwoDim` | 1074 | E2 | 32,066 | numbers.tex |
| `\CmaxFeasibleDim` | 1075 | E2 | 12,870 | numbers.tex |
| `\EtwoSquareSthree` | 1076 | E2 | 91.1 | E2 square N=16 J2=0.0: S3 seconds |
| `\EtwoSquareTotal` | 1076 | E2 | 273.0 | E2 square N=16 J2=0.0: certifier total seconds |
| `\CfillExponent` | 1077 | E2 | 2.0 | numbers.tex |
| `\EtwoSquareMiB` | 1077 | E2 | 1,732 | E2 square N=16 J2=0.0: certifier maxrss_mb, rounded up |
| `\CfillNpoints` | 1078 | E2 | 3 | numbers.tex |
| `\EtwoStops` | 1078 | E2 | (text of 188 characters) | E2 rows whose S3 is not CERTIFIED, by recorded reason |
| `\CmaxFeasibleDimRounded` | 1080 | E2 | 10^4 | numbers.tex |
| `\WoneBlocks` | 1086 | E4 | 242 | numbers.tex |
| `\WoneJtwo` | 1087 | E4 | 0.3 | numbers.tex |
| `\WoneK` | 1087 | E4 | 13 | numbers.tex |
| `\WoneN` | 1087 | E4 | 16 | numbers.tex |
| `\WoneRadius` | 1088 | E4 | 3.3e-9 | numbers.tex |
| `\WoneCert` | 1089 | E4 | 20 | numbers.tex |
| `\WoneNext` | 1089 | E4 | -5.708271753 | numbers.tex |
| `\WtwoQNBound` | 1090 | E4 | 1.8e-11 | numbers.tex |
| `\WtwoObs` | 1091 | E4 | -1.342925102940 | numbers.tex |
| `\WtwoObsBound` | 1091 | E4 | 4.4e-12 | numbers.tex |
| `\WtwoSpreadMax` | 1092 | E4 | -0.32 | numbers.tex |
| `\WtwoSpreadMin` | 1092 | E4 | -0.68 | numbers.tex |
| `\WthreeDimThin` | 1093 | E4 | 1,048,576 | numbers.tex |
| `\WthreeProbe` | 1094 | E4 | 1.1e-16 | numbers.tex |
| `\WthreeRadius` | 1094 | E4 | 2.0e-12 | numbers.tex |
| `\EfourTableRows` | 1111 | E5 | (text of 388 characters) | E4 W4: system, dim, E0 (claimed), gap_lower_bound (down), radius (up) |
| `\EsevenRadiusMax` | 1158 | E7 | 4.35e-14 | E7 largest exact_radius, rounded up |
| `\EsevenRadiusMin` | 1158 | E7 | 1.20e-14 | E7 smallest exact_radius, rounded down |
| `\EsevenRatioMin` | 1158 | E7 | 59 | W4 radius over E7 exact radius, smallest, two digits rounded down |
| `\EsevenRatioMax` | 1159 | E7 | 8,400 | W4 radius over E7 exact radius, largest, two digits rounded up |
| `\EsevenMaxSeconds` | 1163 | E7 | 214 | numbers_apps.tex |
| `\EsevenMinSeconds` | 1163 | E7 | 77 | numbers_apps.tex |
| `\EsevenTableRows` | 1175 | E7 | (text of 347 characters) | E7 E7: system, block_dim, E0 (claimed), exact_radius (up) |
| `\EsevenMGDist` | 1181 | E7 | 4.175e-14 | E7 \|E0 + 7.5\|, rounded up |
| `\EsevenMGEzero` | 1181 | E7 | -7.499999999999958 | E7 Majumdar-Ghosh claimed E0 |
| `\EsevenMGk` | 1181 | E7 | 47 | E7 Majumdar-Ghosh E0 = -7.5 + k 2^-50 |
| `\EsevenMGRadius` | 1182 | E7 | 4.205e-14 | E7 Majumdar-Ghosh exact_radius, rounded down |
| `\SymveigPtwoOutside` | 1192 | E8 (audit) | 58 | numbers_apps.tex % docs/symveig_audit.md: '58 of 64 true eigenvalues lie outside' (audit of symveig 1.0.0, staggered field 0.05 sigma^x, L = 6; not a run record) |
| `\EeightConfigs` | 1194 | E8 | 17 | E8 number of configurations |
| `\EeightDmax` | 1195 | E8 | 4,096 | E8 largest dimension |
| `\EeightMedianRatioMax` | 1196 | E8 | 29 | numbers_apps.tex |
| `\EeightMedianRatioMin` | 1196 | E8 | 17 | numbers_apps.tex |
| `\EeightSlopeOursMedian` | 1197 | E8 | 0.95 | numbers_apps.tex |
| `\EeightSlopeSymMedian` | 1197 | E8 | 1.45 | numbers_apps.tex |
| `\EeightSlopeOursMax` | 1198 | E8 | 1.05 | numbers_apps.tex |
| `\EeightSlopeSymMax` | 1198 | E8 | 1.47 | numbers_apps.tex |
| `\EeightSlowdownMin` | 1198 | E8 | 1.0 | numbers_apps.tex |
| `\EeightSlowdownMax` | 1199 | E8 | 2.1 | numbers_apps.tex |
| `\CrownHalfSectors` | 1217 | E9 | 128 | E9 spin_half.n_sectors |
| `\CrownHalfLargest` | 1218 | E9 | 3,890 | E9 spin_half.largest_sector |
| `\CrownHalfExact` | 1220 | E9 | -0.5501582988212038 | E9 spin_half.lower_bound (exact count, rounded down to binary64) |
| `\CrownHalfBound` | 1222 | E9 | -0.550158299 | numbers_apps.tex |
| `\CrownHalfEstimate` | 1223 | E9 | -0.5501582979 | numbers_apps.tex |
| `\CrownHalfReducedPaper` | 1223 | E9 | -0.550158(2) | numbers_apps.tex % literature: Kranitz & Penc, arXiv:2601.07800, Table I, reduced model Crown* (c3 = c12, c5 = 0) |
| `\CrownHalfHeadlinePaper` | 1225 | E9 | -0.549832(8) | numbers_apps.tex % literature: Kranitz & Penc, arXiv:2601.07800, abstract and Table I, nine-coupling headline bound |
| `\CrownOneRingEzero` | 1269 | E9 | -8.617423181814 | numbers_apps.tex % E9 spin1_printed.E0_ring (floating-point lowest eigenvalue of the spin-1 ring of 6; run-stack value) |
| `\CrownOneRingRadiusExact` | 1270 | E9 | 4.7e-15 | numbers_apps.tex % E9 spin1_printed.E0_radius_exact, rounded up |
| `\CrownOneRingRadiusFP` | 1270 | E9 | 1.4e-13 | numbers_apps.tex % E9 spin1_printed.E0_radius_standard_model, rounded up (RA-09) |
| `\CrownOneEigUpperDropped` | 1273 | E9 | -1.6380246425131772 | E9 spin1_printed.eigenvalue_upper (digits in parentheses dropped), up |
| `\CrownOneEigUpperAppended` | 1274 | E9 | -1.6380239016053590 | recomputed from E9 spin1_printed with the digits in parentheses appended, up |
| `\CrownOneNamedSectorA` | 1276 | E9 | -1.6329867 | numbers_apps.tex % E9 spin1_printed.named_sectors: lowest eigenvalue of the pair-spin class [0, 0, 0, 2, 0, 2] at the printed couplings (floating point, S^z=0 block) |
| `\CrownOneNamedSectorB` | 1276 | E9 | -1.6329849 | numbers_apps.tex % E9 spin1_printed.named_sectors: lowest eigenvalue of the pair-spin class [0, 2, 2, 0, 2, 2] at the printed couplings (floating point, S^z=0 block) |
| `\CrownOneEigUpper` | 1279 | E9 | -1.6380239 | E9 spin1_printed: weaker upper bound of the two readings, 7 decimals up |
| `\CrownOneClasses` | 1282 | E9 | 92 | E9 spin1_landscape.classes |
| `\CrownOneLandCone` | 1282 | E9 | 0.053975140683 | E9 spin1_landscape.couplings.c1 |
| `\CrownOneLandCthree` | 1283 | E9 | 0.082882671381 | E9 spin1_landscape.couplings.c3 |
| `\CrownOneLandscapeMin` | 1283 | E9 | -1.6343596 | numbers_apps.tex |
| `\CrownOneBigClassDim` | 1284 | E9 | 1,116,229 | numbers_apps.tex % E9 spin1_landscape: dim of the largest class ([4, 4, 4, 4, 4, 4]) |
| `\EtenKerDecHoney` | 1310 | E10 | 36 | E10 kernel.decorated_honeycomb[0].vbs_rank |
| `\EtenKerSO` | 1310 | E10 | 64 | E10 kernel.square_octagon[0].vbs_rank |
| `\EtenKerStar` | 1310 | E10 | 16 | E10 kernel.star[0].vbs_rank |
| `\EtenTableRows` | 1327 | E10 | (text of 414 characters) | E10 lattices: eta_upper, eta_published, criterion rounded up at 5 decimals |
| `\AKLTMaxExcessObserved` | 1333 | E10 | 2.0e-9 | numbers_apps.tex % E10 lattices: max over lattices of eta_upper - eta_published (decorated_square), two digits, rounded up (IMP-27 / SS-15) |
| `\EtenSOSum` | 1333 | E10 | 0.8481546963604274 | E10 square_octagon.sum_upper |
| `\DecSquareLargestBlock` | 1334 | E10 | 4034 | numbers_apps.tex |
| `\DecSquareMinutes` | 1335 | E10 | 17 | numbers_apps.tex |
| `\RunESixSeconds` | 1670 | run (manifest) | 3,474.9 | manifest steps.E6.seconds |
