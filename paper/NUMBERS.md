# Numbers of the combined paper that come from an evidence run

The paper `certify_ed_paper.tex` reads every number of the cited evidence run from `numbers_run.tex`, which
`make_paper_numbers.py` writes from the run directory. The paper cites the 3.4.1 run `results/run_full_20261216`;
`python paper/regenerate_numbers.py results/run_full_20261216 --prev results/run_full_20261215 --prev-e6
results/run_full_20261128 --build` regenerates `numbers_run.tex`, the comparison sentence in `numbers_manual.tex` and
this file, and rebuilds the PDF (`paper/README.md`). Until then the file below describes the committed 3.3.0 numbers.

The script copies the macros of the run's `paper/numbers.tex` and `paper/numbers_apps.tex` (written by
`experiments/make_numbers.py` and `experiments/make_numbers_apps.py` in the run), computes the others from the run's
`data.json` records, `classification.json` and `manifest.json`, and from the repository's latest corpus report
`corpus/results/certify-ed/report.json`, and checks statements of the text against the records (38 at the 3.3.0 run, all
of which held; 39 since the check that E6 wrote its summary). A failed check is printed as `CHECK FAILED` and written as
a comment into `numbers_run.tex`; the sentence it names must then be reworded by hand. The sentence of
`numbers_manual.tex`, the comparison of the cited run with the previous runs, is written by `regenerate_numbers.py` from
the counts of `experiments/compare_runs.py`.

The committed `numbers_run.tex` was generated from the 3.3.0 run `results/run_full_20261128` (archive artifact of 28
November 2026). The table lists every macro the text uses, in the order of first use: its line in the source, the
experiment it comes from, its value in the committed file (3.3.0 run), its value in the draft of 26 November 2026 (3.2.1
run) where the draft had the number, and the record it is taken from.

Besides these macros, three things depend on the run and are not generated. First, the data figures
(`fig_failure_matrix`, `fig_corpus_detection`, `fig_crown_sectors`, `fig_aklt_eta`) were drawn from the 3.1.0 run and
the corpus run of 29 October 2026; their captions say so, and `make_paper_numbers.py` checks that the E1 outcomes of the
cited run are those of the figure. They can be redrawn from the 3.4.0 run with `experiments/figures/*.py`. Second, the
static row of Table `tab:e6` for the 3.3.0 run is printed only when the cited run is not 3.3.0. Third, the corpus
numbers come from the corpus report in the repository, which `python corpus/run_corpus.py` rewrites; the corpus is not
a step of the evidence run.

| macro | line | experiment | value in numbers_run.tex (3.3.0 run) | draft value (3.2.1 run) | record |
|---|---|---|---|---|---|
| `\VaPairs` | 85 | E0 | 6,391 | 6,391 | numbers.tex |
| `\VbChecks` | 86 | E0 | 2,400 | 2,400 | numbers.tex |
| `\FnErr` | 86 | E1 | 13 | 13 (thirteen) | numbers.tex |
| `\FnPone` | 87 | E1 | 2 | 2 (two) | numbers.tex |
| `\FnPtwo` | 87 | E1 | 9 | 9 (nine) | numbers.tex |
| `\FnPoneMissed` | 117 | E1 | 11 | 11 (eleven) | numbers.tex |
| `\EfMembersSeen` | 118 | E5 | 3 | 3 (three) | numbers.tex |
| `\EfLevelMult` | 119 | E5 | fourfold | fourfold | numbers.tex |
| `\EfPtwoFlagTrunc` | 119 | E5 | 3 | 2 | numbers.tex |
| `\EfTrunc` | 119 | E5 | 3 | 3 | numbers.tex |
| `\EfPtwoFlagCorrect` | 120 | E5 | 2 | 3 | numbers.tex |
| `\RunVersion` | 698 | run (manifest) | 3.3.0 | 3.2.1 | manifest environment.certify_ed |
| `\NcoreModules` | 699 | run (code) | 59 | 51 | numbers.tex |
| `\LOCcore` | 699 | run (code) | 19,100 | 14,100 | numbers.tex |
| `\ExactCheckerLines` | 732 | run (code) | 744 | 713 | numbers.tex % code lines of certify_ed/checker.py + exact_sectors.py (checker.py 454 + exact_sectors.py 290), counted by code_lines() in this repository checkou |
| `\ExactCheckerLinesChecker` | 732 | run (code) | 454 | 433 | numbers.tex % code lines of certify_ed/checker.py |
| `\ExactCheckerLinesSectors` | 733 | run (code) | 290 | 280 | numbers.tex % code lines of certify_ed/exact_sectors.py |
| `\NtestsTotal` | 744 | run (tests) | 2344 | 1180 | numbers.tex |
| `\NtestsPassed` | 744 | run (tests) | 2271 | 1172 | numbers.tex |
| `\NtestsSkipped` | 745 | run (tests) | 73 | 8 | numbers.tex |
| `\RunName` | 773 | run (manifest) | run_full_20261128 | run_full_20261105 | directory name of the run |
| `\RunDateText` | 773 | run (manifest) | 28 November 2026 | (new) | manifest started |
| `\RunPlatform` | 773 | run (manifest) | Linux | Windows | manifest environment.platform |
| `\MachineCPU` | 774 | run (environment) | Intel Xeon Platinum 8481C CPU @ 2.70GHz | (new) | numbers.tex |
| `\GitCommit` | 774 | run (manifest) | 35760b6 | (new) | numbers.tex |
| `\SourceHash` | 774 | run (manifest) | ba23c806f5b559f2 | (new) | numbers_apps.tex |
| `\RunHours` | 775 | run (manifest) | 6.5 | (new) | manifest finished minus started, hours |
| `\PrevRunComparison` | 775 | manual | (sentence) | (new) | numbers_manual.tex: comparison of the cited run with the previous run (RESULT_evidence_run_<version>.md) |
| `\CmemCap` | 775 | E2 | 4.5 | 4.5 | numbers.tex |
| `\WcapGiB` | 775 | E4 | 5.0 | 5 | numbers.tex |
| `\VaMatricesGenerated` | 783 | E0 | 300 | (new) | numbers.tex |
| `\VaMatrices` | 783 | E0 | 273 | 273 | numbers.tex |
| `\VaBallW` | 784 | E0 | 1.4e-14 | 1.4e-14 | numbers.tex |
| `\VbMatrices` | 784 | E0 | 300 | 300 | numbers.tex |
| `\VbBetaMedian` | 786 | E0 | 3.4e-12 | 3.4e-12 | numbers.tex |
| `\VbBetaMax` | 786 | E0 | 2.1e-7 | 4.4e-7 | numbers.tex |
| `\VbOrdersWord` | 788 | E0 | four | four | E0 b_inertia.beta_max against 5.4e-3 of the 3.1.0 run (E0_verifier_validation.md) |
| `\VcModels` | 788 | E0 | 280 | 280 | numbers.tex |
| `\VcMaxDiff` | 789 | E0 | 3.2e-16 | 3.2e-16 | numbers.tex |
| `\VdDisagree` | 790 | E0 | 40 | 40 | numbers.tex |
| `\VdModels` | 790 | E0 | 80 | 80 | numbers.tex |
| `\VdConserving` | 790 | E0 | 40 | 40 | numbers.tex |
| `\FnN` | 797 | E1 | 12 | 12 | numbers.tex |
| `\EoneTableRows` | 814 | E1 | (1285 characters of table text) | Table 3 rows (same outcomes) | E1 data.json rows: P1_residual_only, P2_recomputation, P3_certify_ed, P3_localizes |
| `\EonePoneList` | 819 | E1 | F8 and F9 | F8 and F9 | E1 rows flagged by P1 |
| `\EonePtwoMissedList` | 820 | E1 | F3, F9, F10b and F11b | F3, F9, F10b and F11b | E1 wrong rows that P2 accepts |
| `\EonePtwoMissed` | 822 | E1 | four | (text: four) | E1 count of wrong rows that P2 accepts |
| `\FnPthreeFailed` | 823 | E1 | 12 | 12 | numbers.tex |
| `\EoneIncList` | 824 | E1 | F7 | F7 | E1 rows with P3 INCONCLUSIVE |
| `\EoneLocated` | 824 | E1 | 11 | 11 | E1 wrong rows with P3_localizes true |
| `\FnFtwoScale` | 825 | E1 | 4.000 | 4.000 | numbers.tex |
| `\FnFtwelveBound` | 827 | E1 | 9.0e-13 | 9.1e-13 | numbers.tex |
| `\FnFtwelveSpread` | 827 | E1 | 0.059 | 0.059 | numbers.tex |
| `\CorpusCases` | 842 | corpus | 60 | 60 | corpus report rows |
| `\CorpusClasses` | 843 | corpus | 14 | 14 | corpus report rows: distinct classes other than correct |
| `\CorpusDate` | 847 | corpus | 29 October 2026 | 29 October 2026 | corpus/results/certify-ed/report.json started_utc |
| `\CorpusDetected` | 847 | corpus | 53 | 53 | corpus report summary.detected |
| `\CorpusPlanted` | 848 | corpus | 53 | 53 | corpus report summary.planted |
| `\CorpusRefused` | 848 | corpus | 8 | 8 | corpus report summary.detected_by_refusal |
| `\CorpusControls` | 849 | corpus | 7 | 7 | corpus report summary.controls |
| `\TaKTDecades` | 865 | E3 | 10 | 10 | numbers.tex |
| `\TaCases` | 865 | E3 | 9 | (new) | E3 a_tolerance_sweep: number of tolerances |
| `\TaKTRatioMax` | 866 | E3 | 6 | 8 | numbers.tex |
| `\TbPairs` | 866 | E3 | 6 | (new) | numbers.tex % E3 b_float_vs_arb: number of eigenpairs compared with Arb |
| `\TbRatioMinDown` | 867 | E3 | 2.5 | 2.5 | numbers.tex % E3 b_float_vs_arb.ratio_bound_over_arb minimum, rounded down |
| `\TbRatioMaxUp` | 867 | E3 | 5.3 | 5.8 | numbers.tex % E3 b_float_vs_arb.ratio_bound_over_arb maximum, rounded up |
| `\TcShiftFraction` | 869 | E3 | 0.9 | 0.9 | numbers.tex |
| `\TcCasesUnique` | 869 | E3 | 11 | 11 | numbers.tex % E3 c_gap: distinct (model, k) cases; the record may hold a duplicated row (MS-N07) |
| `\TdSectors` | 870 | E3 | 134 | 134 | numbers.tex |
| `\TdRadius` | 870 | E3 | 1.3e-10 | 1.3e-10 | numbers.tex |
| `\TdActual` | 871 | E3 | 4.6e-14 | 5.2e-14 | numbers.tex |
| `\TdLooseExp` | 871 | E3 | 3 | 3 (three orders) | numbers.tex |
| `\EfDim` | 879 | E5 | 12,870 | 12,870 | numbers.tex |
| `\EfSeeds` | 884 | E5 | 12 | 12 | numbers.tex |
| `\EfLevel` | 884 | E5 | -8.88644241 | -8.88644241 | numbers.tex |
| `\EfNextLevel` | 885 | E5 | -8.79437891 | -8.79437891 | numbers.tex |
| `\EfPoneFlag` | 885 | E5 | none | none | numbers.tex |
| `\EfCorrect` | 887 | E5 | 9 | 9 | numbers.tex |
| `\EfPthreeFailed` | 889 | E5 | 3 | 3 | numbers.tex |
| `\EfFailFact` | 889 | E5 | 4 | 4 | numbers.tex |
| `\EfKcorrect` | 893 | E5 | 7 | 7 | numbers.tex |
| `\EfKtrunc` | 893 | E5 | 6 | 6 | numbers.tex |
| `\MutN` | 901 | E6 | 64 | 64 | numbers_apps.tex |
| `\MutSites` | 903 | E6 | 4,051 | 3639 | E6 sites_per_module, summed |
| `\MutKilled` | 903 | E6 | 45 | 36 | numbers_apps.tex |
| `\MutTimeouts` | 903 | E6 | 0 | (new) | numbers_apps.tex |
| `\MutSurvived` | 904 | E6 | 19 | 28 | numbers_apps.tex |
| `\MutSurvivorClasses` | 905 | E6 | (159 characters of table text) | (new) | E6 classification.json survivor_categories (classes assigned by rule) |
| `\MutScoreExact` | 925 | E6 | 0.703125 | 0.5625 | E6 summary killed / n |
| `\EtwoLimit` | 943 | E2 | 900 | 900 | E2 settings.certifier_timeout_s |
| `\CStwoMax` | 943 | E2 | 0.03 | 0.14 | numbers.tex |
| `\CSoneUoneMax` | 944 | E2 | 0.60 | 3.36 | numbers.tex |
| `\CSoneUoneMaxDim` | 944 | E2 | 48,620 | 48,620 | numbers.tex |
| `\CkTwentyTwoSoneTable` | 944 | E2 | 15.9 | (not in draft; 59 in E2_cost.md for 3.2.1) | numbers.tex % E2 data.json: S1.model_fidelity seconds of the chain N=22 (S^z=0, k=0) row, from the certificate Table e2 prints (MS-N05) |
| `\CkTwentyTwoDim` | 945 | E2 | 32,066 | (new) | numbers.tex |
| `\CmaxFeasibleDim` | 946 | E2 | 12,870 | 12,870 | numbers.tex |
| `\EtwoSquareSthree` | 947 | E2 | 100.7 | (new) | E2 square N=16 J2=0.0: S3 seconds |
| `\EtwoSquareTotal` | 947 | E2 | 310.7 | 758.7 | E2 square N=16 J2=0.0: certifier total seconds |
| `\EtwoSquareMiB` | 948 | E2 | 1,716 | 1651 | E2 square N=16 J2=0.0: certifier maxrss_mb, rounded up |
| `\CfillExponent` | 948 | E2 | 2.0 | 2.0 | numbers.tex |
| `\CfillNpoints` | 949 | E2 | 3 | 3 | numbers.tex |
| `\EtwoStops` | 949 | E2 | (192 characters of table text) | (new) | E2 rows whose S3 is not CERTIFIED, by recorded reason |
| `\CmaxFeasibleDimRounded` | 951 | E2 | 10^4} | 10^4 | numbers.tex |
| `\WoneBlocks` | 957 | E4 | 242 | 242 | numbers.tex |
| `\WoneN` | 958 | E4 | 16 | 16 | numbers.tex |
| `\WoneJtwo` | 958 | E4 | 0.3 | 0.3 | numbers.tex |
| `\WoneK` | 958 | E4 | 13 | 13 | numbers.tex |
| `\WoneRadius` | 959 | E4 | 3.3e-9 | 3.3e-9 | numbers.tex |
| `\WoneNext` | 960 | E4 | -5.708271753 | -5.708271753 | numbers.tex |
| `\WoneCert` | 960 | E4 | 21 | 53 | numbers.tex |
| `\WtwoQNBound` | 961 | E4 | 1.8e-11 | 1.8e-11 | numbers.tex |
| `\WtwoObs` | 962 | E4 | -1.342925102940 | -1.342925102940 | numbers.tex |
| `\WtwoObsBound` | 962 | E4 | 4.4e-12 | 4.7e-12 | numbers.tex |
| `\WtwoSpreadMin` | 963 | E4 | -0.68 | -0.66 | numbers.tex |
| `\WtwoSpreadMax` | 963 | E4 | -0.32 | -0.32 | numbers.tex |
| `\WthreeDimThin` | 964 | E4 | 1,048,576 | 1,048,576 | numbers.tex |
| `\WthreeRadius` | 965 | E4 | 2.0e-12 | 8.6e-12 | numbers.tex |
| `\WthreeProbe` | 965 | E4 | 1.1e-16 | 1.1e-16 | numbers.tex |
| `\EfourTableRows` | 980 | E5 | (484 characters of table text) | Table W4 rows (3.2.1 values) | E4 W4: system, dim, E0 (claimed), gap_lower_bound (down), radius (up) |
| `\EsevenRadiusMin` | 1027 | E7 | 1.20e-14 | 1.10e-14 | E7 smallest exact_radius, rounded down |
| `\EsevenRadiusMax` | 1027 | E7 | 4.35e-14 | 3.72e-14 | E7 largest exact_radius, rounded up |
| `\EsevenRatioMin` | 1027 | E7 | 59 | 65 | W4 radius over E7 exact radius, smallest, two digits rounded down |
| `\EsevenRatioMax` | 1028 | E7 | 8,400 | 8,200 | W4 radius over E7 exact radius, largest, two digits rounded up |
| `\EsevenMinSeconds` | 1030 | E7 | 95 | 238 | numbers_apps.tex |
| `\EsevenMaxSeconds` | 1030 | E7 | 254 | 684 | numbers_apps.tex |
| `\EsevenTableRows` | 1042 | E7 | (443 characters of table text) | Table E7 rows (3.2.1 values) | E7 E7: system, block_dim, E0 (claimed), exact_radius (up) |
| `\EsevenMGEzero` | 1048 | E7 | -7.499999999999958 | -7.499999999999966 | E7 Majumdar-Ghosh claimed E0 |
| `\EsevenMGk` | 1048 | E7 | 47 | 38 | E7 Majumdar-Ghosh E0 = -7.5 + k 2^-50 |
| `\EsevenMGDist` | 1048 | E7 | 4.175e-14 | 3.375e-14 | E7 /E0 + 7.5/, rounded up |
| `\EsevenMGRadius` | 1049 | E7 | 4.205e-14 | 3.393e-14 | E7 Majumdar-Ghosh exact_radius, rounded down |
| `\SymveigPtwoOutside` | 1059 | E8 (audit) | 58 | 58 | numbers_apps.tex % docs/symveig_audit.md: '58 of 64 true eigenvalues lie outside' (audit of symveig 1.0.0, staggered field 0.05 sigma^x, L = 6; not a run record |
| `\EeightConfigs` | 1061 | E8 | 17 | 17 | E8 number of configurations |
| `\EeightDmax` | 1062 | E8 | 4,096 | 4096 | E8 largest dimension |
| `\EeightMedianRatioMin` | 1063 | E8 | 17 | 17 | numbers_apps.tex |
| `\EeightMedianRatioMax` | 1063 | E8 | 29 | 29 | numbers_apps.tex |
| `\EeightSlopeOursMedian` | 1064 | E8 | 0.95 | 0.95 | numbers_apps.tex |
| `\EeightSlopeSymMedian` | 1064 | E8 | 1.45 | 1.48 | numbers_apps.tex |
| `\EeightSlopeOursMax` | 1065 | E8 | 1.05 | 1.05 | numbers_apps.tex |
| `\EeightSlopeSymMax` | 1065 | E8 | 1.47 | 1.47 | numbers_apps.tex |
| `\EeightSlowdownMin` | 1065 | E8 | 1.0 | 1.0 | numbers_apps.tex |
| `\EeightSlowdownMax` | 1066 | E8 | 2.0 | 2.0 | numbers_apps.tex |
| `\CrownHalfSectors` | 1084 | E9 | 128 | 128 | E9 spin_half.n_sectors |
| `\CrownHalfLargest` | 1085 | E9 | 3,890 | 3890 | E9 spin_half.largest_sector |
| `\CrownHalfExact` | 1087 | E9 | -0.5501582988212038 | -0.5501582988212038 | E9 spin_half.lower_bound (exact count, rounded down to binary64) |
| `\CrownHalfBound` | 1089 | E9 | -0.550158299 | -0.550158299 | numbers_apps.tex |
| `\CrownHalfEstimate` | 1090 | E9 | -0.5501582979 | -0.5501582979 | numbers_apps.tex |
| `\CrownHalfReducedPaper` | 1090 | E9 | -0.550158(2) | -0.550158(2) | numbers_apps.tex % literature: Kranitz & Penc, arXiv:2601.07800, Table I, reduced model Crown* (c3 = c12, c5 = 0) |
| `\CrownHalfHeadlinePaper` | 1092 | E9 | -0.549832(8) | -0.549832(8) | numbers_apps.tex % literature: Kranitz & Penc, arXiv:2601.07800, abstract and Table I, nine-coupling headline bound |
| `\CrownOneRingEzero` | 1136 | E9 | -8.617423181814 | -8.617423181814 | numbers_apps.tex % E9 spin1_printed.E0_ring (floating-point lowest eigenvalue of the spin-1 ring of 6; run-stack value) |
| `\CrownOneRingRadiusFP` | 1137 | E9 | 1.4e-13 | 1.4e-13 | numbers_apps.tex % E9 spin1_printed.E0_radius_standard_model, rounded up (RA-09) |
| `\CrownOneRingRadiusExact` | 1137 | E9 | 4.7e-15 | 5.1e-15 | numbers_apps.tex % E9 spin1_printed.E0_radius_exact, rounded up |
| `\CrownOneEigUpperDropped` | 1140 | E9 | -1.6380246425131772 | -1.6380246425131773 | E9 spin1_printed.eigenvalue_upper (digits in parentheses dropped), up |
| `\CrownOneEigUpperAppended` | 1141 | E9 | -1.6380239016053590 | (new) | recomputed from E9 spin1_printed with the digits in parentheses appended, up |
| `\CrownOneMarginMin` | 1141 | E9 | 5.038e-3 | 5.039643e-3 (first reading only) | smaller margin below the published bound over the two readings, rounded down |
| `\CrownOneNamedSectorA` | 1143 | E9 | -1.6329867 | -1.6329867 | numbers_apps.tex % E9 spin1_printed.named_sectors: lowest eigenvalue of the pair-spin class [0, 0, 0, 2, 0, 2] at the printed couplings (floating point, S^z=0 b |
| `\CrownOneNamedSectorB` | 1143 | E9 | -1.6329849 | -1.6329849 | numbers_apps.tex % E9 spin1_printed.named_sectors: lowest eigenvalue of the pair-spin class [0, 2, 2, 0, 2, 2] at the printed couplings (floating point, S^z=0 b |
| `\CrownOneEigUpper` | 1146 | E9 | -1.6380239 | -1.6380246 (first reading only) | E9 spin1_printed: weaker upper bound of the two readings, 7 decimals up |
| `\CrownOneClasses` | 1149 | E9 | 92 | 92 | E9 spin1_landscape.classes |
| `\CrownOneLandCone` | 1149 | E9 | 0.053975140683 | 0.05397514068 | E9 spin1_landscape.couplings.c1 |
| `\CrownOneLandCthree` | 1150 | E9 | 0.082882671381 | 0.08288267138 | E9 spin1_landscape.couplings.c3 |
| `\CrownOneLandscapeMin` | 1150 | E9 | -1.6343596 | -1.6343596 | numbers_apps.tex |
| `\CrownOneBigClassDim` | 1151 | E9 | 1,116,229 | 1,116,229 | numbers_apps.tex % E9 spin1_landscape: dim of the largest class ([4, 4, 4, 4, 4, 4]) |
| `\EtenKerStar` | 1176 | E10 | 16 | 16 | E10 kernel.star[0].vbs_rank |
| `\EtenKerSO` | 1176 | E10 | 64 | 64 | E10 kernel.square_octagon[0].vbs_rank |
| `\EtenKerDecHoney` | 1176 | E10 | 36 | 36 | E10 kernel.decorated_honeycomb[0].vbs_rank |
| `\EtenTableRows` | 1193 | E10 | (414 characters of table text) | Table E10 rows (criteria rounded inward in the draft) | E10 lattices: eta_upper, eta_published, criterion rounded up at 5 decimals |
| `\AKLTMaxExcessObserved` | 1199 | E10 | 2.0e-9 | 2.0e-9 | numbers_apps.tex % E10 lattices: max over lattices of eta_upper - eta_published (decorated_square), two digits, rounded up (IMP-27 / SS-15) |
| `\EtenSOSum` | 1199 | E10 | 0.8481546963604274 | 0.8481546963604274 | E10 square_octagon.sum_upper |
| `\DecSquareLargestBlock` | 1200 | E10 | 4034 | 4034 | numbers_apps.tex |
| `\DecSquareMinutes` | 1201 | E10 | 20 | 39 | numbers_apps.tex |
| `\MutNeedInspection` | 1487 | E6 | 10 | 18 (3.2.1); 19 (3.2.3) | numbers_apps.tex |
| `\RunESixSeconds` | 1513 | run (manifest) | 7,134.7 | 24,917.5 | manifest steps.E6.seconds |
