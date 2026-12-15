# RESULT_perf_baseline_3.4.md: the limits of `pytest --perf` and what was measured against them

`tests/test_perf_regression.py` (run with `pytest --perf` or `CERTIFY_ED_PERF=1`) measures the four small E2 points of
`experiments/perf_points.py` (chain N=12 and N=14 in the U(1) block, chain N=16 and N=18 in the k=0 block; dimensions
810 to 3432) and compares each with a baseline: the statuses must be equal, the certify() time at most TIME_FACTOR
times the baseline plus TIME_SLACK_S, and the peak resident memory at most MEMORY_FACTOR times the baseline plus
MEMORY_SLACK_MB. This document records where the four limits come from and what was measured against them for 3.4.0.

## Where the limits come from

The test came with 3.3.0 (roadmap H-04, CHANGELOG section 3.3.0). Its limits, TIME_FACTOR 2.0 with TIME_SLACK_S 2 s
and MEMORY_FACTOR 1.5 with MEMORY_SLACK_MB 64 MB, were set then as round margins; no measured spread stands behind
them. The committed baseline, `tests/fixtures/perf_baseline.json`, is not a measurement of its own: it copies the four
rows of the E2 record of the 3.2.1 evidence run (`--from-run`), made on the release machine (Windows, Intel i5-1135G7,
8 logical cores, 15.8 GiB, 5 November 2026, certify_ed 3.2.1, one BLAS thread) while two experiments ran in parallel.

| point | baseline certify() s | time limit s | baseline peak MB | memory limit MB |
|---|---|---|---|---|
| chain N=12 u1 | 1.59 | 5.17 | 66.9 | 164 |
| chain N=14 u1 | 14.05 | 30.10 | 165.5 | 312 |
| chain N=16 k0 | 1.98 | 5.96 | 81.7 | 186 |
| chain N=18 k0 | 4.96 | 11.93 | 170.8 | 320 |

Since 3.4.0 the baseline file can be chosen with the environment variable `CERTIFY_ED_PERF_BASELINE`, so that a
machine that runs the test can compare with a baseline recorded on itself (`python experiments/perf_points.py --record
FILE --repeat 5`).

## Measured on the release machine under load (8 December 2026)

At commit 1bc49a62 the test ran once on the release machine against the committed baseline, with one BLAS thread and
with other work running: five other development processes of similar weight shared the machine, which had about three
free cores and 2 GB of free memory. The record is `docs/results/perf_check_windows_20261208.json`.

| point | certify() s | ratio to baseline | time limit s | peak MB | ratio to baseline | result |
|---|---|---|---|---|---|---|
| chain N=12 u1 | 3.02 | 1.90 | 5.17 | 67 | 1.00 | passed |
| chain N=14 u1 | 36.80 | 2.62 | 30.10 | 166 | 1.00 | failed (time) |
| chain N=16 k0 | 7.17 | 3.62 | 5.96 | 81 | 0.99 | failed (time) |
| chain N=18 k0 | 16.86 | 3.40 | 11.93 | 171 | 1.00 | failed (time) |

The statuses equal the baseline's at every point, and the peak memory equals it within one percent. The times are 1.9
to 3.6 times the baseline, beyond the factor 2 at three points. A loaded machine thus fails the time limits, and the
memory limit has a margin of about 1.5 that this measurement does not use. The time limits are a statement about an
idle machine, and a baseline is meaningful only for the machine and the load it was recorded under.

## The baseline on four pinned cores of the Linux host (9 December 2026)

The Linux host is the shared machine of `RESULT_evidence_run_3.3.0.md` (Intel Xeon Platinum 8481C, 208 logical CPUs,
Ubuntu 24.04). At commit b96a494 (source and tests not dirty) `experiments/perf_points.py --record
tests/fixtures/perf_baseline_linux.json --repeat 5` ran on the four most idle of 16 pinned cores (cores 192, 193, 198
and 204, idle shares 0.87 to 0.96 over 10 s from /proc/stat), nice 10, one thread, with nothing else of the job
running, on Python 3.11.16, numpy 2.4.4, scipy 1.17.1 and QuSpin 1.0.1. Other users' work kept the host's load average
near 70 on other cores during the run. The file was committed as d00921f. Its `certifier.total` at each point is the
smallest of the five runs. Its machine block describes the host (208 CPUs, 1842.6 GiB), not the four pinned cores.
The outputs of the run are in `docs/results/perf_linux_20261209/` (`run.txt` with the cores, the load and the exit
codes, `perf_record.txt`, and the five checks below).

| point | the five runs, s | baseline (smallest), s | largest / smallest | peak MB |
|---|---|---|---|---|
| chain N=12 u1 | 0.566, 0.237, 0.236, 0.221, 0.220 | 0.220 | 2.57 (1.07 without the first run) | 81 |
| chain N=14 u1 | 3.588, 3.575, 3.609, 3.613, 3.625 | 3.575 | 1.01 | 180 |
| chain N=16 k0 | 0.273, 0.270, 0.269, 0.282, 0.269 | 0.269 | 1.05 | 89 |
| chain N=18 k0 | 1.710, 1.683, 1.683, 1.734, 1.721 | 1.683 | 1.03 | 195 |

Then `pytest --perf` ran five times on the same cores, with `CERTIFY_ED_PERF_BASELINE` set to the new file: three
times with the cores idle, once with a busy loop on each of the four cores, and once against the committed Windows
baseline. Each run passed all five tests.

| point | time limit s | idle 1, 2, 3, s | busy loop, s (share of the limit) | against the Windows baseline, s (limit) |
|---|---|---|---|---|
| chain N=12 u1 | 2.44 | 0.22, 0.22, 0.22 | 0.44 (0.18) | 0.22 (5.17) |
| chain N=14 u1 | 9.15 | 3.61, 3.65, 3.61 | 7.36 (0.80) | 3.59 (30.10) |
| chain N=16 k0 | 2.54 | 0.29, 0.28, 0.27 | 0.56 (0.22) | 0.27 (5.96) |
| chain N=18 k0 | 5.37 | 1.80, 1.74, 1.72 | 3.70 (0.69) | 1.75 (11.93) |

The idle runs are at most 1.08 times the baseline. With a busy loop beside them they take 2.0 to 2.2 times the baseline
and still pass, with N=14 at 0.80 of its limit. The peak memory of every run lies between 80 and 197 MB, against limits
of 185 to 356 MB (164 to 320 MB in the run against the Windows baseline). The limits were checked against this run but
not re-derived from its spread: they stay the round margins of 3.3.0 (time factor 2 plus 2 s, memory factor 1.5 plus 64
MB), and at the small points the 2 s dominates (2.44 s for a baseline of 0.22 s). The first repeat at N=12 (0.566 s
against 0.220 s) shows why the baseline takes the smallest of five runs. The baseline of the Linux host is thus
recorded, and the item of `docs/project/failures/05_open_items.md` is closed.
