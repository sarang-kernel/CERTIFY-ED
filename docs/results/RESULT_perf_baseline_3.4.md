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

## The baseline on dedicated cores of the Linux host

The Linux host is the shared machine of `RESULT_evidence_run_3.3.0.md` (Intel Xeon Platinum 8481C, 208 logical CPUs,
Ubuntu 24.04). Not recorded for 3.4.0 on this branch. The job that records it was prepared: `experiments/perf_points.py
--record tests/fixtures/perf_baseline_linux.json --repeat 5` on the four most idle of 16 pinned cores (idle share over
10 s from /proc/stat), nice 10, one thread, with nothing else of the job running, then `pytest --perf` against that
baseline three times on the idle cores, once with a busy loop on each of the four cores, and once against the committed
Windows baseline. On 8 December 2026 the host refused every submission (it asked for an access sign-in), so the job did
not run, and the limits stay what the section above says: round margins without a measured spread. The baseline on the
Linux host is open (`docs/project/failures/05_open_items.md`).
