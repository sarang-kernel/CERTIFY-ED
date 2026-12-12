# Changelog part: branch docs/d62-proofs (proof gaps, for 3.4.0)

Merge order: docs/d62-adopt (decision D-62, `docs/proofs/REVIEW_ROUNDS.md`) before this branch, whose Status lines and
tests name that decision; fix/numerics-3.4 changes functions that four verify scripts of this branch check
(C-07b, E-07, s4, c12), so whichever of the two merges second reruns those scripts with `tools/run_record.py`.

`certify_ed/sweep.py` (E-04). `h1_norm_bound` bounds the norm of a built H1 by the larger of its row and column sums,
since the build need not be exactly Hermitian (before, the row sums alone), and `term_norm_bound` takes the larger of
the row- and column-sum bounds of each local term, so that Lemma 4 needs no hypothesis on the letters (B can grow only
for a custom local space with a letter whose row and column sums differ). A sector scan builds its family from the
Hermitian parts of the stored blocks, which are the matrices its certificates concern, for B and for the affinity
defects. `tube_at` intersects the tubes of the two grid points of a segment only when both ranks are certified and
otherwise uses one grid point's tube. `certified_crossing_interval` records for each run whether the ranks of the two
eigenvalues are certified (`rank_certified`), merges only samples with the same relation and the same flags, and gives
a crossing interval only where the ranks are certified at every grid point of the two runs and of the interval
between them; otherwise it lists the interval under the new key `crossings_withheld` with the reason. A crossing
interval carries `defect_points`, the grid points with a positive affinity defect of either scan where the order of
the two levels can change without a crossing (named in the statement). Record texts change for every scan, also for
an exactly affine one with certified ranks: `B_source` ('row- and column-sum bound of the built H1 (+ builder shift)';
for a sector scan 'row-sum bound of the Hermitian part of the block H1_s = V0^H H1 V0'), the `family` text of a
sector scan, the `basis` and the `statement` of a crossing record (a relation without certified ranks reads 'the
eigenvalue of A in the tube of position k (rank not certified)', a withheld interval 'no crossing interval for [..]:
reason'), and the point and record hashes, since the certificate hash covers the fingerprint of the source
(`tests/test_sweep_e04.py`, eleven test functions).

`certify_ed/davis_kahan.py` (E-07): the statement text of `sin_theta_davis_kahan`, stored in the `davis_kahan_record`
of an eigenspace record, names the spectral-norm form of Lemma 1′ with √(1 + η)σ when the model shift σ is positive
(before, the Frobenius form in both cases); the bound is unchanged. `certify_ed/ozaki.py` (the D-03 draft, not used by
`certify()`): the stored `upper` of `ozaki_residual` is the sum of the two norm bounds rounded up, no longer rounded to
nearest, so `upper` and the `rel_bound` formed from it can grow by about a unit in the last place
(`tests/test_ozaki_upper.py`). The docstring of `variational._temple` names the proof route of the model shift; no
change in behaviour.

Documents: the ten GAP and ERROR rows of `docs/proofs/VERDICTS.md` are completed and re-derived (C-04, E-04, E-07,
int05, thm1, E-05, D-02, fp_modulus-up, s4_quantum-numbers, c12_labels); `C-07b_spectral_bounds.md` and
`D-03_ozaki_draft.md` are independently re-derived; the verify scripts of C-04, thm1, D-02, int05, E-07, E-05 and E-04
have new parts with negative controls, and since review round 17 `verify_E-04.py` checks the crossing rules with
ranks at some points (part G) and Lemma 4 without its hypothesis (part I), `verify_int05_underflow.py` has two
controls on T_N, `verify_modulus-up.py` checks the general sentence of the corollary with the path count as a control,
and `verify_E-05.py` a control that removes both σ terms. The general sentence of the corollary of `fp_modulus-up.md`
now counts the roundings of a product of two compound factors as the sum of their counts plus one (the count along
one path was too small, with an exact instance); Lemma U2b of `int05_underflow.md` and the corrected `upper` of D-03
have their independent re-derivations. Two adversarial scripts of the re-derivations were changed by the author on
review request, as their records state (`adversarial_resolutions_second.py`, `adversarial_completions_e04_e05_e07.py`).

Status lines: `tools/run_record.py` runs a verify script and writes a record with the command, the commit, the exit
status, the output and fingerprints of the script, of the content of the document and of its mapped functions, and
checks a Status line against it. No document of the branch has the status of D-62 yet (round 17 ended without three
APPROVE verdicts); eleven of the twelve changed documents state that legs (1) and (2) hold, with records made at
aa4bc16 (int05 at 77b3bc9 and E-04 at 5fb29f2, commits that leave the other documents unchanged), and `c12_labels.md`
stays UNVERIFIED (D-12), since INT-01 is checked in part. `tests/test_d62_records.py` checks these lines and accepts
the status phrase of D-62 only in a Status line of the form the decision gives that passes the check, including its
round in `docs/proofs/REVIEW_ROUNDS.md`; `tests/test_proofs_props.py` no longer removes the bare phrase before its word
check.

Round 17, item 1: `certify_ed/davis_kahan.py` (E-07): `sin_theta_davis_kahan` forms every product and the quotient of
s_DK and w′ with one step outward (`mul_up`, `div_up`, `add_up`), so the bound stays at or above s_DK when a product or
the quotient is subnormal or underflows; before, it returned 0.0 where s_DK is positive below the subnormal range, and
a subnormal residual product could lose a relative 30 % (`tests/test_davis_kahan.py`, twelve tests). The docstring of
`sweep.term_norm_bound` says that the letters' u and the product roundings are covered by the slack of
`inf_norm_upper`; no change in behaviour. Documents: the changes after the last re-derivation of each document,
including the helpers and constants added to every code mapping, are re-derived (`docs/proofs/independent/`, last
sections; five scripts with records in `docs/proofs/runs/adversarial_round17_*.txt`); C-07b and E-05 state hypothesis
H-cdot on the complex inner products of the kernels, E-04 the accounting of the letter roundings of Lemma 4, thm1 and
int05 that the constants of fp.py count as named with the file. Status lines follow D-62 as amended at d4dcfcf: each
names the commit of every re-derivation and the machine-check exceptions with their reasons, with records made at
1e0fff0, 06d6731 or 92e94b3. `tools/run_record.py` compares the content up to status labels and dates, reads any number
of further re-derivations and accepts a GAP or ERROR in the chain only when a later re-derivation agrees;
`docs/proofs/REVIEW_ROUNDS.md` has the column of the documents each round covered.

Stage 2 of 3.4.0 (9 December): the branch merges integ/final (3cd2d34) and then main at 81835ab, c2af9f1 and
9eaa775 (77e89d0, c64f183, c1dbfb2); the merges of main change `checker.first_non_hermitian_pair` and the docstring
of `checker.exact_eigenpair_radii`, which no derivation document maps, and no file under docs/proofs. C-04, C-07b,
D-02, E-05, E-07 and thm1 state Assumption C of `labels_underflow.md` for complex data (218ff9c); the Code
paragraph of C-07b names the helpers that the merged `_chebyshev_moments` calls, and Lemma 5 (a) of E-07 states the
bound that `commutator_bound` returns, with its refusal for n > 2²⁶. The changes merged from integ/final and those
of 218ff9c are re-derived (`docs/proofs/independent/`, last sections; `adversarial_r18_certify.py`,
`adversarial_r18_labels.py`, `adversarial_r18_changes.py` and `adversarial_k6.py`, with records in
`docs/proofs/runs/` that state the corrections each script needed), and the verify scripts were run again for every
document whose content or mapped functions changed (records at 3cd2d34, 218ff9c and 78eb202). `verify_C-07b.py`
reports its halved graded control for information, since that control measures the margin of the rounding term; the
counted controls are unchanged. At 78eb202 the code mappings of C-07b, D-02 and E-05 also name `fp.GUARD_RANGE_MAX`
and `certify._NORMAL_MIN`, constants that their mapped functions use (re-derived, AGREES), and
`tests/test_d62_records.py` lists `moments.UNDERFLOW_MODEL` with the other assumption strings on which no bound
relies. With Lemma F of `labels_underflow.md` the no-underflow hypothesis INT-01 of s4, c12, E-07 and C-07b is
enforced by the code, so all twelve documents of the branch state that legs (1) and (2) hold; their final Status
lines, with the fields for the statements they rest on and for open conditions, are on the branch
`docs/d62-proofs-final` and wait for round 17b. `tools/run_record.py` reads these fields and an earlier round for a
part, and checks that each derivation document named in the content of a document with the status has the status in
the same tree or is named under "rests on" at the evidence commit, with its content unchanged since;
`tests/test_d62_records.py` tests this with three negative controls. The eighteen derivation documents without a
status name in one sentence the evidence they lack under D-62. The assumption strings of the code are left for the
relabelling after round 17b.
