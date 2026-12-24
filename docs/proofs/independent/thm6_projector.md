# thm6_projector: independent re-derivation

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived: (I - P)Q <= rho/sep by the midpoint argument, equal ranks, M^2 - I, rank 2g; Proposition 7 by Ostrowski; Lemma D by Weyl; Lemma R by count. Lemma S, before reading its proof: ||HQ - Q Lambda|| <= rho + sigma, w_H <= w_A + sigma, and Weyl moves the matching by sigma. So 2.5 and l are generous; the document's longer proof is also correct. `shifted_cluster_bounds` has at most six roundings under `up`. Tests: the shift +-sigma aligned with the residual: largest ratio 0.987 (residual), 0.813 (w), 0.620 (matching), 0 violations in 236. `certify_observable` refuses a non-Hermitian O (real and complex) and O_norm = 1e-9, -1, nan, '5'. Outward text: 600 000 conversions, 0 wrong. verify_thm6_projector.py --cases 60: 706 checks, 0 violations, all 7 controls detected.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | GAP |
| 9941aa8 | ERROR |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

The GAP at 8ba080c and the ERROR at 9941aa8 concern the total spin: the code used [H, S²] = 0 for a matrix that need not be the declared model, for state sets that S² leaves, and for coupling sums formed in binary64. Section 3 states the three conditions that the code now tests.

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Gap closed: six relative roundings lie inside `up` and ULP_MIN covers the subnormal product (40 000 cases and the old counterexample hold; adversarial script 0 violations).

| content of commit | verdict |
|---|---|
| 63d4826 | GAP |
| 33c1719 | AGREES |
| d854f86 | AGREES |

The GAP at 63d4826 was the row on `shifted_cluster_bound`: its product can be subnormal, which a relative guard does not cover. The code adds ULP_MIN.
