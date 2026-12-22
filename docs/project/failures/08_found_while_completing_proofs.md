# Found while the missing proofs were written, December 2026

Theorem 6, Proposition 7 and the exact layer had statements in `docs/theory.md` and no written proof. Writing the proofs
against the code (`docs/proofs/thm6_projector.md`, `docs/proofs/exact_layer.md`) found the faults below. All are corrected on the branch
`fix/review-dec22`; each has a test that fails on the code before the correction.

| Where | Fault | Effect | Correction | Test |
|---|---|---|---|---|
| `checker._plan_points` | `limit_denominator(2^40)` could move a count point across a component when two components are closer than about 1e-12 | a wrong claim could be CERTIFIED: for the levels -5e-12, -4e-12, 1.5e-15, 5e-13, 3e-6 the claim (1.5e-15 twice, 5e-13 twice) was | a rounded point stays in its gap, and the decision counts the claimed values below the point itself | `test_exact_s2.py::test_count_points_stay_on_their_side_of_close_components`, `::test_decision_counts_the_claimed_values_below_a_point_itself` |
| `checker._components` | intervals were merged in the order of the claimed values, so an interval of large radius could reach below its component | a claim consistent with the spectrum could be FAILED | order of the lower ends | `test_exact_s2.py::test_components_are_merged_in_the_order_of_their_lower_ends` |
| `checker._decide` | the count points beside a multiplet were a property of the plan, not of the decision | none known: every plan had them | the decision checks them | `test_exact_s2.py::test_decision_needs_a_point_in_the_gap_next_to_a_multiplet` |
| `exact_sectors` | the sector path did not test that the declared model is Hermitian | a count without meaning for a non-Hermitian model | FAILED, or an exception in `exact_count_below` | `test_exact_sectors.py::test_a_non_hermitian_model_is_refused_before_any_count` |
| `eigenspace.certify_observable` | the rounding of the g - 1 additions of the trace and the underflow of single products were not counted | the bound was not proved for clusters of more than three vectors; no violated bound was found | `trace_rounding` | `docs/proofs/verify_thm6_projector.py`, part R and its two controls |
| `certify._certify_window` | FAILED was read from the counts at the window edges, which include the collars | 3 of 211 correct random window claims were FAILED | counts at shifts strictly inside the window | `test_windows.py` |

The results that the project has published do not reach the first two faults. Experiment E7 and the spin-1 crown claim one
eigenvalue each, so there is one component; E9 and the nine-coupling calculation use counts at single points.
