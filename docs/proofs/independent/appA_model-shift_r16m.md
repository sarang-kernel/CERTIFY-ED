# Independent re-derivation, fourteenth round: the tenth amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its tenth amendment, the
remarks of the thirteenth round, and the code it names, without the proofs of section 2; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with each remark is in `docs/proofs/VERDICTS.md`
and in section 1 of `docs/proofs/appA_model-shift.md`.

**Review of the section 1 amendment (builder condition on `_finalize`; shift terms of S4)**

**Changed clauses**

M-1. Builder paragraph. Old: "apart from dropping exact zeros and the zero imaginary parts of a real spec, is a
condition on its code". New: "apart from dropping exact zeros and the imaginary parts of a real spec, which are
exactly ±0 where the build is finite, is a condition on its code, as in the Leak paragraph of the correction". The
rest of the sentence is only re-wrapped.

M-2. The S4 sentence in Lemma A3′. Old: "the shift terms of S4 are not part of this appendix: its cluster bounds rest
on Theorem 2′ and Theorem 4, the Davis-Kahan bound on `E-07_davis_kahan.md`, the labels on Corollary C12′ of
`labels_underflow.md`".

New:
- The shift terms of S4 are not part of this appendix, and that they are sound is a condition.
- The growth of the cluster bounds with the shift (ρ by 2.5 times it, ε by lip times it) is argued in a comment of
  `certify` and has no derivation document. This is an open item.
- Their rounding, about seven relative roundings under `up`, is covered by the factor 1 + 8u for normal operands. The
  scan ensures normal operands, and S4 stops under a finding.
- The Davis-Kahan term rests on E-07, and the labels on C12′.

The closing clause on exported radii is unchanged.

**Re-derivation of M-1**

1. `is_real` (spec.py 139–144) requires every coupling to have imaginary part 0, and an even number of "y" in every
   string.
2. `_apply_string` starts with `complex(coeff)`. For a real coupling the imaginary part is ±0.
3. By the hypotheses on `LocalSpace`, each factor is real, or purely imaginary with real part exactly 0. The
   Jordan–Wigner multiplier is ±1.0, which keeps that form.
4. NumPy's complex multiply computes (a+bi)(c+di) = (ac − bd) + (ad + bc)i. If one part of each operand is ±0 and all
   parts are finite, one component of the product is a sum of two ±0 terms. That sum is exactly ±0. The other
   component is one real product.
5. So the zero part alternates with each y. After an even number of y, the imaginary part is ±0.
6. Underflow of the nonzero component does not disturb this. A sum in `sum_duplicates` of ±0 parts is ±0.
7. With an infinite component, ∞·0 = nan appears in the other part at the next factor. That is the case the new clause
   excludes ("where the build is finite").
8. Outside that case, the build is not finite. The correction then gives Δ_builder = +∞ (branch (c)) from the
   `SpecOperator` sums, which do not depend on `_finalize`.
9. The clause is correct.
10. The cross-reference to the Leak paragraph ("`_finalize` ... correct is a condition") makes the two read as one
    condition.
11. The realness test that `_finalize` uses is still not named. Its code is not shown, so this remains part of the
    condition.

**Re-derivation of M-2**

Lines 1739–1748 read:
- lip = max(3.5, √((1+η)/(1−η)) + (1+η)/(1−η))
- ρ ← up(ρ + 2.5·eps_s3)
- ε ← up(ε + lip·eps_s3)

The stated growth (ρ by 2.5 times the shift, ε by lip times it) matches the code.

The comment's argument (lines 1740–1746) has these steps:
- The residual grows by at most √(1+η)·shift.
- The norm of the operator grows by at most the shift.
- The growth of ρ, (√(1+η) + δ)·shift, is below 2.5·shift. This uses the unstated bound √(1+η) + δ < 2.5.
- ε is 1-Lipschitz in w and in ρ, which gives 3.5.
- ε* grows by the second expression in lip.

No document derives this. Declaring it an open item is correct.

Rounding count:
- ρ: two roundings, the product and the sum (2.5 is exact).
- ε, longest chain: 1+η, 1−η, the division, the addition of the two terms, the product with eps_s3, and the final sum.
  That is six. The square-root branch contributes at most 5.5 (the root halves the error of the quotient).
- `up` adds one rounding of its own, and 1 + 8u = 1 + 2⁻⁵⁰ is exact.
- All terms are non-negative. The required inequality is (1 − u)^{k+1}(1 + 8u) ≥ 1. It holds for k + 1 ≤ 7, since
  (1−7u)(1+8u) = 1 + u − 56u² > 1. It fails for k + 1 = 8.
- So the count is at the limit. "About seven" must mean at most six before `up`, seven with it.

Normal operands:
- When audit is None, eps_s3 = eps_shift.
- The scan finds any positive eps_shift below 2⁻⁹⁰⁰ (line 1369). Without a finding, eps_s3 ≥ 2⁻⁹⁰⁰.
- 1 − η ≥ 2⁻⁵³ for η < 1.
- So every intermediate result above is at least 2⁻⁹⁰⁰ and is normal, provided the incoming ρ and ε are non-negative.
- Under a finding, S4 is INCONCLUSIVE at line 1702, before the cluster loop.
- With `underflow_check=False` there is no scan. The hypothesis is then assumed, not ensured.
- An infinite eps_s3 gives infinite ρ and ε. This is upward-safe.

The Davis-Kahan term (line 1782) and the labels (line 1837) receive eps_s3 and are deferred to E-07 and C12′. The
general clause "that they are sound is a condition" covers them.

**Previous remarks**

1. Resolved. The suggested wording was adopted, and it is correct (see M-1).
2. Partly resolved. The cross-reference to the Leak paragraph is added. The realness test (presumably
   `ModelSpec.is_real`) is not named.
3. Resolved as a condition. The wording is general rather than citing lines 1782 and 1837, but it covers them.
4. Stated as an open item ("has no derivation document").
5. Discharged in one sentence. The count should be stated exactly (remark 2 below).

**Other changes**

No other clause changed in meaning. I compared the builder paragraph, Lemmas A1–A3, Theorems A4 and A5, the
Correction, Hypothesis H, the Leak paragraph, Lemmas A1′–A3′, and the paragraphs after the S4 sentence. The only
differences outside M-1 and M-2 are line wrapping.

**Verdicts**
- M-1: AGREES-WITH-REMARKS.
- M-2: AGREES-WITH-REMARKS.
- Overall: AGREES-WITH-REMARKS. R-1 is resolved as a condition. R-4 is resolved as a condition plus an open item, with
  the rounding discharged.

**Remarks**

1. M-1. Name the realness test of `_finalize` (presumably `ModelSpec.is_real`). The clause relies on that test
   returning True only when the coupling imaginary parts are 0, every y-count is even, and only S^y has imaginary
   amplitudes.
2. M-2. Replace "about seven relative roundings" with "at most six roundings before `up` (the ε update; two for ρ),
   and (1 − u)⁷(1 + 8u) ≥ 1". The margin is exact at seven, so "about" is not enough.
3. M-2. "Which the scan ensures" holds only with `underflow_check=True`. With `underflow_check=False` the hypothesis
   is assumed. Also add that the incoming ρ and ε from `_cluster_bound` are non-negative, which normality of the sums
   needs.
4. M-2. The parenthesis "(…; Theorems 2′ and 4)" can be read as saying those theorems give the growth. Rephrase it,
   for example: "the bounds of Theorems 2′ and 4 for the operator used, grown by …". The open item should also record
   the comment's unstated hypothesis √(1+η) + δ < 2.5.
