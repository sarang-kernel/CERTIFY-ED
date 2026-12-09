# Independent re-derivation, thirteenth round: the ninth amendment of section 1 after ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` before and after its ninth amendment (the
condition on `_finalize`; the shift terms of S4), the remarks of the twelfth round, and the code it names, without the
proofs of section 2; not a human check. UNVERIFIED (D-12). The text below is the re-derivation as written; what was
done with each remark is in `docs/proofs/VERDICTS.md` and in section 1 of `docs/proofs/appA_model-shift.md`.

Changed clauses

M-1. Builder paragraph. Inserted after "any order": "that `_finalize` changes no entry otherwise, apart from dropping
exact zeros and the zero imaginary parts of a real spec, is a condition on its code". The lines are reflowed. No other
words in the paragraph changed.

M-2. Records sentence near the end of Lemma A3′. Before: "the shift terms of S4 (the cluster bounds, Davis-Kahan, the
labels) belong to `E-07_davis_kahan.md` and to Corollary C12′ of `labels_underflow.md`, not to this appendix". After:
"the shift terms of S4 are not part of this appendix: its cluster bounds rest on Theorem 2′ and Theorem 4, the
Davis-Kahan bound on `E-07_davis_kahan.md`, the labels on Corollary C12′ of `labels_underflow.md`". The following
lines are reflowed.

Nothing else changed. I compared the rest of section 1 clause by clause, including the Correction, Hypothesis H, Leak,
A1′ to A3′, the scan sentences, the accuracy test and the last sentence. Apart from line breaks, it is identical.

Re-derivation of M-1

Lines 208–213 build H by `coo_matrix(...).tocsr()`. That step sums duplicates in some order, and `_finalize(H, spec)`
follows it. The body of `_finalize` is not shown, so a condition is the correct form. The two exceptions it allows
change no value.

Dropping exact zeros removes stored zeros only. Entries stay the floating-point sums, and p_{ij} still counts
monomials. A1′ and A2′ are therefore unaffected.

For zero imaginary parts, a real spec (`is_real`) has real couplings and an even number of y letters per string. The
other letters are real. `complex(coeff)` has imaginary part +0. Under the plain complex formula, (a + 0i)(f + 0i) has
imaginary part a·0 + 0·f = ±0. The two y factors give (a + 0i)(0 + bi) = ±0 + abi, and then (±0 + abi)(0 + ci) = −abc
+ (±0 + ab·0)i. So every finite monomial has imaginary part exactly ±0, and so does every sum of them. Dropping them
changes no value.

R-1 is resolved as a stated condition. Verdict M-1: AGREES-WITH-REMARKS (remarks 1, 2).

Re-derivation of M-2

The attribution is corrected for two of the three shift terms:
- Line 1782 passes `model_shift=eps_s3` to `sin_theta_davis_kahan`. That belongs to E-07.
- Line 1837 passes it to `labels_hook`. That belongs to Corollary C12′ (comment lines 1833–1835).
- Lines 1739–1748 are the cluster-bound shift terms. Naming Theorem 2′ and Theorem 4 there is closer to the code than
  "Davis-Kahan" was.

R-4 asked for one of two things. The first was a condition: that the named documents cover the shift terms of lines
1739–1749, 1782 and 1837. The second was to name a document for the cluster-bound shift or state it as open. The
amendment does neither.

"Rests on Theorem 2′ and Theorem 4" names theorems about the bounds for the operator used. It does not name where the
shift terms of those bounds are derived. The code has two such steps:
- The perturbation argument in comment lines 1740–1746. The residual grows by at most √(1+η) shift, ρ by less than 2.5
  shift, ε by at most 3.5 shift, ε* by (√((1+η)/(1−η)) + (1+η)/(1−η)) shift, and the larger factor is taken.
- The floating-point evaluation of lines 1746–1748.

Neither is placed in a document, stated as a condition, or stated as open. The sentence still reads as a fact that
some other document covers them.

The discharge R-4 offered is available and does not appear. It goes as follows.
- `lip` takes about five relative roundings: 1+η, 1−η, the quotient, the square root, and the sum, with the repeated
  quotient bitwise identical.
- `lip * eps_s3` adds one rounding, and the sum with `eps` one more. That is about seven in all. `up`'s factor 1 + 8u
  covers (1+u)^7 for normal operands.
- On line 1747, `2.5 * eps_s3` and the sum are two roundings, also covered.
- Normal operands hold here because S4 under an underflow finding stops at line 1702. So eps_s3 is 0 or at least 2⁻⁹⁰⁰
  when scanned. With `underflow_check=False` this is the assumed hypothesis.
- Line 1749 and lines 1756–1757 use `add_up` and `sub_down` and need nothing further.

R-4 is not resolved: it is neither discharged nor stated as a condition. Verdict M-2: GAP (remarks 3, 4, 5).

Unchanged meaning elsewhere

M-2 changes meaning only in the intended way: the cluster-bound attribution moves from E-07 to Theorems 2′ and 4. No
other clause changed. R-2, R-3, R-5, R-6 and R-7 to R-10 are untouched. That is consistent with this amendment
addressing only R-1 and R-4.

Remarks

1. M-1. The condition says that `_finalize` drops "the zero imaginary parts". Under an overflow, NumPy's complex
   multiply makes a nan imaginary part through ∞·0. If `_finalize` casts a real spec to real unconditionally, the
   condition as worded fails there. Soundness is not affected, for three reasons:
   - r̂ and ĉ come from `SpecOperator`, so branch (c) gives Δ_builder = +∞.
   - The Hermiticity test above `exact_max_dim` is then vacuous.
   - Below that threshold the test is exact and does not use H_ref.

   Suggested wording: "the imaginary parts of a real spec, which are exactly ±0 where the build is finite".
2. M-1. Name the realness test `_finalize` uses, presumably `ModelSpec.is_real`, and cross-refer to the Leak
   paragraph, which already makes "`_finalize` correct" a condition. The two conditions should read as one.
3. M-2. State the deferral as a condition, as R-4 asked: "that `E-07_davis_kahan.md` and Corollary C12′ cover the
   shift terms of lines 1782 and 1837 is a condition".
4. M-2. For lines 1739–1748, name the document that holds the perturbation argument of comment lines 1740–1746, or
   state it as open. Theorems 2′ and 4 bound ε and ρ for the operator used. They do not by themselves give the growth
   by 2.5 shift and lip · shift.
5. M-2. The rounding of lines 1746–1748 could be discharged here in one sentence, using the count in the re-derivation
   above. Otherwise it should be listed with the open items.

Overall: GAP. R-1 is resolved as a condition. R-4 is not resolved.
