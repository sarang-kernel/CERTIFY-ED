# Independent re-derivation: labels_underflow (Lemmas X, A, I, K and F and the corollaries S4' and C12')

This document was written on 2026-12-08 as the third leg of rule D-12 (the independent re-derivation). It is not a
human check. Its inputs were the header, the 'Context' and section 1 of `docs/proofs/labels_underflow.md` at commit
9b9a18a (branch fix/numerics-3.4), the code excerpts of `certify_ed/fp.py`, `certify_ed/eigenspace.py` and
`certify_ed/davis_kahan.py` at that commit, and the statements cited as inputs: model M-RN, Lemmas N, G, Q, C and E
and Corollary S4 of `docs/proofs/s4_quantum-numbers.md`; model M-U and Lemma U1 of `docs/proofs/int05_underflow.md`;
Lemma M and its corollary of `docs/proofs/fp_modulus-up.md`; Lemma 5 of `docs/proofs/E-07_davis_kahan.md`. It was
written before the author's proof (sections 2 to 6) was read. The adversarial script is
`docs/proofs/independent/adversarial_labels_underflow.py`. Its output is
`docs/proofs/runs/adversarial_labels_underflow.txt`.

**UNVERIFIED (D-12):** this document is the independent leg only.
It is not checked by Sarang, and nothing below says it is.

Not among the inputs, and therefore not checked here: the value of `fp._GUARD`, `fp.underflow_scan`,
`fp.modulus_up` (used only through Lemma M), `fp.lower_float`, `precision.summed`, `precision.binary64` and
`precision.needs_summing`. Where a proof below depends on one of them, the property it uses is stated.

## 0 Statement as read

**Notation and facts used throughout.** u = 2⁻⁵³, u_min = 2⁻¹⁰⁷⁵, ULP_MIN = 2⁻¹⁰⁷⁴, Ω the largest finite binary64
number, γ_k = ku/(1 − ku) for ku < 1/2. The following facts are used below:

- (F1) Rounding to nearest is monotone: x ≤ y implies fl(x) ≤ fl(y), and fl(x) = x for binary64 x.
- (F2) For an exact result z ≥ 0 whose rounded value is at least 2⁻¹⁰²², z/(1 + u) ≤ fl(z) ≤ z(1 + u). If the
  rounded value is +∞, then fl(z) ≥ z. For an exact result z ≥ 0 in the subnormal range, |fl(z) − z| ≤ u_min.
- (F3) Every finite binary64 number is an integer multiple of 2⁻¹⁰⁷⁴. A multiple of 2⁻¹⁰⁷⁴ with magnitude below
  2⁻¹⁰²¹ is a binary64 number. So a sum or difference of two binary64 numbers is exact when its exact value has
  magnitude below 2⁻¹⁰²¹. This is the η = 0 of M-U for + and −.
- (F4) In binary64, +, −, × and halving never turn ±∞ or nan into a finite number (∞ · 0 = nan, ∞ − ∞ = nan).
  Hence if a final result is finite, no operation it depends on through a nonzero factor overflowed.
- (Γ) Higham, Lemma 3.3: γ_a + γ_b + γ_aγ_b ≤ γ_{a+b}, and (1 + u)γ_k + u ≤ γ_{k+1}. Also γ_a − γ_b ≥ (a − b)u
  for a > b.

**Model.** This is M-RN with M-U as recalled in the statement. An inner product of k terms, in any order and with
or without FMA, has two parts:

- a δ-part bounded by γ̇_k Σ|a_j||b_j|. Here γ̇_k = γ_k for real data. For complex data, Assumption C gives
  c_k = √2γ_{k+1} ≤ 2γ_{k+4}.
- an η-part bounded by κk(1 + γ_{k−1})u_min, with κ = 1 for real data. For complex data Lemma U1 gives at most
  6k u_min in modulus, and the factor (1 + γ_{k−1}) is already inside that 6.

Throughout, k is the number of products actually formed.

**Assumption C, as read.** For complex data, the δ-part of each inner product evaluated by NumPy's BLAS or by
SciPy's sparse products is at most √2γ_{k+1} Σ|a_j||b_j|. The statement names two evaluation orders that satisfy
this: (i) products first, then summed per component in any order; (ii) four real sums accumulated separately and
combined at the end. It names one order that does not: (iii) one chain of 2k real operations per component.

**Lemma X, as read.**

- Inputs: e₁..e_g are binary64 numbers, B is a binary64 number, and L or V are read exactly by `_exact_real`.
- Refusals: the decision returns ok = False with a reason when B, an e_i, L or an element of V is not finite,
  when L ≤ 0, or when V is empty.
- Labels: ℓ_i = round_half_even(e_i/L)·L, or an element of V nearest to e_i.
- Decision: ok ⇔ (B < h) and (|ℓ_i − e_i| ≤ B for every i), in exact arithmetic. Here h = L/2 or half the least
  gap of the sorted list V, with no condition B < h when V has one element.
- Range: when the condition holds but some ℓ_i has no finite nearest binary64 number, ok = False with a reason.
- Consequence: if ok and q_i ∈ ℤL (or q_i ∈ V) with |q_i − e_i| ≤ B, then q_i = ℓ_i.

**Lemma A, as read.** For a count c of a type accepted by Lemma C, `umin_term(c)` is +∞ or at least c·u_min. It is
+∞ when c is negative, not real, or above Ω. Assumed: `math.ldexp` is faithful.

**Lemma I, as read.** Let W be a stored real or complex matrix, summed, with finite entries and at most w ≤ 2²⁶
stored entries per row. Then `inf_norm_upper(W)` ≥ max_i Σ_j |W_ij| for entries of any magnitude. Assumed, for
sparse W: SciPy's row sum is a floating-point sum of the stored values of the row in some order.

**Lemma K, as read.** Let H and S be stored n × n matrices, summed, with finite entries, n ≤ 2²⁶, and Assumption C
for complex data. Then the returned bound c satisfies:

- c = +∞ when H or S is not exactly Hermitian, or when a stored entry of C = fl(fl(HS) − fl(SH)), P̂ = fl(|H|↑|S|↑)
  or Q̂ = fl(|S|↑|H|↑) is not finite;
- otherwise c = +∞ or c ≥ ‖HS − SH‖_∞ ≥ ‖HS − SH‖₂.

The formation of c is as in the code excerpt: W = (|C|↑ + E)↑ with E = (k_H P̂ ↑ + k_S Q̂ ↑)↑, and
c = add_up(inf_norm_upper(W), umin_term(2w_Hw_S(κ + 2))).

**Lemma F, as read.** Hypotheses:

- S is Hermitian, summed, with finite entries. Every component of every entry is 0 or at least 2⁻⁹⁰⁰ in modulus.
- X is an n × g binary64 matrix, η ≥ ‖XᴴX − I‖₂ with η < 1, and S_r ≥ ‖S‖_∞.
- w_S ≤ n ≤ 2²⁶, g < 2²⁴, and Assumption C for complex data.
- Y = fl(SX), Z = fl(XᴴY) and M̂ = fl((Z + Zᴴ)/2), as in the code, with M̂ finite.

Conclusion: ‖M̂ − XᴴSX‖₂ ≤ γ S_r(1 + η)g, with γ = γ_{w_S+n+4} for real data and 2γ_{w_S+n+8} for complex data.
The statement says the condition on S and the finiteness of M̂ cannot be dropped.

**Corollaries S4′ and C12′, as read.**

- S4′: the INT-01 hypothesis of Corollary S4 is replaced by the hypothesis of Lemma F on S. It is checked by the
  scan of S alone and by the finiteness of M̂, with Assumption C for complex data. Lemma X then turns the interval
  statement into labels, under the lattice or value hypothesis.
- C12′: the same replacement. In addition, the c that `labels_hook` passes bounds ‖[A, S]‖₂ by Lemma K, for the
  stored reference matrix A (after summing and exact widening).

## 1 Lemma X

**X.1 The exact reading.** `_exact_real` maps the accepted types as follows:

- A 0-d array is unwrapped with `x[()]`.
- bool and `np.bool_` give None.
- A NumPy integer becomes `Fraction(int(x))`, which is exact.
- A NumPy floating scalar is refused when not finite. Otherwise it becomes `Fraction(float(x))` when its width is
  at most 8 bytes; this is exact because binary16, binary32 and binary64 values are binary64 numbers. A wider
  scalar becomes `Fraction(*x.as_integer_ratio())`, which is exact.
- A Decimal is read only when finite and either zero or with adjusted exponent in [−2000, 2000], as `Fraction(x)`,
  which is exact. The size of that Fraction is linear in the number of digits plus 2000. sNaN and NaN are refused
  by `is_finite`.
- A Python float is refused when not finite, else read as `Fraction(x)`, which is exact.
- Any `numbers.Rational` (int, Fraction) becomes `Fraction(numerator, denominator)`, which is exact.
- Everything else gives None. This includes str, complex and `np.complexfloating`, which is not a subclass of
  `np.floating`.

So every accepted value is the exact real number it denotes, as the statement says.

The computed eigenvalues are first passed through `np.asarray(est, dtype=float)`. For binary64 input this is the
identity. For wider floating input it rounds, which is outside the hypothesis "e_i binary64". Input that NumPy
cannot convert raises instead of returning ok = False (R-2).

**X.2 The labels.**

- *Lattice case.* For L > 0, `round(x / L)` on a Fraction returns the integer nearest to x/L with ties to even
  (`Fraction.__round__` without ndigits). `* L` is exact, so ℓ_i = k_iL exactly. Zero, negative and non-finite L
  are refused before this point.
- *Value case.* The list V is sorted as Fractions. `min(av, key=abs(a - x))` returns an element of V at least
  distance from e_i; on a tie it returns the smaller one. h is half the least difference of consecutive elements,
  which is 0 when an element repeats, and h is None for one element.

**X.3 The decision is exact.** `B < half` and `abs(v - x) <= B` compare Fractions, so every comparison is exact.
This gives the displayed equivalence. With an empty e, `all(...)` is True and ok = (h is None or B < h). Ties
between lattice points or between values do not affect ok: a tie means |ℓ_i − e_i| ≥ h > B.

**X.4 The consequence.**

- Lattice case. Suppose ok and q_i ∈ ℤL with |q_i − e_i| ≤ B. Then |q_i − ℓ_i| ≤ |q_i − e_i| + |e_i − ℓ_i| ≤ 2B.
  Since B < h = L/2, this is below L. Two elements of ℤL closer than L are equal, so q_i = ℓ_i.
- Value case with two or more distinct elements. Two different elements of V are at least 2h apart, and
  |q_i − ℓ_i| ≤ 2B < 2h, so q_i = ℓ_i.
- One element. q_i = ℓ_i trivially.
- Repeated element. h = 0, so ok needs B < 0. Then |ℓ_i − e_i| ≤ B < 0 is impossible, so ok can hold only with
  an empty e, and the consequence is vacuous.

Where the hypotheses are used: B < h, and the exact reading of L and V. The consequence is about ℤL for the exact
L that was passed, for example ℤ·fl(0.1) for the float 0.1 (R-3).

**X.5 The binary64 range.** `float(v)` on a Fraction is `numerator / denominator`, a correctly rounded integer
division in CPython. It raises OverflowError exactly when the rounded result would be ±∞. Values in [Ω, Ω + 2⁹⁷⁰)
round to Ω and do not raise. So the code sets ok = False with a reason exactly as stated.

A label beyond the range can occur together with ok. Example: L = 3·10³⁰⁸ as a Python int, e = Ω and
B ∈ [L − Ω, L/2). Labels in the subnormal range, or below 2⁻¹⁰⁷⁵, round without an exception. `_record_labels` then
records `certified_values_exact` because `Fraction(v) != x`. This matches the statement.

**X.6 The callers.**

- `certify_quantum_numbers` decides when `allowed_values is not None or lattice`, and only when
  `commutation_certified` holds and the bound is finite.
- `approximate_symmetry_label` decides on the same condition.
- `_label_decision` uses V when V is given, even if L is also given.
- A falsy lattice (0, 0.0, −0.0, Fraction(0), Decimal('0'), None) means no lattice and gives CERTIFIED-INTERVALS.
- A truthy non-number (nan, a negative number, True) reaches `_label_decision` and gives ok = False with a reason.

This matches the statement.

**X.7 The context claim on the 3.3.1 decision.** This is not part of the lemma, but it was checked.

*Lattices 1/2 and 1.* The quotient est/L is exact unless it overflows; an overflow gives ∞ and no decision.
`np.round` rounds to nearest with ties to even. The product k·L is exact. The difference with est is exact by
Sterbenz' lemma: |est − kL| ≤ L/2 with k ≥ 1 gives kL/2 ≤ est ≤ 2kL, and k = 0 gives a difference of est itself.

*General lattice.* The claim that this decision is not exact holds. Take L = fl(0.1) = 0x1.999999999999ap−4 and
e = fl(0.3) = 0x1.3333333333333p−2.

- fl(e/L) = 2.9999999999999996 rounds to 3, and fl(3L) = 0x1.3333333333334p−2. So the binary64 difference is 2⁻⁵⁴.
- The exact label is ℓ = 3L = 0x1.33333333333338p−2, so |ℓ − e| = 2⁻⁵⁵.
- With B = 2⁻⁵⁵ the old decision refuses and the exact decision accepts (conservative).
- With e = 0x1.3333333333334p−2 and B = 2⁻⁵⁶ the old decision accepts (difference 0) and the exact decision
  refuses, since |ℓ − e| = 2⁻⁵⁵ (not conservative).

**X.8 Anything false, imprecise or unused.**

- (a) "a repeated element gives h = 0 and ok = False" is false for an empty e with B < 0. Then ok = (B < 0) is True,
  with no labels. The same holds for a lattice. It is harmless but contradicts the sentence (R-1).
- (b) A non-convertible est raises instead of returning a reason (R-2).
- (c) Ints and Fractions have no size limit. Their cost is linear in the input size, so the stated reason for the
  Decimal limit does not apply to them. No change is needed.

## 2 Lemma A

Write c for the exact count and (f, ok) = `upper_float(c, nonnegative=True)` (Lemma C).

- *Refused counts.* If ok is False, the count is negative, nan, not real, or a bool, and the result is +∞.
- *Above the range.* If f = +∞, the count exceeds Ω; this includes counts in (Ω, Ω + 2⁹⁷⁰), which Lemma C steps up
  to +∞. The result is +∞.
- *Finite counts.* Otherwise f is finite with f ≥ c ≥ 0. A count of −0.0 or Decimal('-0') gives f = −0.0, and the
  argument below still applies.

Let r = `math.ldexp(f, −1075)`. The exact value f·2⁻¹⁰⁷⁵ is at most Ω·2⁻¹⁰⁷⁵ < 2⁻⁵⁰, so it does not overflow.

- **Normal case.** If f·2⁻¹⁰⁷⁵ ≥ 2⁻¹⁰²², then f·2⁻¹⁰⁷⁵ is a binary64 number: same significand, exponent in range.
  So r is exact under any faithful rounding.
- **Subnormal case.** Otherwise the exact value lies in [0, 2⁻¹⁰²²). Faithful rounding returns one of the two
  neighbouring multiples of 2⁻¹⁰⁷⁴, so r > f·2⁻¹⁰⁷⁵ − 2⁻¹⁰⁷⁴.
- **The final sum.** Then r + ULP_MIN is computed.
  - If r < 2⁻¹⁰²¹, the sum is exact by (F3). It is greater than f·2⁻¹⁰⁷⁵ − 2⁻¹⁰⁷⁴ + 2⁻¹⁰⁷⁴ = f·u_min in the
    subnormal case, and at least r = f·u_min in the normal case.
  - If r ≥ 2⁻¹⁰²¹, then r is exact (normal case) and fl(r + ULP_MIN) ≥ fl(r) = r by (F1).

In all cases the result is at least f·u_min ≥ c·u_min.

Where the assumption is used: only faithfulness of `ldexp` in the subnormal case, together with the full ULP_MIN
that is added. Correct rounding is not needed. The docstring of `umin_term` says the scaling "rounds to the
subnormal grid by at most u_min", which is the correctly rounded case. The proof does not use that and is
consistent with the weaker assumption (R-5). `math.ldexp` and the float addition are Python operations, so NumPy's
`errstate` traps do not apply.

Nothing in the statement is false. The type list "one of the types of Lemma C" matches the code, and Lemma C
refuses bool.

## 3 Lemma I

Let W be as in the lemma, and let m_ij be the modulus that the code sums for each stored entry.

- Real data: m_ij = |W_ij|, exact (`abs`, or Lemma M (iv)).
- Complex data: m_ij ≥ |W_ij| by Lemma M (i).
- A modulus may be +∞; the bound is then +∞, which is allowed.

Let Σ_i = Σ_j m_ij, exact, so Σ_i ≥ Σ_j |W_ij|. Let s_i be the computed row sum.

- Dense W: `modulus_up(W).sum(axis=1)`. This is NumPy's pairwise summation, which is a binary tree of additions.
- Sparse W: by the assumption, a sum of the stored values in some order. SciPy's `reduceat` is sequential. An empty
  row gives 0.

In every case each term passes through at most w − 1 additions. Here w = the number of columns for dense W and
the largest number of stored entries in a row for sparse W, which is the code's `width`.

**Step 1 (additions only).** Additions have η = 0 in every range (F3 and M-U), and the terms are non-negative.
So s_i ≥ Σ_i/(1 + u)^{w−1}. If some partial sum overflows, s_i = +∞ ≥ Σ_i.

**Step 2 (small rows are exact).** If Σ_i < 2⁻¹⁰²¹, every partial sum is a sum of non-negative binary64 numbers
below 2⁻¹⁰²¹. By (F3) every addition is exact, so s_i = Σ_i.

**Step 3 (the factors).** Let k = w + 1. In `gamma(k)`:

- nu = ku is exact, since k < 2⁵³.
- 1 − ku is exact: it lies in [1/2, 1), where the spacing is 2⁻⁵³.
- The quotient is at least ku, and ku is a binary64 number, so by (F1) γ̂ = fl(ku/(1 − ku)) ≥ ku.
- So a = fl(1 + γ̂) ≥ (1 + ku)/(1 + u) by (F2), and a ≥ 1 by (F1).
- Let G = `_GUARD`. Its value is not in the inputs. The proof needs G ≥ 1 + 2u, which holds for every binary64
  number G > 1.

The code returns p = fl(fl(m·a)·G), with m = max_i s_i (exact).

**Step 4 (the case split).** Let i* be a row with Σ_{i*} = ‖W‖_∞ (in moduli). Then m ≥ s_{i*}.

- (i) m < 2⁻¹⁰²² (subnormal). By Step 1, Σ_{i*} ≤ s_{i*}(1 + u)^{w−1} < 2⁻¹⁰²¹. By Step 2, s_{i*} = Σ_{i*}. Since
  a ≥ 1 and G ≥ 1, (F1) gives fl(m·a) ≥ m and p ≥ m. So p ≥ Σ_{i*}. In this range the factors (1 + γ) and G do
  nothing, and the bound comes from the exactness of the additions.
- (ii) m ≥ 2⁻¹⁰²². Both products are at least m and hence normal, or +∞. By (F2),
  p ≥ m·a·G/(1 + u)² ≥ Σ_{i*}(1 + ku)G/(1 + u)^{k+1}.

  For x ≤ 1, eˣ ≤ 1 + x + x², so (1 + u)^{k+1} ≤ 1 + (k + 1)u + (k + 1)²u². On the other side,
  (1 + ku)(1 + 2u) ≥ 1 + (k + 1)u + u. So p ≥ Σ_{i*} when (k + 1)²u ≤ 1, that is when w + 2 ≤ 2^{26.5}. The
  hypothesis w ≤ 2²⁶ gives this.

So `inf_norm_upper(W)` ≥ ‖W‖_∞.

Where the hypotheses are used:

- the finite entries, through M-U;
- w ≤ 2²⁶ and G ≥ 1 + 2u, only in case (ii);
- the SciPy assumption, for the order of the additions.

Without the guard (G = 1) the bound can fail in case (ii) by a relative O((wu)²). So, unlike the guard `up()` of
Lemma E, this guard is used (R-6). The code does not check w ≤ 2²⁶ (R-7). Nothing in the statement is false.

## 4 Lemma K

**Setting.** H and S are the CSR copies (summed, widened exactly). w_H and w_S are the largest numbers of stored
entries in a row; the code takes w ≥ 1. P = |H||S| and Q = |S||H| are the exact products of the exact moduli.

For each position (i, j), N^{HS}_ij is the number of index pairs (k) with H_ik and S_kj both stored. SciPy's
`csr_matmat` forms exactly these products. N^{SH}_ij is defined likewise. Then for every row i:

Σ_j N^{HS}_ij = Σ_{k : H_ik stored} (stored entries of row k of S) ≤ w_H w_S,

and likewise Σ_j N^{SH}_ij ≤ w_S w_H. Also N^{HS}_ij ≤ w_H and N^{SH}_ij ≤ w_S.

SciPy does not store a computed entry that is exactly 0, both in `csr_matmat` and in `csr_binop_csr`. Below, such
a dropped entry is the computed value 0 at that position. This is consistent with what is stored, so dropped
positions need no separate treatment beyond K.4.

**K.1 Hermitian.** `_is_hermitian` is exact: for finite binary64 numbers, a − b = 0 if and only if a = b, under
gradual underflow. ±∞ entries give nan and count as different. If the test fails, the code returns +∞, as stated.

When H and S are Hermitian, [H, S]ᴴ = SH − HS = −[H, S], so the commutator is anti-Hermitian. Hence
‖[H, S]‖₁ = ‖[H, S]‖_∞ and ‖[H, S]‖₂ ≤ (‖·‖₁‖·‖_∞)^{1/2} = ‖[H, S]‖_∞.

**K.2 Finiteness.** The code returns +∞ unless every stored entry of C, P̂ and Q̂ is finite. When they are finite,
(F4) shows that no product, sum or difference in their formation overflowed. A partial sum that overflows stays ±∞
or becomes nan. A complex product with an overflowing real product gives ±∞ or nan. So M-U applies to every
operation.

**K.3 The products fl(HS), fl(SH).** Entry (i, j) of fl(HS) is an inner product of N = N^{HS}_ij formed products.
SciPy forms each complex product first and then adds it (`sums[j] += v*x`), with or without contraction to FMA.
So:

|fl(HS)_ij − (HS)_ij| ≤ γ̇_{w_H}P_ij + α N^{HS}_ij u_min,

with α = 1 + γ_{w_H−1} for real data and α = 6 for complex data (Lemma U1). The δ-part constant for complex data
is √2γ_{N+2} for order (i) (Higham, section 3.6), or √2γ_{N+1} under Assumption C. Both are at most 2γ_{N+4} ≤ γ̇_{w_H}.

**K.4 The subtraction.** Each component of fl(a − b) has η = 0 and |δ| ≤ u, so
|C_ij − (a_ij − b_ij)| ≤ u|a_ij − b_ij| in modulus. With |HS| ≤ P and |SH| ≤ Q:

|C − [H, S]|_ij ≤ (1 + u)(|Δa|_ij + |Δb|_ij) + u(P + Q)_ij
               ≤ γ̇_{w_H+1}P_ij + γ̇_{w_S+1}Q_ij + (1 + u)α(N^{HS}_ij + N^{SH}_ij)u_min,

using (Γ) for γ̇. For complex data, 2(1 + u)γ_{w+4} + u ≤ 2γ_{w+5} = γ̇_{w+1}.

**K.5 The computed absolute products fall short.** P̂_ij = fl(Σ_k m_ik m′_kj) with m ≥ |H|, m′ ≥ |S| (Lemma M) is a
sum of N non-negative real products. Each product, or each FMA, satisfies fl(t) ≥ t(1 − u) − u_min by (F2). Each
addition satisfies fl(s) ≥ s(1 − u). A term passes through at most N roundings, so:

P̂_ij ≥ (1 − γ_N)P_ij − N^{HS}_ij u_min ≥ (1 − γ_{w_H})P_ij − N^{HS}_ij u_min.

This holds also when every product underflows to 0 and SciPy drops the position, since then P̂_ij = 0 and each
exact product is at most u_min. Hence:

P_ij ≤ (P̂_ij + N^{HS}_ij u_min)/(1 − γ_{w_H}), and likewise for Q with w_S.

The count is per product formed, not per position. The corollary of Lemma M as cited states w·2⁻¹⁰⁷⁵ per entry,
with w the row width. Summed over the up to w_H w_S positions of a row, that would give w_H² w_S. The per-product
form is needed, and it holds because `commutator_bound` works on CSR copies (R-8).

**K.6 Assembly.** Let k̃_H = γ̇_{w_H+1}/(1 − γ_{w_H}), and k̃_S likewise. By K.4 and K.5:

|C − [H, S]|_ij ≤ k̃_H P̂_ij + k̃_S Q̂_ij + β_ij u_min,
β_ij = (k̃_H + (1 + u)α)N^{HS}_ij + (k̃_S + (1 + u)α)N^{SH}_ij.

*The constants.* By Lemma G, `gamma_dot_up(w+1, cplx)` ≥ γ̇_{w+1}; for complex data the factor 2 is exact.
`sub_down(1, gamma_dot_up(w, False))` ≤ 1 − γ_w and is positive. By Lemma N, `div_up` ≥ the quotient. So k_H ≥ k̃_H
and k_S ≥ k̃_S.

*The entries of W.* By Lemma N:

- `mul_up(P̂, k_H)` ≥ k_H P̂, including the subnormal range, where nextafter(0, +∞) = 2⁻¹⁰⁷⁴.
- The step up after E1 + E2 bounds the rounded sum. At a position present in only one of them the sum is exact.
- The step up after |C|↑ + E bounds that sum.
- |C|↑ ≥ |C| (Lemma M).

Every term of the bound sits at a position of W, so W_ij ≥ |C_ij| + k_H P̂_ij + k_S Q̂_ij entrywise.

*The count.* With w_H, w_S ≤ 2²⁶: k̃ < 2⁻²⁵, and (1 + u)α < 1 + 2⁻²⁶ (real) or < 6 + 2⁻⁵⁰ (complex). Hence
Σ_j β_ij ≤ (κ + 1)·2w_Hw_S for every row.

*The bound.* By Lemma I (W is n × n, so its width is at most n ≤ 2²⁶), Lemma A (the count 2w_Hw_S(κ + 2) is an
exact integer below 2⁵⁷) and Lemma N for `add_up`:

c ≥ ‖W‖_∞ + 2w_Hw_S(κ + 2)u_min ≥ max_i Σ_j |C − [H, S]|_ij + |C_ij| ≥ ‖[H, S]‖_∞ ≥ ‖[H, S]‖₂.

**K.7 The questions asked.**

- *All underflowing operations.* The count covers:
  - the η-parts of both products, with their factor (1 + γ) and the factor (1 + u) of the subtraction;
  - the shortfall of the computed absolute products, including those that underflow to 0;
  - the positions SciPy drops.
- *Margin.* The term κ + 2 has a margin of one u_min per product. κ + 1 would suffice (R-9).
- *Operations that cannot underflow.* The subtraction (η = 0), the steps up (Lemma N), the moduli (Lemma M, upward)
  and `inf_norm_upper` (Lemma I).
- *Hypotheses used.* n ≤ 2²⁶ is used in Lemma I and in the margin estimate. The code does not check it (R-7).
- *Assumption C.* For Lemma K it concerns only SciPy's sparse products, whose order is (i) (R-10).

Nothing in the statement is false.

## 5 Lemma F

**F.0 Assumption C.**

*Order (i).* Higham's Lemma 3.5 gives each complex product within √2γ₂|a||b|, with or without FMA: with FMA the
error of a component is at most γ₂(|a_rb_r| + |a_ib_i|). The per-component sums have error γ_{k−1}Σ|component|.
Minkowski's inequality bounds the modulus of the error vector by γ_{k−1}Σ_j|t̂_j|. So

c_k ≤ √2γ₂ + γ_{k−1} + √2γ₂γ_{k−1} ≤ γ₃ + γ_{k−1} + γ₃γ_{k−1} ≤ γ_{k+2},

using √2γ₂ ≤ γ₃. The further step γ_{k+2} ≤ √2γ_{k+1} holds for k ≥ 2, where (k + 2)/(k + 1) ≤ 4/3 < √2. It is
false for k = 1 (γ₃ > √2γ₂). For k = 1, however, c₁ = √2γ₂ directly, so the conclusion stands (R-11).

*Order (ii).* Each component is a difference or sum of two real inner products, so each real product passes
through at most k + 1 roundings. The real error is at most γ_{k+1}(Σ|a_rb_r| + Σ|a_ib_i|), and the imaginary
error likewise. The modulus is at most γ_{k+1}Σ_j √2|a_j||b_j|, using Minkowski and
(|a_rb_r| + |a_ib_i|)² + (|a_rb_i| + |a_ib_r|)² = |a|²|b|² + 4|a_ra_ib_rb_i| ≤ 2|a|²|b|².

*Order (iii).* The chain gives √2γ_{2k}, which exceeds 2γ_{k+4} exactly when 2√2k > 2k + 8, that is k ≥ 10. This
is correct.

*A unified sufficient condition* (R-11): each real product a_rb_r, a_ib_i, a_rb_i, a_ib_r is rounded at most once
and then passes through at most k additions or subtractions before its component's final value. This covers (i)
and (ii). It also covers blocked BLAS kernels that combine the partial sums per block and then accumulate the
blocks with depth at most k + 1, which are neither (i) nor (ii) as worded.

**F.1 Notation.**

- c_w is the δ-constant of an inner product of at most w_S terms: γ_{w_S} (real) or √2γ_{w_S+1} (complex). c_n is
  the same for n terms.
- a_k = κk(1 + γ_{k−1})u_min is the η-bound, which is at most 6k u_min in both cases.
- x_i is column i of X.
- From η ≥ ‖XᴴX − I‖₂: ‖X‖₂² ≤ 1 + η, ‖x_i‖₂² ≤ 1 + η and ‖X‖_F² ≤ g(1 + η).
- S Hermitian makes |S| symmetric, so ‖|S|‖₂ ≤ ‖|S|‖_∞ = ‖S‖_∞ ≤ S_r and ‖S‖₂ ≤ S_r.
- For a non-negative matrix F with |D| ≤ F entrywise, ‖D‖₂ ≤ ‖|D|‖₂ ≤ ‖F‖₂.

**F.2 Finiteness.** Let M̂ be finite. Every entry of Y enters every entry of its column of Z through a product with
an entry of X, and every entry of Z enters M̂. A BLAS that skips a zero factor skips a product whose exact value is
also 0, which changes neither the computed result nor the exact one. By (F4), no operation overflowed, so M-U
applies throughout.

The counterexample of the statement is right: S = [[Ω]], X = [[1]] gives Z = Ω and Z + Z̄ = +∞. Note that this
overflow comes from forming (Z + Zᴴ)/2 rather than Z/2 + Zᴴ/2 (R-14).

**F.3 Y.** Y = SX + ΔY with |ΔY| ≤ c_w|S||X| + a_{w_S}·𝟙 entrywise, where 𝟙 is the all-ones matrix. A dense S has
w_S = n, which is the code's `width`. For a sparse S, a row has at most w_S nonzero terms. Explicit zeros and the
padding of DIA give exact zero products, and adding an exact 0 is exact.

**F.4 Z.**

|Z − XᴴY| ≤ c_n|X|ᴴ|Y| + a_n𝟙,   |Y| ≤ (1 + c_w)|S||X| + a_{w_S}𝟙.

Hence:

|Z − XᴴSX| ≤ ĉ |X|ᴴ|S||X| + A,   ĉ = c_w + c_n + c_wc_n,
A_ij = (1 + c_n)a_{w_S}‖x_i‖₁ + a_n.

- Real: ĉ ≤ γ_{w_S+n} by (Γ).
- Complex: √2(γ_{w_S+1} + γ_{n+1}) + 2γ_{w_S+1}γ_{n+1} ≤ √2γ_{w_S+n+2} + (2 − √2)γ_{w_S+1}γ_{n+1}, by (Γ). This is
  at most the statement's √2γ_{w_S+n+2} + γ_{w_S+1}γ_{n+1}.

**F.5 The Hermitian part.** M̃ = (Z + Zᴴ)/2 is Hermitian, and ‖M̃ − XᴴSX‖₂ ≤ ‖Z − XᴴSX‖₂ because XᴴSX is
Hermitian. In M̂_ij = fl(fl(Z_ij + Z̄_ji)/2):

- the addition gives at most u|component| per component, so at most u|M̃_ij| in modulus;
- the halving is exact unless the result is subnormal, in which case it adds at most u_min per component.

So |M̂_ij − M̃_ij| ≤ u|M̃_ij| + √2u_min (u_min for real data), and ‖M̂ − M̃‖₂ ≤ ‖·‖_F ≤ u‖M̃‖_F + √2g u_min. This
confirms the complex constant √2 of the statement.

On the diagonal, Im(Z_ii − Z_ii) = 0 and 2Re Z_ii/2 are exact. Since fl commutes with conjugation and addition is
commutative, M̂ is exactly Hermitian, so `eigvalsh` (one triangle) sees M̂ itself (R-14).

**F.6 The norms.**

- ‖ |X|ᴴ|S||X| ‖₂ ≤ ‖|X|‖₂²‖|S|‖₂ ≤ ‖X‖_F² S_r ≤ g(1 + η)S_r. The Frobenius norm satisfies the same bound.
- ‖XᴴSX‖_F ≤ ‖X‖_F‖S‖₂‖X‖₂ ≤ √g(1 + η)S_r.
- ‖A‖₂ ≤ ‖A‖_F ≤ g·max A_ij, with ‖x_i‖₁ ≤ √(n(1 + η)).

Collecting:

‖M̂ − XᴴSX‖₂ ≤ (1 + u)(ĉ g(1 + η)S_r + ‖A‖_F) + u√g(1 + η)S_r + √2 g u_min
            ≤ g(1 + η)S_r[(1 + u)ĉ + u] + (1 + u)‖A‖_F + √2 g u_min.

**F.7 The relative budget.**

- Real: (1 + u)γ_{w_S+n} + u ≤ γ_{w_S+n+1}, and γ_{w_S+n+4} − γ_{w_S+n+1} ≥ 3u.
- Complex: 2γ_{m+8} − (1 + u)√2γ_{m+2} − u ≥ (0.585m + 12)u with m = w_S + n. The second-order term
  (1 + u)γ_{w_S+1}γ_{n+1} ≤ (m + 2)u·2⁻²⁷ is far smaller.

So in both cases at least 3u·g(1 + η)S_r remains for the additive parts. Composing γ̇ = 2γ_{k+4} of each inner
product instead of Assumption C gives 2γ_{m+8} + O(u²) before the Hermitian part, which leaves no room, as the
statement says.

**F.8 The additive budget; where S enters.**

*Estimating ‖A‖_F.* With w_S ≤ n ≤ 2²⁶ and η < 1:

max A_ij ≤ 1.01·6·2²⁶·2^{13.5}u_min + 6·2²⁶u_min < 2^{42.2}u_min,

so (1 + u)‖A‖_F + √2g u_min < g·2⁻¹⁰³²·⁷.

*Comparing with the budget.* S = 0 is the exact case: Y, Z and M̂ are 0, so the error is 0. Otherwise the
hypothesis gives S_r ≥ ‖S‖_∞ ≥ max component ≥ 2⁻⁹⁰⁰, and the budget is 3u·g(1 + η)S_r ≥ 3g·2⁻⁹⁵³. This exceeds
g·2⁻¹⁰³²·⁷ by a factor above 2⁷⁹. This proves Lemma F.

What the proof uses of S is only S = 0 or S_r ≥ 2⁻⁹⁸⁰ (the threshold for n ≤ 2²⁶). It does not use that every
nonzero entry is large. Example: an S with one entry 1 and other entries 5000·2⁻¹⁰⁷⁴ satisfies the conclusion
whatever X is, because the budget scales with S_r and the additive parts do not depend on S. So the hypothesis is
sufficient but not needed. The scan refuses such an S without need. This is conservative, not unsafe (R-12).

**F.9 The other hypotheses.**

- *η < 1:* not needed. The additive part scales as √(1 + η) and the budget as (1 + η), so any finite η works.
- *g < 2²⁴:* not used. g cancels in F.8.
- *n ≤ 2²⁶:* used only in the margin. With the threshold 2⁻⁹⁰⁰ the same argument allows n up to about 2⁸⁰, and
  the constants need (w_S + n + 8)u < 1/2 (R-13).
- *Magnitude of X:* no hypothesis is needed, as stated. The entries of X are automatically at most √(1 + η).
- *Hermitian S:* used in F.1 and F.5.
- *Assumption C:* used for the complex constant (F.7).
- *Finiteness of M̂:* used in F.2.

**F.10 Necessity of a condition on S.** Take S = 5000·2⁻¹⁰⁷⁴·I on 256 sites and X the uniform unit vector
(entries 1/16, η = 0). Then:

- Y_k = fl(312.5·2⁻¹⁰⁷⁴) = 312·2⁻¹⁰⁷⁴ (ties to even);
- each product (1/16)Y_k = 19.5·2⁻¹⁰⁷⁴ rounds to 20·2⁻¹⁰⁷⁴;
- Z = 5120·2⁻¹⁰⁷⁴, while XᴴSX = 5000·2⁻¹⁰⁷⁴.

The error 120·2⁻¹⁰⁷⁴ exceeds γ_{516}·S_r ≈ 2⁻¹¹⁰⁵. So some lower bound on S_r is necessary, as the statement says.

## 6 Corollaries S4' and C12'

**S4′.** In `certify_quantum_numbers`, the hypotheses of Lemma F are met as follows:

- S is converted and summed, and is checked Hermitian exactly (else NOT-CERTIFIED).
- S_r = `inf_norm_upper(S)` ≥ ‖S‖_∞ by Lemma I.
- `width` = n for dense S and the largest CSR row count for sparse S. This is at least the number of nonzero terms
  per row (F.3), and explicit zeros only enlarge it.
- `cplx` is set when X or S is complex.
- M̂ is formed exactly as in Lemma F.
- A non-finite M̂ gives INCONCLUSIVE. `eigvalsh` sees the exact M̂ (F.5).

The bound uses `gamma_dot_up(width + n + 4, cplx)·S_round·(1 + η)·g`, which is the term of Lemma F. Only S is
scanned, and the record is INCONCLUSIVE with UNDERFLOW_RISK when the scan reports.

`underflow_scan` is not in the inputs. By F.8, S4′ is correct for any scan that reports every nonzero S whose
components are all below 2⁻⁹⁰⁰. That is weaker than what the statement says the scan checks (R-15). With the
eigensolver allowance and Proposition 7 (outside this document), the consequence of Lemma X gives q_j = ℓ_j under
the lattice or value hypothesis, read exactly (R-3).

Not checked by the code: n ≤ 2²⁶ and g < 2²⁴ (R-7). η ∈ [0, 1) is enforced by `quantum_number_bound`.

**C12′.** In `approximate_symmetry_label`:

- the same formation, scan, finiteness test and S_r are used;
- the term of `symmetry_label_bound` carries the extra factor (1 + 4u), so it bounds the term of Lemma F.

In `labels_hook`, `commutator_bound(H_ref, Sm)` sums and widens H_ref and Sm exactly, so Lemma K bounds ‖[A, S]‖₂
for that stored A. A non-Hermitian H_ref or a non-finite product gives c = +∞. Then `c_up` = +∞, the bound D is
infinite, and the record is INCONCLUSIVE. Via `labels_hook` no norm of S is given, so S_2 = S_r. The remaining
hypotheses are those listed in the statement (R-16).

## 7 The adversarial script

`docs/proofs/independent/adversarial_labels_underflow.py` imports certify_ed. It is run as
`python docs/proofs/independent/adversarial_labels_underflow.py --cases 300 --seed 20261208` on commit
e8c7519 (Python 3.11.17, NumPy 2.4.4). It checks the lemmas in exact rational arithmetic (`fractions.Fraction`).
Moduli are bounded from above or below by integer square roots, in whichever direction makes a reported violation
a proven one. A case that cannot be decided either way is counted separately as undecided.

**Checks.** Each line of the output reports cases and violations.

- X: `_label_decision` against an independent exact decision.
  - Inputs: the lattices Fraction(1, 3), Fraction(1, 10), Decimal('0.1'), the float 0.1, 1/2 and 1, and random sets
    of allowed values.
  - Boundary cases: |ℓ − e| = B exactly, one ulp beyond, B = h and B = pred(h).
  - Also checked: the consequence (every q in ℤL or V within B of e equals ℓ), the refusals, and the overflow of a
    label beyond the binary64 range.
  - Cases 3 031 (and 807 for the record and the consequence), violations 209 (all with B < 0; see below).
- A: `umin_term(c)` ≥ c·u_min for ints, floats, Fractions and Decimals, including subnormal results, and +∞ for the
  refused or out-of-range counts. Cases 1 546 (and 423 for the faithful `ldexp`), violations 0.
- I: `inf_norm_upper(W)` ≥ ‖W‖_∞ for dense and sparse, real and complex W, with subnormal, huge and mixed
  magnitudes. Cases 302, violations 0, undecided 0.
- K: `commutator_bound(H, S)['bound']` ≥ ‖HS − SH‖_∞ (exact) on random and adversarial real and complex data. These
  include H = [[0, a], [a, 0]], S = diag(b, −b) with ab near 2⁻¹⁰⁷⁶, so that products underflow to 0 and SciPy
  drops the positions. Cases 556, violations 0, undecided 0.
- F: ‖M̂ − XᴴSX‖₂ ≤ γS_r(1 + η)g, with M̂ formed as in the code. S has entries at or above 2⁻⁹⁰⁰ and vector entries
  whose products underflow. η is an exact upper bound on ‖XᴴX − I‖₂ via the Frobenius norm. A violation is
  reported when a lower bound on ‖M̂ − XᴴSX‖₂ exceeds the bound. Cases 276, violations 0, undecided
  0.

**Negative controls.** Each must fire at least once; the output reports the cases in which it fired.

- C-1: the 3.3.1 binary64 decision (`np.round(est / lattice) * lattice` and binary64 differences) disagrees with the
  exact decision on a general lattice (X.7). Fired in 153 of 1 502 cases.
- C-2: `commutator_bound` with `umin_term` replaced by 0 falls below the exact norm. Fired in 28 of 217 cases.
- C-3: Lemma F's bound fails for S = 5000·2⁻¹⁰⁷⁴·I on 256 sites with the uniform unit vector (F.10). Fired in
  8 of 8 cases.
- C-4: M̂ is not finite for S = [[Ω]], X = [[1]] (F.2). Fired in 1 of 1 cases.

Final line: "violations: 209, controls not fired: 0". The exit code is 1 unless both are 0.

**Run** (paragraph added by the author when filling in the counts). Output in
`docs/proofs/runs/adversarial_labels_underflow.txt` (rerun at 238c4aa with the same counts), 33 s. Besides the checks
above, the script checks the corollaries end to end (the scan flags a component below 2⁻⁹⁰⁰ and accepts components at or
above it, a non-finite M̂ and the scan of S give INCONCLUSIVE in both label functions, and the labels are recorded
exactly: 20 cases, 0 violations) and has three further controls, all fired (`umin_term` without ULP_MIN, 315 of 423; row
sums without the factors of `inf_norm_upper`, 139 of 207; the commutator bound from the computed infinity norm alone, 58
of 217). The 209 violations of the decision check are the cases with B < 0. The run is at commit e8c7519, where
`_label_decision` refuses a negative B (finding R-1 of section 8) and so returns no labels, while the reference decision
of the script, written from the statement at 9b9a18a, returns the labels with ok = False. With the reference decision
changed to treat B < 0 as a refusal (one line, not committed), the same run gives 0 violations in every check.

## 8 Verdicts

- Lemma X: AGREES-WITH-REMARKS (R-1, R-2, R-3, R-4).
- Lemma A: AGREES-WITH-REMARKS (R-5).
- Lemma I: AGREES-WITH-REMARKS (R-6, R-7).
- Lemma K: AGREES-WITH-REMARKS (R-7, R-8, R-9, R-10).
- Lemma F: AGREES-WITH-REMARKS (R-11, R-12, R-13, R-14).
- Corollary S4′: AGREES-WITH-REMARKS (R-3, R-7, R-12, R-15).
- Corollary C12′: AGREES-WITH-REMARKS (R-7, R-16).

**Findings and suggested edits.**

- R-1 (X, imprecise). With an empty e and B < 0, ok = (B < h) is True, also for a repeated value (h = 0).
  Suggested: require B ≥ 0 in the lemma, or refuse B < 0 in `_label_decision`, and qualify "repeated element gives
  ok = False" by "for a nonempty e or B ≥ 0".
- R-2 (X, imprecise). `np.asarray(est, dtype=float)` rounds wider eigenvalues and raises on input it cannot
  convert, instead of returning a reason. Suggested: say that e outside binary64 is outside the lemma, or read est
  through `_exact_real` element by element.
- R-3 (X, S4′, C12′, wording). The lattice and value hypotheses are about the exact numbers passed: the float 0.1
  means ℤ·fl(0.1), whose element 3·fl(0.1) is not 3/10. Suggested: state in S4′ and C12′ that the hypothesis
  "q_j on the declared lattice" refers to the exact reading, and that a lattice 1/10 is passed as Fraction(1, 10).
- R-4 (context). The 3.3.1 claims hold: exact for 1/2 and 1 by Sterbenz, not exact for a general lattice. Both a
  conservative and a non-conservative disagreement are given in X.7. No edit is needed beyond citing an example.
- R-5 (A, code comment). The proof needs only faithful `ldexp`, because the full ULP_MIN is added and the sum is
  exact by (F3). The docstring of `umin_term` describes correct rounding. Suggested: align the docstring with the
  statement.
- R-6 (I, missing hypothesis). The proof uses the guard, `_GUARD` ≥ 1 + 2u, together with (w + 2)² ≤ 2⁵³. Without
  the guard the bound can fail by a relative O((wu)²) in the normal range. In the subnormal range the bound rests
  on the exactness of the additions, not on the factors. Suggested: state the value of `_GUARD` and this property
  in Lemma I, and note that, unlike the guard `up()` of Lemma E, this guard is used.
- R-7 (I, K, F, S4′, C12′, enforcement). n ≤ 2²⁶ (and w ≤ 2²⁶, g < 2²⁴) are hypotheses that no code shown checks.
  Suggested: check them (returning +∞, or INCONCLUSIVE) or state them as assumptions on the caller. Lemma F does
  not need g < 2²⁴ at all (R-13).
- R-8 (K, proof detail). The η-count must be per product formed: Σ_j N_ij ≤ w_H w_S in each row. The per-entry
  width count of the corollary of Lemma M, or of U1 with k = w, summed over positions would give w_H² w_S. It holds
  because SciPy's CSR products form only the products of stored pairs. Suggested: state this in the proof of
  Lemma K.
- R-9 (K, slack). The factors (1 + γ) and (1 + u) and the shortfall k̃ of the absolute products need less than one
  extra u_min per product, so κ + 1 suffices. Suggested: keep κ + 2, but write the inequality of K.6 in the
  document.
- R-10 (K, scope of Assumption C). In Lemma K the complex products are SciPy's (products first, order (i)), for
  which Higham's √2γ_{k+2} ≤ 2γ_{k+4} applies directly. Suggested: say that Lemma K needs Assumption C only for
  SciPy's sparse products, or drop it there.
- R-11 (Assumption C, false step and wording). The chain "γ_{k+2} ≤ √2γ_{k+1}" fails for k = 1, although c₁ = √2γ₂
  holds directly. Orders (i) and (ii) do not literally cover blocked BLAS kernels. Suggested: state Assumption C
  as the depth condition of F.0, which gives c_k ≤ √2γ_{k+1} for both orders, for FMA, and for blocked kernels of
  depth at most k + 1.
- R-12 (F, hypothesis stronger than needed). The proof uses only "S = 0 or S_r ≥ 2⁻⁹⁸⁰" (n ≤ 2²⁶). The condition on
  every entry is not needed, and the scan refuses some valid cases. Suggested: replace the hypothesis by "S = 0 or
  the largest component modulus of an entry of S is at least 2⁻⁹⁰⁰" (checkable with `_entry_bound_below`), or keep
  it and say that it is sufficient, not necessary. Correct "without the condition on the entries of S the bound
  fails" to "without a lower bound on S_r".
- R-13 (F, unused hypotheses). η < 1 and g < 2²⁴ are not used. n ≤ 2²⁶ is used only for the margin, which allows
  n up to about 2⁸⁰. Suggested: say so, or drop η < 1 and g < 2²⁴ from Lemma F (they remain in Lemma E).
- R-14 (F, missing statements). The proof should state three facts. First, finiteness of M̂ implies no overflow
  in any operation, including under BLAS zero-skipping. Second, M̂ is exactly Hermitian, which `eigvalsh` needs.
  Third, the counterexample S = [[Ω]] comes from forming Z + Zᴴ before halving. Suggested: add these sentences.
  Halving first would avoid INCONCLUSIVE for |Z| > Ω/2, but needs its own subnormal account.
- R-15 (S4′, enforcement not visible). `underflow_scan` is not among the inputs. By F.8, any scan that flags every
  nonzero S with all components below 2⁻⁹⁰⁰ suffices. Suggested: state this weaker requirement in S4′ and C12′ as
  what the scan must do.
- R-16 (C12′). The bound of Lemma K concerns the summed, exactly widened H_ref. Via `labels_hook`, S_norm is not
  given, so S_2 = S_r and no norm hypothesis remains. Suggested: say this in C12′.

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived: X (2B < 2h), A, I (exact subnormal sums), K (w_H w_S products per row, kappa + 2), F (2^-952 against 2^-1032), S4' and C12' with 2 sigma||S||. Same as section 2. The citation of Lemma S is correct, and it closes the open item; A's first-round minor is resolved. verify_labels_underflow.py --cases 1000: 0 violations, every control detected. No finding.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | GAP |
| 9941aa8 | GAP |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

The GAPs at 8ba080c and 9941aa8 are those of `thm6_projector.md` on the total spin, seen from Corollary S4′; they are resolved there.

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Carried over; the document did not change, and w_S >= 1 in the label code only enlarges its constant.

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES |
| 33c1719 | AGREES |
| d854f86 | AGREES |
