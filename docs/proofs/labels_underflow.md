# Exact label decisions, the commutator bound in any range and X^H S X without the no-underflow hypothesis

Derivation document in the D-59 format (the six sections of `docs/proofs/`; `docs/theory.md`, section 10). Implements
`certify_ed/eigenspace.py` (`_exact_real`, `_label_decision`, `_record_labels`, used by `certify_quantum_numbers`),
`certify_ed/davis_kahan.py` (`commutator_bound`; `approximate_symmetry_label` uses `_label_decision`) and
`certify_ed/fp.py` (`umin_term`), and states what `fp.inf_norm_upper` does in the subnormal range.
**UNVERIFIED (D-12):** new mathematics of 2026-12-03; it is not checked by Sarang, and nothing below says it is.

**Context.** The labels of statement S4 (`eigenspace.certify_quantum_numbers`, Corollary S4 of
`docs/proofs/s4_quantum-numbers.md`) and of the approximate symmetries C-12 (`davis_kahan.approximate_symmetry_label`,
Corollary C12 of `docs/proofs/c12_labels.md`) rest on a bound B, evaluated upward since 3.3.1.dev0, and on three things
that the open items of round 13 and round 14 of the review left outside those documents
(`docs/project/failures/05_open_items.md`, follow-ups of round 9). First, the decision after the bound, `bound <
half_gap` and `|snapped - est| <= bound`, used binary64 differences and `est / lattice` rounded to nearest: exact for
the lattices 1/2 and 1 and for the values S(S+1) that the library passes, not for a general lattice (0.1, 1/3) or
general allowed values. Second, `commutator_bound` (Lemma 5 (a) of `docs/proofs/E-07_davis_kahan.md`) covered its
roundings by one guard over relative errors, which does not cover a product |H||S| in the subnormal range. Third, both
corollaries assumed that the formation of M = X^H S X meets the no-underflow hypothesis INT-01, of which the scan of S
and the cluster vectors checks only a part. This document makes the decision exact (Lemma X), gives the commutator bound
an additive term per product as INT-05 does for the Theorem 1 radius (Lemmas A, I and K), and proves the lemma suggested
by reviewer C in round 14 (Lemma F): with every nonzero entry of S at least 2⁻⁹⁰⁰ in modulus, the part of the rounding
term that the index shift leaves unused covers the products that underflow, for vectors of any magnitude.

References: `docs/proofs/s4_quantum-numbers.md` (model M-RN, Lemmas N, G and C), `docs/proofs/int05_underflow.md`
(model M-U and Lemma U1), `docs/proofs/fp_modulus-up.md` (Lemma M), `docs/proofs/E-07_davis_kahan.md` (Lemma 5),
`docs/proofs/c12_labels.md` (Lemma D, Corollary C12), IEEE Std 754-2019 (sections 4.3 and 5.4), and N. J. Higham,
*Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002 (Lemmas 3.1 and 3.3 for γ_n).

## 1 Statement

**Model.** M-RN of `s4_quantum-numbers.md` (binary64, rounding to nearest with ties to even, gradual underflow), with
the model M-U of `int05_underflow.md` that follows from it: an operation with exact result z returns fl(z) = z(1 + δ) +
η with |δ| ≤ u = 2⁻⁵³, |η| ≤ u_min = 2⁻¹⁰⁷⁵ and δη = 0, and η = 0 for + and −. Lemmas N (one step: `add_up`, `sub_up`,
`mul_up`, `div_up` are upper bounds and `add_down`, `sub_down`, `mul_down` lower bounds on the exact results, subnormal
and overflowing results included), G (`gamma_dot_up`) and C (`upper_float`) of `s4_quantum-numbers.md`, Lemma U1 of
`int05_underflow.md` and Lemma M of `fp_modulus-up.md` (`modulus_up(z)` ≥ |z| for every finite z, so `abs_up(A)` ≥ |A|
entrywise) are used as stated there. For an inner product of k terms the computed value differs from the exact one by
at most γ̇_k Σ|a_j||b_j| + κ k (1 + γ_{k−1}) u_min, with γ̇_k = γ_k and κ = 1 for real arithmetic, and γ̇_k = 2γ_{k+4}
(the constant of `gamma_dot`) and κ = 6 (in modulus, Lemma U1) for complex arithmetic. ULP_MIN = 2⁻¹⁰⁷⁴ = 2u_min, Ω is
the largest finite binary64 number, F the binary64 numbers with ±∞.

**Assumption C (the evaluation of complex inner products).** For complex data, each inner product of k terms that
NumPy's BLAS or SciPy's sparse products compute differs from the exact one, in its δ-parts, by at most
c_k Σ_j |a_j||b_j| with c_k = √2 γ_{k+1}. This holds when each complex product is formed first (four real products,
with or without FMA, within √2γ₂|a||b|; Higham, section 3.6) and the products are summed per component in any order
(by Minkowski's inequality the modulus of the error of the sums is at most γ_{k−1} Σ_j |t_j|, so c_k ≤ √2γ₂ + γ_{k−1}
+ √2γ₂γ_{k−1} ≤ γ_{k+2} ≤ √2γ_{k+1}), which is the order of SciPy's sparse products and of the reference BLAS; it also
holds when the four real sums Σ a_r b_r, Σ a_i b_i, Σ a_r b_i, Σ a_i b_r are accumulated separately and combined at the
end (c_k ≤ √2γ_{k+1}, since (|a_r b_r| + |a_i b_i|)² + (|a_r b_i| + |a_i b_r|)² ≤ 2|a|²|b|²). It fails when each
component is evaluated as one chain of 2k real products and sums (c_k = √2γ_{2k}, above the 2γ_{k+4} of `gamma_dot`
for k ≥ 10). The library does not check which evaluation the BLAS uses: Assumption C is an assumption on it, like the
eigensolver allowance on LAPACK. Under it, √2γ_{k+1} ≤ 2γ_{k+4} = γ̇_k. For real data c_k = γ_k = γ̇_k in any order,
with or without FMA (Higham, Lemma 3.1), and nothing is assumed.

**Lemma X (the label decision, exact).** Let e₁, …, e_g be binary64 numbers (the computed eigenvalues), B a binary64
number, and either L a lattice spacing or V a set of allowed values, each given as a Python int, float, Fraction or
Decimal, a NumPy integer or floating scalar or a 0-d array and read as the exact real number it is (`_exact_real`).
`_label_decision(e, B, lattice=L)` and `_label_decision(e, B, allowed_values=V)` return ok = False with a reason when
B, an e_i, L or an element of V is not a finite real number (a Decimal whose adjusted exponent lies outside [−2000,
2000] is not read: its Fraction would grow with the exponent), when L ≤ 0 and when V is empty. Otherwise they set ℓ_i =
k_i L with k_i the integer nearest to e_i/L (ties to even), or ℓ_i an element of V nearest to e_i, and

    ok  ⇔  B < h  and  |ℓ_i − e_i| ≤ B for every i,     h = L/2, or h = min_j (v_{j+1} − v_j)/2 over V sorted

(no condition B < h when V has one element), every quantity and comparison in exact rational arithmetic; V is read as a
list, so a repeated element gives h = 0 and ok = False. When the condition holds but some ℓ_i lies beyond the binary64
range (its nearest binary64 number would be infinite), ok = False with a reason. The callers decide with the values when
`allowed_values` is given (also when a lattice is given too) and with the lattice when `lattice` is a true value (a
lattice 0 means no lattice, as in 3.3.1); an empty list e gives ok = (B < h) with no labels. The labels are recorded as
`certified_values`, each the binary64 number nearest to ℓ_i, and as `certified_values_exact` (the strings of the
Fractions ℓ_i) when some ℓ_i is not a binary64 number. Consequence: if ok and, for every i, some q_i in ℤL (or in V)
satisfies |q_i − e_i| ≤ B, then q_i = ℓ_i for every i.

**Lemma A (the additive term).** For a non-negative real number c given as one of the types of Lemma C,
`fp.umin_term(c)` is +∞ or at least c·u_min; it is +∞ when c is negative, not a real number, or above Ω. Assumed:
`math.ldexp` rounds faithfully (CPython calls the C library's `ldexp`; the scaleB operation of IEEE 754 is correctly
rounded).

**Lemma I (row sums in any range).** For a stored real or complex matrix W with finite entries (after
`precision.summed`) and at most w stored entries per row (w = the number of columns for a dense W), w ≤ 2²⁶,
`fp.inf_norm_upper(W)` ≥ ‖W‖_∞ = max_i Σ_j |W_ij|, with no hypothesis on the magnitude of the entries. Assumed, for
sparse W: SciPy's row sum is the floating-point sum of the stored values of the row in some order (it multiplies by a
vector of ones, each product exact).

**Lemma K (the commutator bound).** Let H and S be stored n × n matrices with finite entries (after
`precision.summed`), w_H and w_S the largest numbers of stored entries in a row of H and of S, and n ≤ 2²⁶ (so w_H,
w_S ≤ 2²⁶), with Assumption C for complex data. Then c = `commutator_bound(H, S)`['bound'] is +∞ when H or S is not
exactly Hermitian (the exact test `_is_hermitian`) or a stored entry of fl(HS) − fl(SH), fl(|H|↑|S|↑) or fl(|S|↑|H|↑) is
not finite, and otherwise +∞ or

    c ≥ ‖HS − SH‖_∞ ≥ ‖HS − SH‖₂ ,

with no hypothesis on the magnitude of the entries. The bound is
formed as c = `add_up`(`inf_norm_upper`(W), t_u) with W = |fl(fl(HS) − fl(SH))|↑ + E, E = k_H fl(|H|↑|S|↑) + k_S
fl(|S|↑|H|↑) entrywise (|·|↑ the upper moduli of `abs_up`, products by k one step up, the sum of the two parts and the
sum with the moduli of C one step up each), k_H = `div_up`(γ̄_{w_H+1}, `sub_down`(1, γ̄′_{w_H})) with γ̄_{m} =
`gamma_dot_up`(m, complex) and γ̄′_m = `gamma_dot_up`(m, real), k_S likewise, and t_u = `umin_term`(2 w_H w_S (κ + 2)).

**Lemma F (the formation of X^H S X).** Let S be a stored n × n Hermitian matrix with finite entries (after
`precision.summed`) whose every entry has real and imaginary parts that are 0 or at least 2⁻⁹⁰⁰ in modulus, w_S the
largest number of stored entries in a row of S, X an n × g binary64 matrix, η ≥ ‖X^H X − I‖₂ with η < 1, and S_r ≥
‖S‖_∞, with w_S ≤ n ≤ 2²⁶ and g < 2²⁴, and Assumption C for complex data. Let Y = fl(S X), Z = fl(X^H Y) (each entry an
inner product evaluated in any order, with or without fused multiply-add) and M̂ = fl((Z + Z^H)/2) entrywise, as
`certify_quantum_numbers` and `approximate_symmetry_label` form it, and let M̂ be finite (both functions check it: a
record with a non-finite M̂ is INCONCLUSIVE). Then, with no hypothesis on the magnitude of the entries of X, of Y or of
the products,

    ‖M̂ − X^H S X‖₂ ≤ γ S_r (1 + η) g,      γ = γ_{w_S+n+4} (real arithmetic), 2γ_{w_S+n+8} (complex arithmetic),

which is the first part of the rounding term of Lemma E of `s4_quantum-numbers.md` and is at most that of Lemma D of
`c12_labels.md` (which carries a further factor 1 + 4u). The proof derives the relative part of Lemma 5 (b) of E-07
again, with the additive parts: the two inner products compose to ĉ = c_w + c_n + c_w c_n ≤ γ_{w_S+n} (real) and ≤
√2γ_{w_S+n+2} + γ_{w_S+1}γ_{n+1} (complex, Assumption C), and the Hermitian part adds at most u‖M̃‖_F + √2 g u_min
with M̃ = (Z + Z^H)/2; the wording of Lemma 5 (b) (γ̇_{w_S+n} for the two products, u‖M̂‖_F for the Hermitian part)
holds in the normal range and, for complex data, under Assumption C, not with the constant 2γ_{k+4} of each inner
product composed (that gives 2γ_{w_S+n+8} + O(u²)). Without the condition on the entries of S the bound fails
(section 5); without the finiteness of M̂ it fails too (S = [[Ω]], X = [[1]]: M̂ = +∞).

**Corollary S4′ (replaces the no-underflow hypothesis of Corollary S4).** In Corollary S4 of `s4_quantum-numbers.md` the
hypothesis that the formation of M meets INT-01 is replaced by the hypothesis of Lemma F on S, which
`certify_quantum_numbers` checks by `fp.underflow_scan` of S alone (a nonzero entry with a component below 2⁻⁹⁰⁰ makes
the record INCONCLUSIVE with reason code UNDERFLOW_RISK; `underflow_check=False` assumes the hypothesis), and by the
finiteness of M̂ (INCONCLUSIVE otherwise); the cluster vectors are no longer scanned. For complex data Assumption C is
added, as it is (unstated until now) under Lemma E. With the eigensolver allowance (an assumption on LAPACK, as before)
every sorted eigenvalue of M̂ is within B of the paired eigenvalue q_j of S on the cluster, and with Lemma X a CERTIFIED
label record states the labels ℓ_j under the hypothesis that the q_j lie on the declared lattice or in the declared
values.

**Corollary C12′ (replaces the no-underflow hypothesis of Corollary C12).** In Corollary C12 of `c12_labels.md` the
hypothesis on the formation of M̂ is replaced by that of Lemma F on S, checked by the scan of S alone and the
finiteness of M̂ (with Assumption C for complex data), and the
commutator bound c that `labels_hook` passes is a bound on ‖[A, S]‖₂ for the reference matrix A by Lemma K, in any
range. The remaining hypotheses are the eigensolver allowance, a norm of S given by the caller, a commutator bound
given by the caller to `approximate_symmetry_label` directly, and that the eigenvalues of S near the computed labels
lie on the declared lattice or in the declared values (Lemma X).

## 2 Proof

**Lemma X.** `_exact_real` maps a 0-d array to its element, a NumPy integer to the Python integer of the same value, a
NumPy float of at most eight bytes to the Python float of the same value (exact: binary16, binary32 and binary64 values
are binary64 numbers), a wider NumPy float through its integer ratio, a finite Decimal, a finite float and a Rational to
the Fraction of the same value; Fraction(x) of a float or a Decimal is exact by its definition. Everything else, and a
value that is not finite, gives None, which the decision turns into ok = False with a reason. The computed eigenvalues
are passed as a binary64 array, so each e_i is a binary64 number and its Fraction exact. From then on every operation is
on Fractions: e_i/L, the rounding `round` of a Fraction (the integer nearest, ties to the even integer), k_i·L, the
differences, the halving, `min` and every comparison are exact. The nearest element of V is `min(V, key = |a − e_i|)`,
exact; among equally near elements it takes the first of the sorted V, which does not change the decision (below). So ok
has the value of the displayed condition. For the consequence, let ok hold and q_i lie in the declared set with |q_i −
e_i| ≤ B. Then |q_i − ℓ_i| ≤ |q_i − e_i| + |e_i − ℓ_i| ≤ 2B < 2h. With a lattice, q_i and ℓ_i are integer multiples of
L, two different ones are at least L = 2h apart, so q_i = ℓ_i. With values, two different elements of V are at least 2h
apart, so again q_i = ℓ_i; with one element, ℓ_i is that element and q_i too. If two elements are equally near to e_i at
distance t, they are 2t apart, so 2t ≥ 2h > 2B and t > B: the condition fails whichever is taken. A repeated element of
V gives a difference 0, so h = 0 and B < h fails (B ≥ 0 is not required, but a negative B fails |ℓ_i − e_i| ≤ B). The
recorded `certified_values` are `float(ℓ_i)`, the binary64 number nearest to ℓ_i (Python rounds a Fraction to nearest),
computed only after the decision; when that conversion overflows (Python raises OverflowError), the decision is
withdrawn with the reason that a label lies beyond the binary64 range, so no record carries an infinite label.
`certified_values_exact` is recorded exactly when one of them differs from ℓ_i. ∎

**Lemma A.** By Lemma C (with the sign test) the count is converted to c̄ ≥ c, finite or +∞; a refusal or +∞ returns
+∞. For finite c̄ ≥ 0, x := c̄·2⁻¹⁰⁷⁵ = c̄·u_min, and ℓ := `math.ldexp(c̄, −1075)` is one of the two binary64
numbers adjacent to x (faithful rounding; x itself when x is a binary64 number): equal to x when x is a normal number
(a scaling by a power of two), and within one spacing 2⁻¹⁰⁷⁴ = 2u_min of x otherwise (the numbers below 2⁻¹⁰²² are
spaced 2⁻¹⁰⁷⁴ apart; ℓ can be 0 for c̄ < 1, and is at most 2⁻¹⁰²²). So ℓ > x − 2u_min. If ℓ ≤ 2⁻¹⁰²², ℓ + ULP_MIN is a
multiple of 2⁻¹⁰⁷⁴ not above 2⁻¹⁰²² + 2⁻¹⁰⁷⁴, a binary64 number (the normal numbers in [2⁻¹⁰²², 2⁻¹⁰²¹) are spaced
2⁻¹⁰⁷⁴ apart), so the addition is exact and gives ℓ + 2u_min > x. If ℓ > 2⁻¹⁰²², then x ≥ 2⁻¹⁰²² (the neighbours of a
value below 2⁻¹⁰²² are at most 2⁻¹⁰²²), so ℓ = x, and fl(ℓ + ULP_MIN) ≥ ℓ by the monotonicity of the rounding. In each
case the result is ≥ c̄·u_min ≥ c·u_min; the sum cannot overflow (ℓ ≤ Ω·2⁻¹⁰⁷⁵). With rounding to nearest the
first case gives ℓ ≥ x − u_min, which leaves u_min to spare. ∎

**Lemma I.** `inf_norm_upper` sums repeated entries (`precision.summed`; the statement is about the summed matrix),
takes the entrywise moduli m_ij ≥ |W_ij| (`abs_up` for sparse data, `modulus_up` for dense data; exact for real data, by
Lemma M for complex data, for entries of any magnitude), and forms each row sum ρ_i = fl(Σ_j m_ij) of at most w
non-negative terms by additions only (`numpy.sum` over a row, or SciPy's row sum, which multiplies each stored value by
1, exactly). By M-U an addition has η = 0, so for every ordering ρ_i ≥ (1 − u)^{w−1} Σ_j m_ij ≥ (1 − γ_{w−1}) Σ_j m_ij
(Higham, Lemma 3.1), whatever the magnitudes. The code returns T = fl(fl(m·a)·G) with m = max_i ρ_i, a = fl(1 +
fl(γ_{w+1})) and G = 1 + 8u (a binary64 number). Case m ≥ 2⁻¹⁰²²: both products are in the normal range or above it (a,
G ≥ 1), so T ≥ m·a·G(1 − u)² (or T = +∞); fl(γ_{w+1}) ≥ γ_{w+1}(1 − u)² (two roundings of γ, 1 − (w + 1)u rounded and
the quotient) and a ≥ (1 + γ_{w+1}(1 − u)²)(1 − u), so a·G(1 − u)² ≥ (1 + γ_{w+1}(1 − 2u))(1 − u)³(1 + 8u) ≥ (1 +
γ_{w+1}(1 − 2u))(1 + 4u) ≥ 1 + γ_{w+1} ≥ 1/(1 − γ_{w−1}). The last inequality is γ_{w−1}/(1 − γ_{w−1}) ≤ γ_{w+1}, that
is (w − 1)(1 − (w + 1)u) ≤ (w + 1)(1 − 2(w − 1)u), that is (w² − 1)u ≤ 2, which holds for w ≤ 2²⁶. Hence T ≥ m/(1 −
γ_{w−1}) ≥ Σ_j m_ij for every row. Case m < 2⁻¹⁰²²: every partial sum of a row is a sum of non-negative binary64 numbers
at most m, hence a multiple of 2⁻¹⁰⁷⁴ below 2⁻¹⁰²², a binary64 number, and the additions are exact: ρ_i = Σ_j m_ij. With
a, G ≥ 1, monotonicity of the rounding gives T ≥ fl(m) = m ≥ Σ_j m_ij. So T ≥ max_i Σ_j m_ij ≥ ‖W‖_∞. ∎

**Lemma K.** Write P_ij for the number of products in the (i, j) entry of HS (at most the number of stored entries in
row i of H, so at most w_H) and Q_ij for SH (at most w_S), and P_i = Σ_j P_ij, Q_i = Σ_j Q_ij. Row i of H has at most
w_H stored entries, each meeting a row of S with at most w_S entries, so P_i ≤ w_H w_S, and likewise Q_i ≤ w_S w_H.

*The cases with c = +∞.* The code tests H and S for exact Hermitian symmetry and the stored entries of Ĉ, fl(|H|↑|S|↑)
and fl(|S|↑|H|↑) for finiteness first, and returns +∞ when a test fails; below, H and S are Hermitian and these entries
finite, so no product or sum in them overflowed (IEEE 754 propagates ±∞ and nan through + and ×).

*The computed commutator.* By Lemma U1 for the additive parts, and γ_k (real) or Assumption C with √2γ_{k+1} ≤ γ̇_k
(complex) for the relative parts, the computed entries satisfy |fl(HS)_ij − (HS)_ij| ≤ γ̇_{w_H}(|H||S|)_ij +
α_ij with α_ij ≤ κP_ij(1 + γ_{w_H})u_min, and |fl(SH)_ij − (SH)_ij| ≤ γ̇_{w_S}(|S||H|)_ij + β_ij with β_ij ≤
κQ_ij(1 + γ_{w_S})u_min. The subtraction has η = 0 and a relative error at most u in each real component, so
|fl(a − b) − (a − b)| ≤ u|a − b| for real and complex a, b. With a = fl(HS)_ij, b = fl(SH)_ij and |a − b| ≤
(1 + γ̇_{w_H})(|H||S|)_ij + α_ij + (1 + γ̇_{w_S})(|S||H|)_ij + β_ij (the exact commutator entry is at most (|H||S|)_ij +
(|S||H|)_ij in modulus), the computed Ĉ satisfies

    |Ĉ_ij − [H, S]_ij| ≤ γ̇_{w_H+1}(|H||S|)_ij + γ̇_{w_S+1}(|S||H|)_ij + (1 + u)(α_ij + β_ij),

using γ̇_m + u(1 + γ̇_m) ≤ γ̇_{m+1} (for real arithmetic Higham's Lemma 3.3; for complex arithmetic 2γ_{m+4} + u(1 +
2γ_{m+4}) ≤ 2γ_{m+5}, since γ_{m+5} − γ_{m+4} ≥ u). Scipy's products drop the positions whose computed sum is 0, so
there Ĉ_ij = 0 and the inequality is the same.

*The absolute products.* The upper moduli |H|↑ ≥ |H| and |S|↑ ≥ |S| are real and non-negative (Lemma M), and
fl(|H|↑|S|↑)_ij is a sum of at most w_H products of non-negative numbers; by M-U each product is at least its exact
value times 1 − u minus u_min and each addition loses at most a relative u, so â_ij := fl(|H|↑|S|↑)_ij ≥ (1 −
γ_{w_H})(|H|↑|S|↑)_ij − P_ij u_min, a position that scipy drops counting as â_ij = 0. Hence (|H||S|)_ij ≤ (â_ij + P_ij
u_min)/(1 − γ_{w_H}), and likewise (|S||H|)_ij ≤ (b̂_ij + Q_ij u_min)/(1 − γ_{w_S}) for b̂ := fl(|S|↑|H|↑).

*The entrywise bound.* By Lemma G, γ̄_{w_H+1} ≥ γ̇_{w_H+1} and γ̄′_{w_H} ≥ γ_{w_H}; by Lemma N, `sub_down`(1, γ̄′_{w_H})
≤ 1 − γ_{w_H} (positive for w_H ≤ 2²⁶) and k_H ≥ γ̇_{w_H+1}/(1 − γ_{w_H}), likewise k_S. Each stored entry of E1 =
`mul_up`(â, k_H) is ≥ k_H â_ij (Lemma N), likewise E2; the sum E1 + E2 at a position held by both is rounded and then
stepped up, which bounds the exact sum (Lemma N), and at a position held by one is that entry stepped up. So E_ij ≥ k_H
â_ij + k_S b̂_ij at every position, a dropped one counting as 0. The same holds for W = |Ĉ|↑ + E: W_ij ≥ |Ĉ_ij| + E_ij.
Combining,

    |[H, S]_ij| ≤ |Ĉ_ij| + k_H â_ij + k_S b̂_ij + (k_H P_ij + k_S Q_ij) u_min + (1 + u)(α_ij + β_ij)
               ≤ W_ij + [(k_H + κ(1 + γ_{w_H})(1 + u)) P_ij + (k_S + κ(1 + γ_{w_S})(1 + u)) Q_ij] u_min.

For w_H, w_S ≤ 2²⁶, k_H, k_S ≤ 2γ_{2²⁶+5}/(1 − γ_{2²⁶}) < 1 and κ(1 + γ_w)(1 + u) < κ + 1, so the bracket is at most (κ
+ 2)(P_ij + Q_ij). Summing over j, Σ_j |[H, S]_ij| ≤ Σ_j W_ij + (κ + 2)(P_i + Q_i)u_min ≤ ‖W‖_∞ + 2w_H w_S(κ + 2)u_min.
By Lemma I, `inf_norm_upper`(W) ≥ ‖W‖_∞; by Lemma A the second term is at most t_u; and `add_up` bounds their sum (Lemma
N); W has at most n stored entries per row, n ≤ 2²⁶, as Lemma I needs. So c ≥ ‖HS − SH‖_∞, or c = +∞ when a later step
overflowed (the code maps a sum that is not finite to +∞). For Hermitian H and S, C = [H, S] satisfies C^H = SH − HS =
−C, so ‖C‖₁ = ‖C^H‖_∞ = ‖C‖_∞ and ‖C‖₂ ≤ (‖C‖₁ ‖C‖_∞)^{1/2} = ‖C‖_∞. ∎

**Lemma F.** If every entry of S is 0, every product in Y and Z is a product with 0 and gives 0 (no rounding), so
M̂ = 0 = X^H S X. Otherwise S has an entry with a component of modulus at least 2⁻⁹⁰⁰, so S_r ≥ ‖S‖_∞ ≥ 2⁻⁹⁰⁰. Write
M = X^H S X, w = w_S, and c_w, c_n for the relative constants of the two inner products (each entry of Y is an inner
product of at most w terms, each entry of Z one of n terms): c_k = γ_k for real data and c_k = √2γ_{k+1} under
Assumption C for complex data. Under M-U they bound the δ-parts, and Lemma U1 gives the η-parts. Write ĉ := c_w + c_n +
c_w c_n. For real data ĉ ≤ γ_{w+n} (Higham, Lemma 3.3). For complex data, with a = w + 1 and b = n + 1, ĉ =
√2(γ_a + γ_b + γ_aγ_b) + (2 − √2)γ_aγ_b ≤ √2γ_{w+n+2} + γ_{w+1}γ_{n+1}, again by Lemma 3.3.

*Finiteness.* M̂ is finite. An operation that overflows gives ±∞, and every later + or × with it gives ±∞ or nan; an
entry Y_kj that overflowed meets every entry (Z)_ij through the product with conj(X_ki), which is ±∞ or nan unless X_ki
= 0, and a non-finite entry of Z makes the entries (M̂)_ij and (M̂)_ji non-finite. So every entry of Y that meets a
nonzero entry of X, every product and partial sum of Z and every sum z_ij + z̄_ji is finite, and M-U applies to each
(IEEE 754 propagation, for NumPy's BLAS and SciPy's products as for single operations, is assumed). A row k of X that is
zero contributes 0 to M and to Z whatever Y_kj is (the products with 0 are 0, or skipped), so below Y is restricted to
the other rows. Entrywise,

    |Y − SX| ≤ c_w |S||X| + a₁ 𝟙𝟙^T,      a₁ = κw(1 + γ_w)u_min,
    |Z − X^H Y| ≤ c_n |X|^T|Y| + a₂ 𝟙𝟙^T,   a₂ = κn(1 + γ_n)u_min,

and |Y| ≤ (1 + c_w)|S||X| + a₁𝟙𝟙^T. Hence

    |Z − M| ≤ |Z − X^H Y| + |X|^T|Y − SX| ≤ ĉ |X|^T|S||X| + B,
    B := (1 + c_n) a₁ |X|^T 𝟙𝟙^T + a₂ 𝟙𝟙^T,  B_ij = (1 + c_n) a₁ ‖x_i‖₁ + a₂.

Since ‖x_i‖₂² = (X^H X)_ii ≤ 1 + η ≤ 2, ‖x_i‖₁ ≤ √(2n), and ‖B‖_F ≤ g max_ij B_ij ≤ g κ u_min (1 + γ_n)²(1 + c_n)(w√(2n)
+ n). The first part is ≤ ĉ‖|X|^T|S||X|‖_F ≤ ĉ‖X‖_F²‖S‖_∞ ≤ ĉ g(1 + η)S_r, as in E-07 (‖|S|‖₂ ≤ ‖S‖_∞
for Hermitian S, ‖X‖_F² = tr X^H X ≤ g(1 + η)).

The Hermitian part: M̃ := (Z + Z^H)/2 satisfies ‖M̃ − M‖_F ≤ ‖Z − M‖_F, since M is Hermitian and M̃ − M = ((Z − M) + (Z
− M)^H)/2. The code forms each entry as fl(fl(z_ij + z̄_ji)/2): the addition has η = 0 and a relative error at most u
per component, the halving is exact unless its result is subnormal, where it errs by at most u_min per component. So
|M̂_ij − M̃_ij| ≤ u|M̃_ij| + √2 u_min and ‖M̂ − M̃‖_F ≤ u‖M̃‖_F + √2 g u_min, with ‖M̃‖_F ≤ ‖M‖_F + ‖Z − M‖_F ≤ (1 + ĉ)
g(1 + η)S_r + ‖B‖_F (‖M‖_F ≤ √g ‖M‖₂ ≤ √g(1 + η)‖S‖₂ ≤ g(1 + η)S_r). Altogether

    ‖M̂ − M‖₂ ≤ ‖M̂ − M‖_F ≤ (ĉ + u(1 + ĉ)) g(1 + η)S_r + (1 + u)‖B‖_F + √2 g u_min.

The code's constant γ exceeds ĉ + u(1 + ĉ) by at least 2u. Real data: γ = γ_{w+n+4} ≥ γ_{w+n} + 4u ≥ ĉ + 4u, and u(1 +
ĉ) ≤ 2u. Complex data: γ = 2γ_{w+n+8}; with m = w + n ≤ 2²⁷, so (m + 2)u ≤ 2⁻²⁶, √2γ_{m+2} ≤ √2(m + 2)u(1 + 2⁻²⁵), and
2γ_{m+8} − √2γ_{m+2} ≥ (2 − √2)(m + 2)u + 12u − 2⁻²⁴(m + 2)u ≥ 12u, while γ_{w+1}γ_{n+1} < 2⁻⁵³ = u ((w + 1)u, (n + 1)u
≤ 2⁻²⁷ + u) and u(1 + ĉ) < 2u; so γ − ĉ − u(1 + ĉ) ≥ 9u. It suffices that 2u·g(1 + η)S_r ≥ (1 + u)‖B‖_F + √2 g u_min.
With n, w ≤ 2²⁶: w√(2n) + n ≤ 2²⁶·2^{13.5} + 2²⁶ < 2^{39.6}, κ ≤ 6, (1 + u)(1 + γ_n)²(1 + c_n) < 1.01, so the right-hand
side is below g·u_min·(6.1·2^{39.6} + 1.5) < g·2⁻¹⁰³². The left-hand side is at least 2⁻⁵²·g·2⁻⁹⁰⁰ = g·2⁻⁹⁵². ∎

The margin is a factor of about 2⁸⁰. The proof uses the condition on S only through S_r ≥ 2⁻⁹⁰⁰; it does not use any
magnitude of X beyond η < 1, which gives ‖x_i‖₂ ≤ √2.

**Corollary S4′.** Corollary S4 holds with Lemma F in place of the no-underflow hypothesis on the formation of M: the
first part of the rounding term of Lemma E is the bound of Lemma F (with S_r = `inf_norm_upper(S)` ≥ ‖S‖_∞ and the
complex flag set as in Lemma E), and the second part is the eigensolver allowance as before; Weyl's inequality turns
‖M̂ − M‖₂ and the allowance into a bound on the distance of the sorted computed eigenvalues from those of M, which
Proposition 7 relates to the q_j. The scan of S checks the hypothesis of Lemma F (its threshold is the same 2⁻⁹⁰⁰). The
decision is Lemma X with B the bound. ∎

**Corollary C12′.** As Corollary C12, with Lemma F for the formation of M̂ (the first part of the rounding term of Lemma
D is (1 + 4u) times the bound of Lemma F) and with c from Lemma K when `labels_hook` computes it from the reference
matrix and S (both Hermitian: the reference matrix is the operator of the certificate, S is tested exactly). The
decision is Lemma X with B = t['bound']. ∎

## 3 Where the code implements it

Branch `fix/numerics-3.4` (commits ee6da10, 3f7210d).

| quantity | code | lemma |
|---|---|---|
| numbers read exactly | `eigenspace._exact_real`: 0-d arrays, NumPy integers and floats (≤ 8 bytes through `float`, wider through `as_integer_ratio`), Decimal with adjusted exponent in [−2000, 2000], float, Rational → Fraction; bool and anything else → None | X |
| decision | `eigenspace._label_decision`: Fractions throughout; lattice `round(x / L) * L`, `half = L / 2`; values sorted, `half = min(b − a) / 2`, nearest by `min(av, key=abs(a − x))`; `ok = (half is None or B < half) and all(abs(v − x) <= B)`; `float(v)` only after ok, OverflowError → ok False | X |
| record | `eigenspace._record_labels`: `certified_values`; `certified_values_exact` as `str(Fraction)` when a label is not a binary64 number | X |
| S4 caller | `certify_quantum_numbers`: `fp.underflow_scan` of S only (reason cites Lemma F), `finite_M` (INCONCLUSIVE "the computed X^H S X is not finite (an operation overflowed)"), then `_label_decision(est, bound, ...)` when `allowed_values is not None or lattice` | S4′, F, X |
| C-12 caller | `davis_kahan.approximate_symmetry_label`: the same scan of S, `finite_M`, and `_label_decision(est, D, ...)` with D = t['bound'] | C12′, F, X |
| additive term | `fp.umin_term(count) = ldexp(upper_float(count), −1075) + ULP_MIN`; +∞ for a refused or infinite count | A |
| row sums | `fp.inf_norm_upper` (unchanged; stated here for any range): `fl(fl(m · fl(1 + gamma(w + 1))) · _GUARD)`, `_GUARD = 1 + 8u` | I |
| commutator | `davis_kahan.commutator_bound`: `_is_hermitian` of H and S and finiteness of C, E1, E2 → else all fields +∞; `k = div_up(gamma_dot_up(w + 1, cplx), sub_down(1, gamma_dot_up(w, False)))`; `E1.data, E2.data = mul_up(·, k)`; `E = nextafter(E1 + E2, +∞)`; `W = nextafter(abs_up(C) + E, +∞)`; `t_u = umin_term(2 w_H w_S (8 if cplx else 3))`; `bound = add_up(inf_norm_upper(W), t_u)`, +∞ if not finite; field `hermitian` | K |

Rounding direction: every new quantity is an upper bound by construction (Lemma N for each step, `nextafter`
towards +∞ after each rounded sum of non-negative entries), and the decision has no rounding at all. The constants
k_H, k_S and the count of t_u are those of the proof of Lemma K. The tests are in `tests/test_labels_underflow.py`
(31 tests: the decision on the lattices 0.1, 1/3, Fraction(1, 10) and Decimal('0.1') and on values at and next to the
boundary, equality with the 3.3.1 decision on 1/2, 1 and S(S+1), the counterexamples of section 5 (i) and (iii), the
refusals, `umin_term` and `inf_norm_upper` in the subnormal range, the commutator in the subnormal range and its
+∞ cases) and `tests/test_c12_labels_fp.py` (a subnormal cluster vector entry is covered by the rounding term in both
label functions, no longer scanned).

## 4 Computational verification

`docs/proofs/verify_labels_underflow.py` (exact rationals, `fractions.Fraction`; square roots bracketed by integer
square roots). Run of 2026-12-03 at commit ba5b103, `--cases 20000 --seed 7` (output in
`docs/proofs/runs/labels_underflow.txt`, with the command and the commit at its top, 79 s):

- Lemma X: 20 000 decisions equal to an independent oracle in integers and Fractions; the labels are the nearest
  lattice points or values in all 20 000; the consequence (no other declared point within B) in all 20 000 (lattices
  1/2, 1, 1/3, 1/10, the float 0.1, Decimal('0.1'), small and huge powers of two; values S(S+1), random Fractions and
  floats; computed values at, one ulp inside and one ulp outside a decision boundary); on the lattices 1/2 and 1 and
  the sets S(S+1), 7 223 decisions and values equal to those of the 3.3.1 binary64 code;
- Lemma A: 20 000 counts (integers and floats over the whole range);
- Lemma I: 2 000 real and complex matrices with entries in and below the normal range;
- Lemma K: 424 commutators of random sparse Hermitian H, S, real and complex, at scales 2⁻⁵⁰⁰ to 2⁻⁶²⁰ and of ordinary
  size, and the 2 × 2 case of section 5 (iii);
- Lemma F: 200 formations of X^H S X as the label functions do it, S with every nonzero component at least 2⁻⁹⁰⁰, X
  with products that underflow, real and complex; largest ratio of the error to the bound 7.7·10⁻².

0 violations. Negative controls, each detected: (a) the 3.3.1 decision differs from the exact one on a general lattice
or general values, 687 cases; (b) `ldexp(c, −1075)` without + ULP_MIN is below c·2⁻¹⁰⁷⁵, 3 560; (c) row sums of
`numpy.abs` without the factors of `inf_norm_upper` are below ‖W‖_∞ for complex subnormal entries, 498; (d) the 3.3.1
commutator bound is below ‖HS − SH‖_∞, 79; (e) the commutator bound with `umin_term` set to 0 is below it, 14; (f) the
formation error exceeds the bound for S = 5000·2⁻¹⁰⁷⁴·I on 256 sites, 1.

The independent script `docs/proofs/independent/adversarial_labels_underflow.py` (section 6) at commit ba5b103
(`docs/proofs/runs/adversarial_labels_underflow_ba5b103.txt`): 0 violations in every check of the amended statement
(X1 to X6, A1, I1, K1, K2, F1, F2); 3 in F3 and 115 in F4, which test the statement as it was read (no finiteness
hypothesis, and the wording u‖M̂‖_F); all four controls fired.

## 5 Analytic cross-check

(i) *A float lattice.* L = 0.1 (the binary64 number 0.1000000000000000055…), e = fl(3·0.1) = 0.30000000000000004,
B = 10⁻¹⁷. Exactly, k = 3 and ℓ = 3L = 0.3000000000000000166…, |ℓ − e| = 2.78·10⁻¹⁷ > B: no decision. The 3.3.1 code
formed fl(3·L) = e, so |snapped − est| = 0 ≤ B, and recorded 0.30000000000000004 as a label, which is not a multiple of
L. With the values {v, 5}, v < 0 < e, the binary64 difference e − v can round below the exact one; with B that rounded
difference the 3.3.1 code accepted v, the exact decision does not (`tests/test_labels_underflow.py`).

(ii) *The lattices 1/2, 1 and the values S(S+1).* For L = 1/2 or 1, e/L and k·L are exact (a scaling by a power of two),
and the difference of e and its label is exact by Sterbenz's lemma (e ∈ [ℓ/2, 2ℓ]) or because ℓ = 0; the comparison of
2B with a binary64 distance is exact as well. For S(S+1) the least half-gap is 3/8 (between 0 and 3/4), so a label v ≥
3/4 within B < 3/8 has e ∈ [v/2, 2v], and the difference is exact again; a distance that is not exact exceeds 3/8 > B
before and after rounding. So the 3.3.1 decisions and values on these sets are those of Lemma X, which is why the
library's own records do not change (7 223 cases in section 4, and the record comparison of the changelog part).

(iii) *A commutator below the subnormal range.* H = [[0, a], [a, 0]], S = diag(b, −b): HS − SH = [[0, −2ab], [2ab, 0]]
and ‖HS − SH‖_∞ = 2|ab|. With |ab| ≈ 2⁻¹⁰⁷⁶ every product rounds to 0, so fl(HS) = fl(SH) = 0, the absolute products are
0, and the 3.3.1 bound is 0 < 2⁻¹⁰⁷⁵ ≈ 2|ab|. The bound of Lemma K is t_u ≥ 6·u_min = 3·2⁻¹⁰⁷⁴ > 2|ab|.

(iv) *The condition on S is needed.* S = 5000·2⁻¹⁰⁷⁴·I on 256 sites and x = (1/16)𝟙: fl(Sx) has entries fl(312.5·2⁻¹⁰⁷⁴)
= 312·2⁻¹⁰⁷⁴ (ties to even), each product of X^H Y is fl(19.5·2⁻¹⁰⁷⁴) = 20·2⁻¹⁰⁷⁴, and M̂ = 5120·2⁻¹⁰⁷⁴ against M =
5000·2⁻¹⁰⁷⁴: an error of 120·2⁻¹⁰⁷⁴, while γ S_r (1 + η) g ≈ 2.9·10⁻¹⁴·5000·2⁻¹⁰⁷⁴. The margin of Lemma F is a factor of
about 2⁸⁰ (section 2), so the threshold could be lowered to about 2⁻⁹⁸⁰; it is kept at the 2⁻⁹⁰⁰ of `fp.underflow_scan`,
which other statements share.

(v) *The finiteness of M̂ is needed.* S = [[0.75Ω]], X = [[1]]: Y = Z = 0.75Ω and fl(Z + Z^H) = +∞, so M̂ = +∞; the
bound of Lemma F is finite. The code reports INCONCLUSIVE.

## 6 Status

Derived on 2026-12-03 (UNVERIFIED, D-12). Machine-checked: section 4 (20 000 + 20 000 + 2 000 + 424 + 200 random and
adversarial cases, 0 violations, six controls detected). Independent re-derivation
(`docs/proofs/independent/labels_underflow.md`, written from section 1 and the cited statements before sections 2 to 6
were read; a fresh-context derivation, not a human check), with verdicts X, A, I AGREES-WITH-REMARKS, K GAP, F ERROR,
S4′ and C12′ GAP. Its findings and what was done:
- R-1 (a label beyond Ω): the values are computed after the decision, and such a label withdraws it (3f7210d; X6 0
  at ba5b103); R-2 (Decimal exponents): bounded in `_exact_real`; R-3 (repeated values, both sets, an empty list,
  falsy lattices): stated in Lemma X;
- R-4 (`ldexp`): stated as an assumption, and the proof of Lemma A now needs faithful rounding only; R-5 (`_GUARD`
  and SciPy's row sum): stated in Lemma I;
- R-6 (widths): n ≤ 2²⁶ added to Lemma K; R-7 (non-finite products) and R-9 (Hermitian H and S): `commutator_bound`
  returns +∞ in both cases (3f7210d); R-8 (the count has slack): noted, not changed;
- R-10 (overflow): the finiteness of M̂ is a hypothesis of Lemma F, checked by both label functions (INCONCLUSIVE
  otherwise); the three F3 cases of the independent script all have a non-finite M̂;
- R-11 (complex constants): Assumption C is stated, and the proof of Lemma F composes the constants of Assumption C,
  not those of `gamma_dot`; the assumption concerns every complex inner product of the library that uses `gamma_dot`
  (Lemma E of `s4_quantum-numbers.md`, Lemma D of `c12_labels.md`, Lemma 5 of E-07 and others), recorded as an open
  item;
- R-12 (the Hermitian part): the statement now reads u‖M̃‖_F + √2 g u_min (F4 tested the old wording);
- R-13 (conditions stronger than needed): section 5 (iv).

Sarang's check (D-12): pending.
