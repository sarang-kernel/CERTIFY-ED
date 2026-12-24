# Proposition 15: linear combinations of certified observables (S4 extension)

Implements: `certify_ed/correlations.py` (`combine_certified`, `modulus_upper`, `certify_correlations`,
`structure_factor`, `certify_observable_general`). Depends on Theorem 6 (`docs/theory.md`, Section 4: the
projector-level bound |tr(P O) − tr(Xᴴ O X)| ≤ b for a certified cluster). Notation as in `docs/theory.md`,
Section 9.2. The lift of the correlation statements to other operator classes is a separate track; this
document covers the mathematics that the present code implements.

## 1. Statement

**Hypotheses.**
(H1) P is the spectral projector of a certified cluster of g eigenvalues (Theorem 6), O_1 … O_m are the
matrices actually passed to `certify_observable` (Hermitian, as stored in floating point), and for each k a
value v_k ∈ C and a bound b_k ≥ 0 are given with |tr(P O_k) − v_k| ≤ b_k (Theorem 6 including its rounding
term; v_k is complex only for the Hermitian decomposition of C-05, where v_k = v_H + i v_K and b_k = b_H + b_K).
(H2) a_1 … a_m ∈ C are the coefficients *as stored in floating point* (binary64 pairs).
(H3) The standard model of floating-point arithmetic (Higham 2002, §2.2) with unit roundoff u = 2^−53: every
+, −, ×, ÷, √ returns the exact result times (1 + δ), |δ| ≤ u, with no overflow and no underflow in the
operations listed in Section 3 (the only subnormal-range operation, |x| + |y| for a tiny component, is
exact in any case).

**Proposition 15.** Σ_k a_k tr(P O_k) lies within Σ_k |a_k| b_k of Σ_k a_k v_k:
  | Σ_k a_k tr(P O_k) − Σ_k a_k v_k | ≤ Σ_k |a_k| b_k.                                                   (1)

**Floating-point corollary (what `combine_certified` returns).** Let val = fl(Σ_k a_k v_k) be the value
computed by numpy (complex products, then a summation in any order) and
  B = Σ^↑_k up(|a_k|^↑ b_k) + up(2 γ_{m+2} Σ^↑_k up(|a_k|^↑ |v_k|^↑)),
where |z|^↑ := `modulus_upper(z)` ≥ |z|, up(x) := fl(x (1 + 8u)) ≥ x for x computed with one rounding,
Σ^↑ is the sum accumulated with `add_up` (every partial sum rounded up) and γ_n = nu/(1 − nu). Then
  | Σ_k a_k tr(P O_k) − val | ≤ B.                                                                         (2)

**Lemma A (modulus bound).** For z = x + iy with x, y binary64 and (if both are nonzero) |x|, |y| ≥ 2^−500,
`modulus_upper(z)` = up(fl(√(fl(fl(x²) + fl(y²))))) ≥ |z|; if a component is below 2^−500,
`modulus_upper(z)` = up(fl(|x| + |y|)) ≥ |z|; if a component is 0 it is the other's absolute value.

**Lemma B (rounding of the complex dot product).** |fl(Σ_k a_k v_k) − Σ_k a_k v_k| ≤ γ_{m+2} Σ_k |a_k||v_k|.

**Uses in the code (each is (1)–(2) with specific coefficients).**
* Batch of observables: m independent Theorem 6 records; (1) is not even needed.
* Two-point functions C_ij = tr(P O_i O_j): a single Theorem 6 record with O = the stored matrix O_i O_j
  (i ≠ j) or O_i² (i = j); per-state value fl(v/g) with a bound of at least b/g + |fl(v/g) − v/g|.
* Hermitian decomposition (C-05): tr(P O) = tr(P H) + i tr(P K) is (1) with a = (1, i), bound b_H + b_K
  (formed with `add_up`).
* Static structure factor: S(q) = (1/N) Σ_{i,j} e^{iq·(r_i − r_j)} C_ij over all ordered pairs of the N sites of the record (another
  N is refused, and so are positions that are not finite or of another dimension than q; the position with the index of a site belongs to
  it; a list that is too short for that must have N entries and is taken in the order of the sites; without positions r_i = i), for the
  binary64 vectors q and r_i taken exactly. The code uses stored coefficients a_ij with |a_ij − e^{iq·(r_i−r_j)}/N| ≤ e_ij
  (Lemma D) and values v_ij with |C_ij − v_ij| ≤ b_ij, C_ji from C_ij where Lemma C gives it and computed otherwise; then
  |S(q) − val| ≤ B + Σ_ij e_ij(|v_ij| + b_ij), with B of (2).

**Lemma C (the two orders of a pair).** Let a_i, b_j be the operators of two letters a, b at the sites i ≠ j of one model
(for fermions with their sign strings), P Hermitian and C_ij = tr(P a_i b_j). If b is the adjoint of a, then
C_ji = conj(C_ij). If a = b is Hermitian and a_i, a_j commute, then C_ij = C_ji is real. For other pairs of letters no such
relation holds: for a = x, b = z and P the projector onto a product state with different spin directions at the two
sites, C_ij and C_ji are independent.

**Lemma D (phases).** Let θ be rational with |θ| ≤ 2²⁰, k ≥ 0 the least integer with |θ|/2^k ≤ 1/2, X = ⌊θ2^{256−k}⌋, and let
T_0 = 2²⁵⁶, T_{m+1} = ⌊⌊T_m|X|/2²⁵⁶⌋/(m + 1)⌋; let c = Σ_{m<48}(±)T_m over the even and s over the odd m with the signs of the
Taylor series, s negated for X < 0; and apply (c, s) ← (⌊(c² − s²)/2²⁵⁶⌋, ⌊2cs/2²⁵⁶⌋) k times. Then
|c2⁻²⁵⁶ − cos θ| and |s2⁻²⁵⁶ − sin θ| are at most 2⁻²⁰⁰.

**What is *not* claimed .**
(D) The operator of a two-point function is the stored product matrix fl(O_i O_j). For local operators with
dyadic entries (spin-1/2 x, y, z, ±, n; any ±1/2, ±1, ±i/2 entries) the product entries are exact; for
entries such as 1/√2 (spin-1 x, y) the stored product is rounded and the statement refers to it, not to the
exact O_i O_j. The record names it (`operator_hypothesis`). Making the product exact or bounding its
rounding belongs to the correlation lift (`C-04_correlation_lift.md`).

## 2. Proof

**(1).** Write t_k = tr(P O_k). Then Σ a_k t_k − Σ a_k v_k = Σ a_k (t_k − v_k), and by the triangle inequality
and |a_k (t_k − v_k)| = |a_k||t_k − v_k| ≤ |a_k| b_k, the modulus is at most Σ |a_k| b_k. ∎

**Lemma A.** Let r = |z| = √(x² + y²). *Main branch* (|x|, |y| ≥ 2^−500): x², y² ≥ 2^−1000 are normal, so (H3)
applies: fl(x²) = x²(1+δ₁), fl(y²) = y²(1+δ₂), p := fl(fl(x²) + fl(y²)) = (x²(1+δ₁) + y²(1+δ₂))(1+δ₃) ≥
r²(1−u)² (all |δ| ≤ u, the terms positive). IEEE 754 requires a correctly rounded square root, so s := fl(√p)
= √p (1+δ₄) ≥ r (1−u)(1−u) = r(1−u)². Finally up(s) = fl(s(1+8u)) ≥ s(1+8u)(1−u) ≥ r(1−u)³(1+8u) ≥ r, because
(1−u)³(1+8u) = 1 + 5u − 21u² + 23u³ − 8u⁴ ≥ 1 for 0 < u ≤ 1/8 (the term 5u dominates 21u² when u ≤ 5/21). *Tiny
branch*: |x| + |y| ≥ r always (the 1-norm dominates the 2-norm), fl(|x| + |y|) = (|x| + |y|)(1+δ) with |δ| ≤ u
(addition satisfies the model in the whole range, subnormals included, since a subnormal sum is exact), and
up(·) ≥ (|x|+|y|)(1−u)²(1+8u) ≥ r. *Zero component*: exact. ∎

**Lemma B.** numpy forms each product p_k = fl(a_k v_k) with the four-multiplication formula (or with fused
multiply-adds, depending on the build); in both cases p_k = a_k v_k (1 + δ_k) with |δ_k| ≤ √2 γ_2 (Higham
2002, Lemma 3.5, for the conventional formula; Jeannerod, Kornerup, Louvet, Muller, *Math. Comp.* 86 (2017)
881–898, give ≤ 2u for the FMA variants, which is smaller). The sum of the m products is then formed by
some sequence of m − 1 complex additions (numpy uses pairwise summation; the argument does not depend on
the order). Each complex addition satisfies fl(x + y) = (x + y)(1 + δ), |δ| ≤ u (Higham, Lemma 3.5). Every
summand passes through at most m − 1 additions, so fl(Σ p_k) = Σ p_k (1 + θ_k) with |θ_k| ≤ γ_{m−1}
(Higham, Lemma 3.1: a product of at most n factors (1 + δ_i), |δ_i| ≤ u, is 1 + θ_n with |θ_n| ≤ γ_n; this is
the standard summation analysis of Higham §4.2, valid for any ordering). Hence
  |fl(Σ a_k v_k) − Σ a_k v_k| ≤ Σ |a_k v_k| |(1 + δ_k)(1 + θ_k) − 1| ≤ Σ |a_k||v_k| (√2 γ_2 + γ_{m−1} + √2 γ_2 γ_{m−1}).
Now √2 γ_2 ≤ γ_3 (equivalent to 2√2(1 − 3u) ≤ 3(1 − 2u), true for u ≤ 1/8 since 2√2 < 3), and Higham's Lemma
3.3 gives γ_j + γ_k + γ_j γ_k ≤ γ_{j+k}, so the constant is at most γ_3 + γ_{m−1} + γ_3 γ_{m−1} ≤ γ_{m+2}. (For
m = 1 there is no addition and the bound √2 γ_2 ≤ γ_3 suffices.) ∎

**(2).** By (1) and Lemma B,
  |Σ a_k t_k − val| ≤ |Σ a_k t_k − Σ a_k v_k| + |Σ a_k v_k − val| ≤ Σ |a_k| b_k + γ_{m+2} Σ |a_k||v_k|.
It remains to show that B is at least the right side. *Products:* with |a_k|^↑ ≥ |a_k| (Lemma A) and b_k ≥ 0,
fl(|a_k|^↑ b_k) ≥ |a_k|^↑ b_k (1−u), and up(·) multiplies by at least (1+8u)(1−u), so up(|a_k|^↑ b_k) ≥
|a_k|^↑ b_k (1−u)²(1+8u) ≥ |a_k| b_k. Likewise up(|a_k|^↑ |v_k|^↑) ≥ |a_k||v_k|. *Sums:* `add_up(s, t)` =
nextafter(fl(s + t), +∞) ≥ s + t, because fl(s + t) is the binary64 nearest to s + t and the next binary64
above it is therefore ≥ s + t; by induction the accumulated Σ^↑ is ≥ the exact sum of its terms. *Rounding
term:* `gamma(m+2)` computes ν = (m+2)u exactly (an integer times a power of two) and then fl(ν / fl(1 − ν))
≥ γ_{m+2} (1−u)/(1+u) ≥ γ_{m+2}(1 − 2u); the factor 2 is exact; the product with Σ^↑ loses (1−u); up(·) gives
(1+8u)(1−u). Altogether the computed term is ≥ 2 γ_{m+2} Σ|a_k||v_k| (1−2u)(1−u)³(1+8u) ≥ 2 γ_{m+2} Σ|a_k||v_k|
(the product of the factors is 1 + 3u − O(u²) ≥ 1), which is ≥ γ_{m+2} Σ|a_k||v_k| with a factor 2 to spare.
The final `add_up` of the two parts is again ≥ their sum. ∎

**Uses.** *Per-state bound:* for g = 1 the quotient is exact and up(b) ≥ b. For g > 1, |fl(v/g) − v/g| ≤
u|fl(v/g)| + 2⁻¹⁰⁷⁵ (half a unit in the last place of the result, or of the subnormal grid), and the code adds
`mul_up(U, |fl(v/g)|)` and 2⁻¹⁰⁷⁴ to `div_up(b, g)` with `add_up`; for the real part of a complex value the same. *Two-point functions:*
for site operators on different sites, O_i O_j = O_j O_i and (O_i O_j)ᴴ = O_jᴴ O_iᴴ = O_j O_i = O_i O_j, so the
operator is Hermitian and tr(P O_i O_j) is a Theorem 6 observable; C_ji = C_ij exactly. For the two-letter
case see Lemma C; the decomposition O = H + iK with H = (O + Oᴴ)/2, K = (O − Oᴴ)/(2i) gives tr(P O) = tr(P H) + i tr(P K)
by linearity, and (1) with a = (1, i) gives the bound b_H + b_K (the code checks that H and K were formed exactly, else
the record is INCONCLUSIVE, and so is every structure factor formed with it). *Structure factor:* with the exact coefficients A_ij = e^{iq·(r_i−r_j)}/N,
S(q) − val = Σ(A_ij − a_ij)C_ij + (Σa_ijC_ij − val). The first sum is at most Σe_ij|C_ij| ≤ Σe_ij(|v_ij| + b_ij), the second at
most B by (2). A sum over fewer than all ordered pairs is not S(q); the code refuses it. S(q) is real when C_ji =
conj(C_ij), since the terms (i, j) and (j, i) are conjugates, and need not be otherwise; the code reports both parts of
val, each within the bound. ∎

**Lemma C.** (a_ib_j)ᴴ = b_jᴴa_iᴴ. If b = aᴴ as a letter, then b_jᴴ = a_j and a_iᴴ = b_i, because the operator of the adjoint
letter at a site is the adjoint of the operator there (for a fermion letter the sign string is Hermitian and commutes
with the local factor at another site). So (a_ib_j)ᴴ = a_jb_i and C_ji = tr(P(a_ib_j)ᴴ) = conj tr(a_ib_jP) = conj(C_ij). The
second statement is (a_ia_j)ᴴ = a_ja_i = a_ia_j. For the third take P = |ψ⟩⟨ψ|, ψ = ψ₁ ⊗ ψ₂: C_12 = ⟨x⟩₁⟨z⟩₂ and C_21 = ⟨x⟩₂⟨z⟩₁. ∎

**Lemma D.** Write U = 2⁻²⁵⁶ and x = θ/2^k, |x| ≤ 1/2; X U = x − ε₀ with 0 ≤ ε₀ < U, and the floor of a non-positive x moves it
away from 0 by less than U, so |XU| ≤ 1/2 + U. Put y = |X|U. T_mU ≤ y^m/m! and the error grows by at most two units per
step: y^{m+1}/(m+1)! − T_{m+1}U ≤ (y/(m+1))(y^m/m! − T_mU) + 2U, so it is at most 4U for every m. Hence the 48 terms give the
partial sums of cos y and sin y within 24 · 4U = 96U each, the tail of the series is below (0.51)⁴⁸/48! < 2⁻²⁴⁹, and
|cos x − cos XU|, |sin x − sin XU| ≤ U. So the start values have an error of at most E₀ = 2⁻²⁴⁸. One doubling maps
z = c + is with |z − e^{iφ}| ≤ e to z² with |z² − e^{2iφ}| ≤ e(2 + e), and the two floors add at most √2 U: e′ ≤ 2.01e + 2U for
e ≤ 0.01. With |z − e^{iφ}| ≤ √2E₀ at the start and k ≤ 21 doublings, e ≤ 2.01²¹(√2 · 2⁻²⁴⁸ + 2U) < 2⁻²²⁵ < 2⁻²⁰⁰. ∎
The coefficient a_ij is formed as (c/(N2²⁵⁶), s/(N2²⁵⁶)) with Python's correctly rounded division of integers, and e_ij is
the sum of the two exact distances |Re a_ij − c/(N2²⁵⁶)| and |Im a_ij − s/(N2²⁵⁶)| and 2 · 2⁻²⁰⁰/N, rounded up.

*Classical results cited.* Triangle inequality; Higham, *Accuracy and Stability of Numerical Algorithms*,
2nd ed. (2002): Lemma 3.1 (γ_n), Lemma 3.3 (γ_j + γ_k + γ_j γ_k ≤ γ_{j+k}), Lemma 3.5 (complex arithmetic),
§4.2 (summation in any order); Jeannerod, Kornerup, Louvet, Muller (2017) for complex multiplication with
FMA; IEEE 754-2008 §5.4.1 (square root is correctly rounded).

## 3. Where the code implements it

The line numbers are those of 30 October 2026; the code is found by the names.

`certify_ed/correlations.py` (line numbers of this revision, 272 lines):

* Lemma A: `modulus_upper` (129–141): the zero-component cases, the 2^−500 threshold, `up(math.sqrt(x*x +
  y*y))` (rounding: `up` is the (1 + 8u) guard of `fp.py`, applied to a quantity with three roundings).
* (2): `combine_certified` (144–163): `val = complex(np.sum(a * v))` (155); `bound` accumulated with `add_up` of
  `up(ma * bk)`; `sum_av` accumulated with `add_up` of `up(ma * modulus_upper(vk))` (158–161); `rnd = up(2 *
  gamma(m + 2) * sum_av)` (162); return `add_up(bound, rnd)` (163). Every rounding is upward. (The 3.1 code
  used `np.abs(a)` — a libm hypot — for |a_k| and multiplied the rounding term by (1 + 8u) after a
  nearest-rounded sum, which the proof could not cover for m > 8; the bound can only have grown by a few ulps.)
* per-state value and bound: `_per_state`, in both forms of the two-point functions and in `structure_factor`.
* Hermitian decomposition: `certify_observable_general` (86–125): `bound = float(add_up(rh["bound"], rk["bound"]))`
  (102).
* Two-point functions: `certify_correlations` (166–223) with the record field `operator_hypothesis` (D2, 190).
* Lemma C: `_pair_rule` (`conjugate_symmetry` in the record names the rule that was used; every ordered pair is computed
  when there is none).
* Structure factor: `structure_factor` (the table of C_ij by the rule, ValueError for a missing pair, the coefficients
  and e_ij of `_phase_coefficient`, Lemma D in `_unit_phase`, `combine_certified`, then Σe_ij(|v_ij| + b_ij) with `mul_up`
  and `add_up`).

Until 23 December 2026 the code took C_ji = conj(C_ij) for every two letters, which is false for letters such as "zx"
(the certified S(q) was wrong for them), and used the phases of the platform's cos and sin without a bound.

## 4. Computational verification

`docs/proofs/verify_P15.py` (run: `python docs/proofs/verify_P15.py --random 500 --seed 0`):

* Part A, (2) end to end in exact arithmetic: 500 random cases with m ∈ {1, 2, 3, 8, 16, 64, 256, 1000}
  coefficients (uniform complex, Pythagorean-modulus rationals so that |a_k| is rational and the adversary
  can saturate |d_k| = b_k exactly in the direction of conj(a_k), or all components ≈ 2^−520, the tiny branch
  of Lemma A), values v_k real or complex, bounds b_k ∈ 10^−16 … 1; exact traces t_k = v_k + d_k with |d_k| ≤
  b_k exactly rational; the check |Σ a_k t_k − val|² ≤ bound² in `fractions.Fraction`. 32 adversarial cases:
  m = 1 saturated; exact cancellations Σ a_k v_k = 0 with Σ|a_k||v_k| up to 2·10^10; m = 5000; all-tiny
  coefficients; the empty sum; the per-state division up(b/g) ≥ b/g for 20 (b, g) pairs.
* Part B, Lemma A: 511 complex numbers with components spanning 2^−520 … 2^300 (both branches, the
  threshold itself, 5e−324, components 0, (3, 4), (0.6, 0.8), (1/3, 1/7)): `modulus_upper(z)`² ≥ x² + y² exactly;
  worst overestimate in the main branch 2.2e−15 relative (two ulps: the (1 + 8u) guard).
* Part C, Lemma B: 100 numpy complex dot products with m ∈ {1, 2, 7, 100, 1000, 20000}, 30 % with exact
  cancellation (second half the negative of the first), the error measured exactly against
  γ_{m+2} Σ |a_k|^↑ |v_k|^↑; the largest observed error was 0.41 of the bound.
* Part D, Lemma D: the coefficients and phases against mpmath at 120 digits.
* Part E, Lemma C and S(q) end to end: `certify` on small chains with random fields, letters that are and are not adjoint, against the exact
  projector.
* Negative controls: the bound reduced by a tenth, the largest component in place of a modulus, 24 terms of the series, and
  C_ji = conj(C_ij) for letters that are not adjoint.

Result (seed 0): 1111 random + 32 adversarial cases, 0 violations.

## 5. Analytic cross-check

*Two terms, real.* a = (1, −1), v = (x, x), b = (0, 0): the exact combination is 0, val = fl(x − x) = 0 exactly,
and the bound is the rounding term 2γ_4 · 2|x| ≈ 8.9e−16 |x| ≥ 0 — nothing is certified wrongly, and the
bound shows the price of the a priori analysis for a sum that happens to be exact.

*Saturation.* With m = 1, a = (3 + 4i)/5 (|a| = 1), v = 0, b = 1 and the true trace t = conj(a) (|t| = b), the
combination a t = 1 lies exactly at distance b = 1 from val = 0: (1) is attained, and the computed bound
exceeds 1 by the rounding term only (≈ 5e−16 · |a||v| = 0 here, so by the ulp of `up`). The verification's
Pythagorean cases are this configuration at random scales.

*Structure factor at q = 0.* a_ij = 1/N exactly (fl(e^{0}) = 1), S(0) = (1/N) Σ_ij C_ij = (1/N) tr(P (Σ_i O_i)²):
Proposition 15 reduces to Theorem 6 for the operator (Σ_i O_i)²/N with the bound (1/N) Σ_ij b_ij, which is the
sum of the N² single-pair bounds; for g = 1 and O_i = S^z_i this is the total-S^z fluctuation.

*Limit of many terms.* For m → ∞ with fixed Σ|a_k||v_k|, the rounding term grows like 2(m + 2)u Σ|a_k||v_k|,
the linear-in-m behaviour of recursive summation (Higham §4.2); for the structure factor m = N² and
Σ|a_k||v_k| ≤ (1/N) Σ|C_ij| ≤ N max|C_ij|, so the term is ≈ 2N³u max|C_ij| ≈ 2e−13 for N = 10: negligible
against Theorem 6 bounds of order 10^−10 but not against exact degeneracies, which is why it is kept.

## 6. Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to ab7d1d7 (machine check:
docs/proofs/runs/verify_P15_ab7d1d7.txt; independent re-derivation: VERDICTS.md row P15_summed_bounds, AGREES at
aef8141; further re-derivation: docs/proofs/independent/P15_summed_bounds.md, GAP at 8ba080c; further re-derivation:
docs/proofs/independent/P15_summed_bounds.md, AGREES at ab7d1d7; machine-check exceptions: none; review: round 18;
rests on: the statements of the derivation documents that its content names, each of which has this status; remarks:
all resolved except the open conditions; open conditions: (D1) and (D2), that the operators and coefficients are the
stored ones; Assumption C for complex data (the order of evaluation of the sparse and BLAS kernels, which the library
does not check)). Not a human check.

Derived on 2026-10-30; machine-checked (1111 random + 32 adversarial cases, 0 violations);
independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict AGREES, docs/proofs/VERDICTS.md).
