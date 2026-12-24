# Independent re-derivation: moments_underflow (Lemmas P, V, W, M1 and M5)

This document was written on 2026-12-08 (it is not a human check) as the third leg of rule D-12. Its inputs were
the header, 'Context' and section 1 of `docs/proofs/moments_underflow.md` at commit 9b9a18a (branch
fix/numerics-3.4), the code excerpts of `certify_ed/fp.py`, `certify_ed/moments.py` and
`certify_ed/spectral_bounds.py` at that commit, and the cited statements (model M-RN and Lemmas N, G, Q and C of
`s4_quantum-numbers.md`; model M-U and Lemmas U1, U2, U2b and U3 of `int05_underflow.md`; Lemmas A and I of
`labels_underflow.md`; Lemma M of `fp_modulus-up.md`; Lemmas 1 to 3 of `C-07_moments.md`; Lemmas 5 to 7 of
`C-07b_spectral_bounds.md`). It was written before the author's proofs (sections 2 to 6) were read. The adversarial
script is `docs/proofs/independent/adversarial_moments_underflow.py`; its output is
`docs/proofs/runs/adversarial_moments_underflow.txt`.

**UNVERIFIED (D-12):** this document is the independent leg only. It is not checked by Sarang, and nothing below says it
is.

## 0 Statement as read

### 0.1 What is claimed

The statement claims five things, with no hypothesis on the magnitude of any intermediate quantity.

- Lemma P: the norm power h_k = up(h_{k-1} H̄) + ULP_MIN is an upper bound on H̄^k, including in the subnormal range
  and at the overflow threshold.
- Lemma V: the bound of `_apply_error_bounds` for one application fl(Bz) is +∞ or at least ‖fl(Bz) − Bz‖₂. The
  bound is a relative part, formed from upward operations on t = fl(|B|↑ m), plus one additive term
  `umin_term(√n̄ a)`.
- Lemma W: the same for one step â(z) = fl(fl(fl(Hz) − fl(cz)) s) of the Chebyshev recurrence, for every scale s > 0.
- Lemmas M1 and M5: the recorded intervals contain m_k = tr(P O H^k O)/g and τ_j = tr(P O T_j(A) O)/g whenever
  their ends are finite.

The Remark keeps the scan of the stored inputs as a gate that the proofs do not use. It also claims that the
spectral interval of M5 is valid in any range.

### 0.2 Facts used throughout (derived here from M-RN and M-U)

Write θ := 2¹⁰²⁴ − 2⁹⁷⁰ for the overflow threshold of rounding to nearest. A result with |z| < θ rounds to a
finite value; a result with |z| ≥ θ rounds to ±∞. Write λ = 2⁻¹⁰²² and ULP_MIN = 2⁻¹⁰⁷⁴ = 2u_min.

- (a) Monotonicity. Rounding to nearest is monotone and fixes F. Hence a ∈ F and a ≤ z imply a ≤ fl(z).
- (b) Two forms of the rounding error. For |z| < θ, M-U gives |fl(z) − z| ≤ max(u|z|, u_min). If moreover
  |fl(z)| ≥ λ, then |fl(z) − z| ≤ u|fl(z)|. Proof: for fl(z) ∈ [2^e, 2^{e+1}) the spacing is 2^{e−52}, so the
  error is at most 2^{e−53} ≤ u|fl(z)|; at fl(z) = 2^e the spacing below is half as large, so the bound still
  holds; at fl(z) = Ω with z ∈ (Ω, θ) the error is below 2⁹⁷⁰ ≤ uΩ.
- (c) Exact small sums. On [0, 2λ) the binary64 grid has spacing 2⁻¹⁰⁷⁴. Hence a sum or difference of two
  binary64 numbers whose exact value lies below 2λ = 2⁻¹⁰²¹ in modulus is exact. More generally, + and − have
  η = 0 in every range (M-U).
- (d) Lemma N. `add_up`, `mul_up` and `div_up` give upper bounds, and `sub_down` and `add_down` give lower bounds,
  for finite operands in every range. Note that `mul_up(0, x)` = 2⁻¹⁰⁷⁴ for finite x. For an operand ±∞ or nan,
  the result is ±∞ or nan.
- (e) Finiteness. With +, −, × and division by a finite nonzero number, a non-finite operand gives a non-finite
  result (∞·0 = nan). Hence a finite computed result has only finite intermediates in its evaluation tree. Each
  intermediate then has an exact value below θ, so M-U applies to every operation of the tree.
- (f) A Bernoulli bound. For wu < 1/2, 1 − γ_w = (1 − 2wu)/(1 − wu) ≤ 1 − wu ≤ (1 − u)^w.

### 0.3 Code not in the excerpts

The derivations below rely on several items whose code is not in the excerpts.

- The value of `fp._GUARD` (F1).
- `abs_up`, `modulus_up` and `max_nnz_per_row` (F2), and the bodies of `exact_dot` and `exact_sum` (Lemmas U2b, F4).
- The helper `moments._abs`. `certified_moments` passes `_abs(O)` and `_abs(H)` to `_apply_error_bounds`, whereas
  Lemma V is stated for `abs_up(B)`.
- `_as_matrix`, `precision.summed` and the constant `UNDERFLOW_THRESHOLD`.

These items are taken as the statement describes them and are listed as findings in section 8.

## 1 Lemma P

**Proof.** Let x, y ∈ F be finite and non-negative. Put z = xy, p = fl(z), q = fl(p·G) and r = fl(q + ULP_MIN). The
`+ 0.0` of `up` does not change a non-negative value other than −0.0.

Step 0 (the final addition). q ∈ F and q ≤ q + ULP_MIN, so r ≥ q by fact (a). If q < λ, then q + ULP_MIN ≤ λ is
representable, so r = q + ULP_MIN exactly. If q = +∞, then r = +∞. Hence r ≥ q in every case, and r = +∞ exactly
when q = +∞.

Case A (z < λ). The grid below λ has spacing 2⁻¹⁰⁷⁴, so p ≥ z − u_min. Since G > 1, pG ≥ p and q ≥ p by fact (a).
- If q < λ, Step 0 gives r = q + 2u_min ≥ z + u_min > z.
- If q ≥ λ, then r ≥ q ≥ λ > z.

Case B (λ ≤ z < θ). By fact (a), p ≥ λ, and by fact (b), z ≤ p(1 + u).
- If pG < θ, then q ≥ λ and fact (b) gives pG ≤ q(1 + u). Hence z ≤ q(1 + u)²/G ≤ q ≤ r when G ≥ (1 + u)².
- If pG ≥ θ, then q = r = +∞.

Case C (z ≥ θ). Then p = +∞, q = +∞·G = +∞ and r = +∞.

Overflow. If Ω < z < θ, then p = Ω. Since ΩG − Ω = 8uΩ ≈ 2⁹⁷⁴ > 2⁹⁷⁰, ΩG ≥ θ and r = +∞. So "r = +∞ when xy
overflows" holds both for z ≥ θ and for z ∈ (Ω, θ).

An infinite operand. If one operand is +∞ and the other is positive, the product is +∞ and r = +∞.

The recursion. h_0 = 1 > 0, and h_k ≥ ULP_MIN > 0 for k ≥ 1, so h_{k−1} is never 0.
- If H̄ = 0, then h_k = ULP_MIN for every k ≥ 1, which is never +∞.
- Hence h_{k−1} = +∞ requires H̄ > 0, and the undefined product +∞·0 never occurs.
- For H̄ = +∞, h_1 = +∞ and h_k = +∞ for every k ≥ 1.

By induction, h_k ≥ h_{k−1}H̄ ≥ H̄^{k−1}H̄ = H̄^k for every H̄ ∈ [0, +∞]. ∎

**The additive term is needed.** Take x = 5·2⁻¹⁰⁷⁴ and y = 1/2. Then z = 2.5·2⁻¹⁰⁷⁴, and p = 2·2⁻¹⁰⁷⁴ (the tie goes
to even). Next, pG rounds back to 2⁻¹⁰⁷³, so up() alone gives 2⁻¹⁰⁷³ < z, while r = 3·2⁻¹⁰⁷⁴ ≥ z. Similarly,
x = 2⁻⁵³⁷ and y = 2⁻⁵³⁸ give z = u_min, p = q = 0 and r = 2⁻¹⁰⁷⁴.

**False, imprecise or unused in the statement.**
- (i) "The proof needs G ≥ (1 + u)²" holds only with the second form of fact (b), z ≤ fl(z)(1 + u). That form is
  valid for rounding to nearest when the result is at least λ, but M-U does not state it. With the form of M-U as
  written, fl(z) = z(1 + δ), the sufficient condition is G(1 − u)² ≥ 1, which (1 + u)² does not give. For
  G = 1 + 8u both conditions hold: G(1 − u)² = 1 + 6u − 15u² + 8u³ > 1.
- (ii) The facts used by the proof are not in the statement: r ≥ q in every range, and r = q + ULP_MIN exactly
  below λ.
- (iii) The exclusion of +∞·0 deserves its one-line argument (h_{k−1} > 0 always).

## 2 Lemma V

Fix a column z of Z with fl(Bz) finite. Let ā = `abs_up(B)` (entrywise ā_kj ≥ |b_kj|, same stored pattern, Lemma
M (i) and F2) and m = `modulus_up(z)` (m_j ≥ |z_j|, Lemma M (i)). Put T_k := Σ_j ā_kj m_j (exact) ≥ Σ_j |b_kj||z_j|.

**Step 1 (the error of fl(Bz)).** By fact (e), every operation in row k of fl(Bz) has its exact result below θ.
Row k has at most w stored entries. A stored zero gives a product of exactly 0, and adding it is exact (F2), so
row k is a sum of at most w products, in any order, with or without FMA. Lemma U1, with the complex products of F3,
gives

    |fl(Bz)_k − (Bz)_k| ≤ γ̇_w Σ_j |b_kj||z_j| + κ w (1 + γ_{w−1}) u_min ≤ γ̇_w T_k + κ w (1 + γ_w) u_min.

U1 as written gives 4√2 w(1 + γ_{w−1})u_min in modulus for complex data. This is at most 6w(1 + γ_w)u_min, so
κ = 6 covers it.

**Step 2 (the computed t falls short).** t_k = fl(Σ_j ā_kj m_j) is a sum of at most w non-negative products. If t_k
is not finite, the bound is +∞ and there is nothing to prove; otherwise fact (e) applies.
- A product has relative or absolute error (δη = 0), so fl(ā_kj m_j) ≥ ā_kj m_j (1 − u) − u_min.
- Each addition of non-negative operands loses at most a factor 1 − u. With FMA, each fused step satisfies
  s_j ≥ (1 − u)(p_j + s_{j−1}) − u_min.
- A product passes through at most w − 1 additions (fact (e) and F2).

Unrolling gives

    t_k ≥ (1 − u)^w T_k − w u_min,   so   T_k ≤ (t_k + w u_min)/(1 − u)^w.

No factor 1 + γ_{w−1} appears on the additive part.

**Step 3 (the relative part).** ḡ = `gamma_dot_up(w, complex)` ≥ γ̇_w by Lemma G. By Lemma N,
d = `sub_down(1, gamma_dot_up(w, real))` ≤ 1 − γ_w ≤ (1 − u)^w (fact (f)), and d > 0 for w ≤ 2²⁶. By Lemma N in
every range, v_k = `div_up(mul_up(t_k, ḡ), d)` ≥ ḡ t_k/d. Therefore

    γ̇_w T_k ≤ ḡ (t_k + w u_min)/d ≤ v_k + (ḡ w/d) u_min.

**Step 4 (assembly).** Let e := fl(Bz) − Bz. Then |e_k| ≤ v_k + c u_min with c := ḡw/d + κw(1 + γ_w). Since
v ≥ 0, Minkowski's inequality gives

    ‖e‖₂ ≤ ‖v + c u_min 𝟙‖₂ ≤ ‖v‖₂ + √n c u_min.

**Step 5 (evaluation).** The code forms the bound as follows.
- a_0 = `mul_up(κw, add_up(1, gamma_dot_up(w, real)))` ≥ κw(1 + γ_w). κw is exact for w ≤ 2²⁶.
- a = `add_up(div_up(mul_up(ḡ, w), d), a_0)` ≥ c.
- √n̄ = succ(fl(√n)) ≥ √n, since √ is correctly rounded in M-RN.
- `umin_term(mul_up(√n̄, a))` ≥ √n a u_min by Lemma A.
- `norm2_upper(v)` ≥ ‖v‖₂ for finite v in every range (U3), and the final `add_up` is an upper bound.

If any of these values is not finite, F4 for `norm2_upper` makes the result non-finite, and the code returns +∞.
Hence the returned value is +∞ or at least ‖e‖₂. ∎

**Which operations can produce a subnormal result, and how each is covered.**
- The products and sums of fl(Bz): the additive term of U1, inside a.
- The products and sums of t (the shortfall): ḡw/d, inside a.
- The products by the constants (`mul_up(t, ḡ)`, `div_up(·, d)`, `mul_up(ḡ, w)`) and the final sum: Lemma N,
  so no additive count is needed.
- The squares inside `norm2_upper`: the term T_N (U3).
- The scaling inside `umin_term`: Lemma A.
- The moduli: Lemma M, an upper bound in every range.

No operation is left uncovered. The relative part is the constant of Lemma 3 of C-07 (γ̇_w over 1 − γ_w), now
applied to the computed t of upper moduli.

**False, imprecise or unused in the statement and code.**
- (i) `certified_moments` passes `_abs(O)` and `_abs(H)`, not `abs_up(·)`. The proof needs ā ≥ |B| entrywise,
  with the stored pattern of B (F2). Whether `_abs` provides this cannot be confirmed from the excerpts.
- (ii) The code comment "its factor 1 + γ_{w′−1} is inside the margin" describes a factor that Step 2 shows is not
  needed.
- (iii) The clause of F4 "also inside B @ Z" is not used. A non-finite m_j gives v_k = +∞ or nan only for rows
  with a stored entry in column j, and the claim does not need more. That clause is also not guaranteed for dense
  BLAS kernels, some of which skip a zero x_j.
- (iv) The hypothesis "fl(Bz) finite" is exactly what fact (e) needs. "Z with finite entries" is also used, through
  Lemma M.

## 3 Lemma W

Fix z with â(z) finite. Write p = fl(Hz), q = fl(cz) (componentwise), r = fl(p − q) and â = fl(r s). Since s > 0 is
finite, â finite implies r, p and q finite, and fact (e) applies to every operation. The rounding errors are:
- q_k = c z_k + e_q,k with |e_q,k| ≤ u|c||z_k| + κ₁u_min, where κ₁ = 1 for real data and √2 for complex data (one
  real product per real component, F3);
- r = (p − q)(1 + δ′) componentwise, since subtraction has η = 0;
- â = r s(1 + δ″) + η″, with |η″_k| ≤ κ₁u_min;
- p = Hz + e_p, with e_p as in Step 1 of Lemma V.

In modulus |(1 + δ′)(1 + δ″) − 1| ≤ 2u + u² per real component, hence per entry. Therefore

    â_k − s((H − cI)z)_k = s(e_p,k − e_q,k) + s(p_k − q_k)θ_k + η″_k,   |θ_k| ≤ 2u + u²,

with |p_k − q_k| ≤ Σ_j|h_kj||z_j| + |c||z_k| + |e_p,k| + |e_q,k|. Collect the terms as follows.

**Relative part.** The coefficient of Σ_j |h_kj||z_j| is s((1 + γ̇_w)(1 + u)² − 1). The coefficient of |c||z_k| is
s((1 + u)³ − 1).
- Real case: Higham's Lemma 3.3 gives (1 + γ_w)(1 + u)² − 1 ≤ γ_{w+2}. For the shift part, (1 + u)³ − 1 ≤ γ_3,
  which is at most γ_{w+2} for w ≥ 1.
- w = 0: fl(Hz) = 0 exactly, the subtraction is exact, and γ_2 suffices. The same holds for an empty row of any H.
- Complex case: the constants are 2γ_{w+6}. Use (1 + 2a)(1 + b) − 1 ≤ 2((1 + a)(1 + b) − 1).

So the relative part is at most sγ̇_{w+2}T′_k, where T′_k := Σ_j ā_kj m_j + |c| m_k ≥ Σ_j|h_kj||z_j| + |c||z_k|.
This is the constant of Lemma 7 of C-07b.

**Additive part.** The additive terms are at most

    s(1 + u)²(κw(1 + γ_{w−1}) + κ₁)u_min + κ₁u_min ≤ (s(1 + 4u)κ(w + 1)(1 + γ_w) + κ) u_min,

since κ₁ ≤ κ and (1 + u)² ≤ 1 + 4u. The product fl(cz) is the (w + 1)-st term of the count. The final product by
s is the trailing κ.

**Shortfall of t.** The code forms t_k = fl(fl(Σ_j ā_kj m_j) + fl(|c| m_k)). By Step 2 of Lemma V for the first sum,
one more rounded product for |c|m_k, and one addition (η = 0):

    t_k ≥ (1 − u)^{w+1} T′_k − (w + 1) u_min.

The other quantities are:
- ḡ = `mul_up(s, gamma_dot_up(w + 2, complex))` ≥ sγ̇_{w+2};
- d = `sub_down(1, gamma_dot_up(w + 1, real))` ≤ 1 − γ_{w+1} ≤ (1 − u)^{w+1};
- v_k = `div_up(mul_up(t_k, ḡ), d)` ≥ ḡt_k/d.

So sγ̇_{w+2}T′_k ≤ v_k + ḡ(w + 1)u_min/d. The denominator 1 − γ_{w+1} replaces the 1 − γ_{w+4} of Lemma 7. This is
correct because t has at most w + 1 terms.

**Assembly and evaluation.** |â_k − (Az)_k/s·s| ≤ v_k + a u_min, with a ≥ ḡ(w + 1)/d + s(1 + 4u)κ(w + 1)(1 + γ_w)
+ κ. The code evaluates a upward: `mul_up` three times, then `add_up` with κ, then `add_up` with
`div_up(mul_up(ḡ, w + 1), d)`. 1 + 4u is exact. Steps 4 and 5 of Lemma V then finish the proof. ∎

**The scale.** Large s (small H): every s-dependent quantity (ḡ, the shortfall ḡ(w + 1)u_min/d and the additive
s κ(w + 1)u_min) carries the factor s, and each is evaluated upward, so nothing is lost. Subnormal s: ḡ and the
additive parts are subnormal, and Lemma N covers them.

The claim s ≤ 2⁴¹ was checked; it is not used.
- Without padding, fl(hi − lo) ≥ 2⁻⁴⁰ gives R ≥ 2⁻⁴¹(1 − u), and s_c ≤ 1/R. The largest binary64 number not above
  2⁴¹(1 + u) is 2⁴¹, so s_c ≤ 2⁴¹.
- With padding, R ≥ 2⁻⁴⁰(1 − 2⁻¹²), so s_c is smaller still.

Subnormal s_c occurs for lo = −Ω, hi = Ω.

**False, imprecise or unused.**
- (i) The constant γ̇_{w+2} for the shift part needs either w ≥ 1 or the exactness of 0 − fl(cz) (three roundings
  versus two). The statement should say so.
- (ii) "Hermitian not needed" is correct.
- (iii) F3 for c·Z: NumPy multiplies the complex array by c + 0i. This is equal to one rounding per real component,
  because the cross terms are exact zeros for finite z. The statement should say "equivalent to".

## 4 Lemma M1

Let S_k := Σ_i⟨Ox_i, HᵏOx_i⟩ (real, since O and H are Hermitian). The proof has six parts.

**(1) The projector.** By Lemmas 1 and 2 of C-07, |m_k − S_k/g| ≤ (2gs + gη)‖O‖₂²‖H‖₂ᵏ/g. These are statements of
exact arithmetic, so they hold in every range. Hermitian O and H give ‖O‖₂ ≤ ‖O‖_∞ ≤ Ō and ‖H‖₂ ≤ H̄ (Lemma I). By
Lemma P, ‖H‖₂ᵏ ≤ h_k, so the term is at most p Ō² h_k/g with p ≥ 2gs + gη. The code's evaluation is upward:
`add_up(mul_up(2g, s↑), mul_up(g, η↑))`, with s↑ and η↑ from `upper_float` (Lemma C), then `mul_up` three times.

**(2) The stored-vector moments.** Put f_i = ŷ_i − Ox_i with ‖f_i‖ ≤ e_i (Lemma V; fl(Ox_i) is finite, see (6)). Put
ρ_i = ẑ_i^{(k)} − Hᵏŷ_i. With M = Hᵏ,

    ⟨ŷ_i, ẑ_i^{(k)}⟩ − ⟨Ox_i, M Ox_i⟩ = ⟨ŷ_i, ρ_i⟩ + ⟨ŷ_i, M f_i⟩ + ⟨f_i, M ŷ_i⟩ − ⟨f_i, M f_i⟩.

Its modulus is at most h_k(2ȳ_i + e_i)e_i + ȳ_iD_k,i, provided ‖ρ_i‖ ≤ D_k,i. For that bound: ρ_0 = 0, and
ρ_k = Hρ_{k−1} + (ẑ^{(k)} − Hẑ^{(k−1)}), so ‖ρ_k‖ ≤ H̄‖ρ_{k−1}‖ + ε_k,i (Lemma V for H and ẑ^{(k−1)}). The code's
D_k,i = `add_up(mul_up(H̄, D_{k−1,i}), ε_k,i)` is an upper bound in every range by Lemma N.

**(3) The inner products.** By Lemmas U2 and U2b, |Re v_i − Re⟨ŷ_i, ẑ_i^{(k)}⟩| ≤ d_i (for complex data the sum of
the two component errors is at most d_i). Hence |Σ_i Re v_i − S_k| ≤ F_k, the exact value of the formula for F_k.
Every product and sum of F_k is evaluated upward (`mul_up`, `add_up`, `_sum_up`, Lemma N). 2ȳ_i is exact, or +∞.

**(4) Summation and division.** fl(Σ Re v_i) is correctly rounded (U2b (iii)). By fact (b), with fact (c) in the
subnormal range, |fl(ΣRe v_i) − ΣRe v_i| ≤ u|fl(ΣRe v_i)|. This term alone covers the summation, so the term
γ̄_{g+1}Σ_i|Re v_i| of R_k is spare. Then m̂ = fl(fl(Σ)/g).
- If the rounding error is relative, |fl(Σ)/g| ≤ |m̂|/(1 − u), and the error is at most u|m̂|/(1 − u) ≤ 2u|m̂|.
- Otherwise the error is at most u_min ≤ ULP_MIN.

**(5) Assembly.** |m_k − m̂_k| ≤ (P_k + F_k + R_k)/g + 2u|m̂_k| + ULP_MIN ≤ b_k. Each operation of b_k is one step up
(`div_up` by g, `mul_up(2u, |m̂|)` and the `add_up` calls). This holds in every range by Lemma N; in particular the
division by g and the sums in the subnormal range are covered. The ends `sub_down(m̂, b)` and `add_up(m̂, b)` are
outward. ∎

**(6) Finiteness.** Suppose the intervals of m_0, …, m_k are finite.
- Every d_j and v_j is then finite, so by F4 for `exact_dot`, ŷ and ẑ^{(j)} are finite for j ≤ k.
- So fl(Ox_i) and fl(Hẑ^{(j−1)}) are finite, as Lemma V requires.
- ȳ_i is finite (F4 for `norm2_upper`).

The condition on all earlier intervals, not only the k-th, is what this argument uses.

The record field M_norm_upper is `mul_up(mul_up(Ō, Ō), h_k)` ≥ ‖O‖²‖H‖ᵏ by Lemma N and Lemma P. It is not used by
the interval.

**Reliance on up().** In the M1 path, up() is used only in h_k, where it is followed by + ULP_MIN (Lemma P). It
also appears, outside the M1 path:
- in `_gram_defect_bounds`, on quantities of size at least 4ug in the first branch, or about 1 − η > 2⁻⁵³ in the
  second (a tiny X gives eta_upper ≥ 1 and an error is raised);
- in M2 and M3, under INT-01.

**False, imprecise or unused.**
- (i) The term γ̄_{g+1}Σ|Re v_i| is unused (spare).
- (ii) The factor 2u in 2u|m̂| is generous: u/(1 − u) suffices.
- (iii) The `_abs` finding of Lemma V applies here.
- (iv) The hypothesis η < 1 and the statement about eta_upper concern only Lemma 1 and the choice of η. The lower
  bound from the vectors does not affect soundness: it only decides whether the proved eta_upper is used.

## 5 Lemma M5

**(1) The spectral interval in any range.** The Gershgorin interval of `_gershgorin` uses up() on R̄_i =
up(fl(ρ_i/d̃)), where d̃ = fl(1 − fl(γ_w)) ≤ 1, and ρ_i can be subnormal. It is nevertheless valid in every range.
- The row sum ρ_i adds the stored upper moduli (exact products by 1, Lemma I). Additions have η = 0, so
  ρ_i ≥ (1 − u)^{w−1}R_i.
- If ρ_i/d̃ ≥ λ, the quotient and the product by G are normal, and the standard model gives R̄_i ≥ R_i with margin:
  (1 − u)^{w+1}(1 + 8u) exceeds the at most 1 − wu + u of d̃.
- If ρ_i/d̃ < λ, then ρ_i < λ. Every computed partial sum is below λ, so by fact (c) the additions were exact and
  ρ_i = Σ `abs_up`(h_ik) ≥ R_i. By fact (a), fl(ρ_i/d̃) ≥ ρ_i and up(·) ≥ its argument.

So R̄_i ≥ R_i in every range. The ends `sub_down` and `add_up` are outward (Lemma N). Padding moves lo down and hi up
(fact (a)). The check of c and s_c is exact.

The one defect is not one of range. `chebyshev_interval` takes max(glo, float(lower)) and min(ghi, float(upper)),
and float() rounds to nearest. A proved bound given as a Fraction, Decimal or extended float can therefore round
inwards. Counterexample: H = [[1, 2⁻⁵⁵, 0], [2⁻⁵⁵, 1, 0], [0, 0, 3]], with λ_min = 1 − 2⁻⁵⁵, lower =
Fraction(2⁵⁵ − 1, 2⁵⁵) (exactly λ_min, a proved bound) and upper = 3.
- float(lower) = 1.0, so lo = 1.0 (glo < 1) and hi = 3.0.
- There is no padding, c = 2.0 and s_c = 1.0, and the exact check passes.
- But (λ_min − c)s_c = −1 − 2⁻⁵⁵ < −1, so σ(A) ⊄ [−1, 1] and ‖T_j(A)‖₂ > 1 for j ≥ 1. The hypotheses of Lemmas 6
  and 7 fail.

`spectral_bounds_from_certificate` passes binary64 values from `sub_down` and is not affected.

**(2) The projector.** By Lemma 6 of C-07b, |τ_j − (1/g)Σ_i⟨Ox_i, T_j(A)Ox_i⟩| ≤ (2s + η)‖O‖₂². P = (pŌ)Ō is
evaluated upward.

**(3) Local errors.** f_1 = ẑ_1 − Aẑ_0 has ‖f_1‖ ≤ ε_1 (Lemma W). For j ≥ 2, write ẑ_j = fl(2W − ẑ_{j−2}) with
W = â(ẑ_{j−1}).
- 2W is exact (fact (c) below λ, a power-of-two scaling above, and +∞ on overflow).
- The subtraction has η = 0, and by fact (b), or exactness below 2λ, its error is at most u|ẑ_j| per real
  component.
- Hence ‖f_j‖ ≤ 2ε_j + u‖ẑ_j‖ ≤ `add_up`(2ε_j, `mul_up`(ū, ζ_j)), where ū ≥ u/(1 − u) ≥ u (`div_up`,
  `sub_down`).

**(4) Propagation.** e_j := ẑ_j − T_j(A)ŷ satisfies e_0 = 0, e_1 = f_1 and e_j = 2Ae_{j−1} − e_{j−2} + f_j. By
induction with U_{−1} = 0, U_0 = 1 and U_m = 2AU_{m−1} − U_{m−2}, e_j = Σ_{l=1}^{j} U_{j−l}(A)f_l. A is Hermitian
with σ(A) ⊂ [−1, 1], and |U_m| ≤ m + 1 there, so ‖e_j‖ ≤ Σ_l (j − l + 1)δ_l. The computed S_j and E_j bound this
sum (Lemma N; E_j − E_{j−1} = S_j).

**(5) Assembly.** As in M1 (2) to (5), with ‖T_j(A)‖ ≤ 1 in place of h_k: F_j uses (2ȳ + e)e + ȳE_j + d_i. R_j,
the division by g and the outward ends are as in M1. ∎

**(6) Per-j finiteness.** The statement asks only that the j-th interval be finite. This suffices, but only through
a propagation argument that the statement should state or replace by the M1 form.
- A finite d at step j gives a finite ẑ_j (F4).
- A finite ẑ_j = fl(2W − ẑ_{j−2}) needs W and ẑ_{j−2} finite.
- A non-finite component k of ẑ_{j−1} makes W_k non-finite through the elementwise fl(c ẑ_{j−1,k}): it is ±∞
  for c ≠ 0 and 0·∞ = nan for c = 0. This uses only elementwise IEEE operations, not B @ Z.
- Hence all ẑ_l with l ≤ j are finite, and Lemma W applies at every step.

**False, imprecise or unused.**
- (i) The declared-bound conversion (R-12): a gap in the stated hypothesis.
- (ii) "valid in any range" holds, but the proof must give the Gershgorin argument of (1). The guard up() is used
  there on a quantity that can be subnormal, and it is valid only because the small sums are exact.
- (iii) "u would suffice" is correct.

## 6 The remark (what stays)

The scan of X, H and O remains in both entry points.
- A finding makes M1, M2 and M3, respectively M5, INCONCLUSIVE, before any accounting.
- The proofs above do not use the scan, so it can only withhold a statement. The remark's "conservative" is correct.
- The threshold 2⁻⁹⁰⁰ (`UNDERFLOW_THRESHOLD`) is not in the excerpts.

M2 and M3 carry the assumption STANDARD_MODEL (INT-01), and the scan is only a partial check of it. For example,
entries near 1e-170 pass the scan, while O² is subnormal.

Removing the 3.3.0 scan of h_k also removes the INCONCLUSIVE verdicts it forced on M2 and M3. This is harmless:
- M2 and M3 use h_k for no k ≥ 2;
- h_1 < 2⁻⁹⁰⁰ requires H = 0, given an H that passes the scan;
- the cases newly evaluated have M2 and M3 exposures already reachable with K = 1.

The claim "the spectral interval of M5 is valid in any range" holds for the reasons in section 5 (1), apart from the
conversion of declared bounds, which is not a matter of range.

## 7 The adversarial script

`docs/proofs/independent/adversarial_moments_underflow.py` imports certify_ed and checks every claim in exact
rational arithmetic (fractions.Fraction). It compares squares of norms, so no square root is formed.

- Lemma P: 6 000 (and 400 chains h_k) pairs (x, y).
  - The pairs include random pairs and pairs whose products lie at and below 2⁻¹⁰⁷⁴, at u_min (ties), at λ and at
    2λ, and near Ω and θ.
  - Checks: r ≥ xy, and r = +∞ exactly when fl(xy)·G overflows.
  - Violations: 0.
- Lemma V: 402 (73 further cases with a non-finite fl(Bz) or bound, outside the statement) cases.
  - H and O are sparse, 6 × 6 to 9 × 9, real and complex. Scales run from 1 down to 1e-300 (O) and 1e-10 to 1e-160
    (H), with vectors with entries near 1e-300.
  - Check: ‖fl(Bz) − Bz‖₂² ≤ bound², with fl(Bz) the vector `B @ Z` actually returned.
  - Violations: 0.
- Lemma W: 480 cases, with c and s from `chebyshev_interval` and with s large for small H.
  - Check: ‖â(z) − s(H − cI)z‖₂² ≤ bound².
  - Violations: 0.
- Lemma M1: 375 cases, with s = η = 0, so the target is (1/g)Σ_i⟨Ox_i, HᵏOx_i⟩ in Fractions from the binary64
  inputs.
  - Regimes: ‖O‖ near 1e-170; near 5e-159; ‖H‖ near 1e-10 with K = 27 and ‖O‖ from 1e-30 to 1e-100.
  - Cases that the scan makes INCONCLUSIVE are counted as skipped (0), not as violations.
  - Violations: 0.
- Lemma M5: 363 cases, in the same regimes, with ‖O‖ near 5e-160.
  - Target: (1/g)Σ_i⟨Ox_i, T_j((H − c)s)Ox_i⟩ in Fractions.
  - Violations: 0.
- Projector: 738 (375 for M1, 363 for M5) cases with s, η > 0 and tiny ‖O‖.
  - Check: g times the recorded projector term is at least (2gs + gη)Ō²h_k, with Ō and h_k the recorded values.
  - Violations: 0.

Negative controls, each required to fire at least once:
- with `umin_term` monkeypatched to 0, the Lemma V bound falls below the exact error (fired in 40 of 108, all in the
  Lemma W form; with `norm_underflow_term` also set to 0, in 47 of 48 in the Lemma V form cases);
- the 3.3.1 projector evaluation up(p·Ō·Ō·h_k) is below its exact value for a tiny ‖O‖ (120 of 260);
- with `fp.TINY_BOUND` and `umin_term` set to 0, the M1 interval misses an exact moment near 5e-159 (8 of 8).

The final line reports "violations: 0, controls not fired: 0". The script does not check R-12, the
conversion of declared bounds; the example of section 5 (1) is suggested as an added test.

**Run** (paragraph added by the author when filling in the counts). Output in
`docs/proofs/runs/adversarial_moments_underflow.txt`, `--cases 40 --seed 20261208` at commit e8c7519 (24 s) and again at
238c4aa with the same counts. The script also checks Lemma 5 (`chebyshev_interval` holds every exact Gershgorin disc in
any range: 120 cases, and 40 in the M5 records), with 0 violations. The script was patched once for the linter (B009:
`spectral_bounds.abs_up` in place of a `getattr` with a constant name). R-12 is addressed in the code at e8c7519
(`chebyshev_interval` converts declared bounds with `lower_float` and `upper_float`), with the example of section 5 (1)
as a test (`tests/test_moment_bound_stages.py`, `test_declared_spectral_bounds_are_converted_outward`).

## 8 Verdicts

- Lemma P: AGREES-WITH-REMARKS. The proof holds in every range and at overflow for G = 1 + 8u. Remarks R-1 and R-2.
- Lemma V: AGREES-WITH-REMARKS. The additive count covers every operation, including the shortfall of t; the
  relative part is that of Lemma 3. Remarks R-3 to R-6.
- Lemma W: AGREES-WITH-REMARKS. Every s > 0 is covered, and the denominator 1 − γ_{w+1} is right. Remarks R-7 and
  R-8.
- Lemma M1: AGREES-WITH-REMARKS. The division by g and the subnormal sums are covered by Lemma N. Remarks R-9 to
  R-11.
- Lemma M5: GAP. The accounting agrees, but declared bounds are converted to nearest, so the spectral hypothesis can
  fail (R-12). Remarks R-13 and R-14.
- Remark: AGREES-WITH-REMARKS. Remark R-15.

Findings:

- R-1 (P). "Needs G ≥ (1 + u)²" relies on z ≤ fl(z)(1 + u), which M-U does not state. Suggested edit: state that
  form (valid for rounding to nearest at or above λ) or require G(1 − u)² ≥ 1. Both hold for 1 + 8u.
- R-2 (P). Suggested edit: state r ≥ q always, and r = q + ULP_MIN exactly below λ. Give the example x = 5·2⁻¹⁰⁷⁴,
  y = 1/2, where up() alone fails. Give the one-line exclusion of +∞·0.
- R-3 (V, M1). `certified_moments` passes `_abs(O)` and `_abs(H)`, not `abs_up`. Suggested edit: use `abs_up` (as
  spectral_bounds does), or add to F2 that `_abs` returns upper moduli with the stored pattern.
- R-4 (V). The shortfall needs no factor 1 + γ_{w′−1} (Step 2). Suggested edit: correct the code comment.
- R-5 (V, F4). The clause "also inside B @ Z" is unused and not guaranteed for dense BLAS kernels. Suggested edit:
  drop it. F4 for `exact_dot` and `modulus_up` rests on code outside the excerpts.
- R-6 (F1 to F3). The value of `_GUARD`, `abs_up` and `max_nnz_per_row` are outside the excerpts. A complex 3M
  product routine would break F3. Suggested edit: have the script assert `fp._GUARD == 1 + 2**-50`.
- R-7 (W). The shift part has three roundings, so γ̇_{w+2} covers it only for w ≥ 1 or when 0 − fl(cz) is exact.
  Suggested edit: state this.
- R-8 (W). F3 for c·Z is a multiplication by c + 0i, equivalent to one rounding per real component. The bound
  s ≤ 2⁴¹ holds (section 3) and is unused. Suggested edit: say "equivalent to" in F3 and mark the bound on s as
  not used.
- R-9 (M1, M5). The term γ̄_{g+1}Σ|Re v_i| is spare, since u|fl(Σ)| bounds a correctly rounded sum in every range.
  Suggested edit: say so. The 2u of 2u|m̂| could be u/(1 − u).
- R-10 (M1). The condition on all intervals m_0..m_k is what the finiteness argument uses (section 4 (6)). Suggested
  edit: keep it.
- R-11 (M1, M5). M_norm_upper and the 3.3.1 projector form are not used by the interval. Suggested edit: say so.
- R-12 (M5, GAP). float(lower) and float(upper) round to nearest; counterexample in section 5 (1). Suggested edit:
  convert upper with `upper_float` and lower with −`upper_float`(−lower), or restate the hypothesis on the binary64
  values. Add a test.
- R-13 (M5). "Valid in any range" needs the Gershgorin argument of section 5 (1): up() is applied to a value that
  can be subnormal, which is valid because sums below λ are exact. Suggested edit: put this argument in the proof.
- R-14 (M5). The per-j finiteness needs the propagation argument of section 5 (6). Suggested edit: state it, or use
  the M1 form "the intervals of τ_0..τ_j".
- R-15 (Remark). Removing the h_k scan also lifts the INCONCLUSIVE verdicts of M2 and M3 in the cases where it
  fired; this is harmless (section 6). UNDERFLOW_THRESHOLD is outside the excerpts. Suggested edit: say so.

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived Lemma P, V, W (coefficients gamma_{w+2}, 1 - gamma_{w+1}, w = 0 separately), M1 and M5. The margin of V4 is positive up to w = 2^26 (about half of it is used in real arithmetic). Document unchanged, code changed in comments and printed text only; no new test. No findings.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES |
| ab7d1d7 | AGREES |

The reading at ab7d1d7 compared the text word by word with the content read before; only labels and sentences about closed open items differ.
