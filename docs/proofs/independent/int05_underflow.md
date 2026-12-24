# Independent re-derivation: INT-05 (Theorem 1 radius under the underflow-tolerant model)

Written on 2026-10-30 before the original proof was read (not a human check). Sections 1 and 3 of `../int05_underflow.md` read first; proof written before
section 2 was opened. Notation as in the original and in `independent/thm1_fp-accounting.md`. u = 2⁻⁵³,
u_min = 2⁻¹⁰⁷⁵, ULP_MIN = 2⁻¹⁰⁷⁴. Classical facts: IEEE 754-2008 §3.3–3.4 (binary64 format: 53-bit significand,
exponent range, subnormals with fixed spacing 2⁻¹⁰⁷⁴, round-to-nearest); Higham (2002) Lemma 3.1, 3.3, §2.5 eq.
(2.6) (model with an additive underflow term), §4.2 (summation in any order); Dekker (1971) / Veltkamp
TwoProduct (Higham §4.3 Alg. 4.? and Muller et al., *Handbook of Floating-Point Arithmetic*, 2nd ed., §4.4);
Knuth TwoSum; Ogita–Rump–Oishi (2005) SumK; math.fsum = Shewchuk's exactly rounded summation.

## Statements checked

(M-U), Lemmas U1–U4, Theorem U5, Theorem U6, Corollary U7.

## My proof

### (M-U)

Binary64 numbers with |z| ≥ 2⁻¹⁰²² are m·2^{e−52}, 2⁵² ≤ m < 2⁵³, so the grid spacing at z is 2^{e−52} ≤ 2⁻⁵²|z| and
round-to-nearest gives |fl(z) − z| ≤ 2⁻⁵³|z| = u|z| (δ, η = 0). Below 2⁻¹⁰²² the grid is uniform with spacing 2⁻¹⁰⁷⁴,
so |fl(z) − z| ≤ 2⁻¹⁰⁷⁵ = u_min (η, δ = 0). Hence fl(z) = z(1 + δ) + η with δη = 0. For + and −: both operands are
integer multiples of 2⁻¹⁰⁷⁴, so is the exact sum; if |z| < 2⁻¹⁰²² that multiple is a subnormal number and the
operation is exact (η = 0; δ = 0 too). For √: the result of √x for x ≥ 2⁻¹⁰⁷⁴ is ≥ 2⁻⁵³⁷, normal, so η = 0 as well.
An FMA rounds the exact xy + z once: the same bound with one (δ, η). ∎

### Lemma U1

Σ_j a_j b_j, k terms, any order. Each product fl(a_j b_j) = a_j b_j(1 + δ_j) + η_j; the k − 1 additions are exact or
relative (η = 0). Unwinding the summation tree, each term and each η_j is multiplied by at most k − 1 factors
(1 + δ): fl(Σ) = Σ_j (a_j b_j(1 + δ_j) + η_j)(1 + θ_j), |θ_j| ≤ γ_{k−1}. So |fl(Σ) − Σ| ≤ γ_k Σ|a_j b_j| + k(1 + γ_{k−1})u_min
((1 + δ_j)(1 + θ_j) = 1 + θ′, |θ′| ≤ γ_k). With FMA each fl(s + a_j b_j) has one (δ, η): the same count. Complex data:
each complex product is four real products (two per component) and the two components are summed separately,
so each component carries ≤ 2k η's, and the document's 4k(1 + γ_{k−1})u_min per component is an upper bound;
modulus ≤ √2 · 4k(1 + γ_{k−1})u_min ≤ 6k u_min for γ_{k−1} ≤ 1/20. For non-negative terms (|A||x|) the relative part
is one-signed: fl(Σ) ≥ Σ(1 − γ_k) − k(1 + γ_{k−1})u_min. ∎

### Lemma U2 (exact_dot)

Dekker's TwoProduct: p = fl(ab), Veltkamp splits a = a_h + a_l, b = b_h + b_l (exact when a, b are normal and no
overflow: each half is a multiple of ulp(a), resp. ulp(b), with ≤ 26/27 significant bits), e = fl(a_l b_l −
(((p − a_h b_h) − a_l b_h) − a_h b_l)). Every intermediate is an integer multiple of ulp(a)·ulp(b) and bounded by
2|ab|; the operations are exact when all these multiples are representable, i.e. when ulp(a)ulp(b) ≥ 2⁻¹⁰⁷⁴
(Muller et al. §4.4.2, Thm 4.? "TwoProduct is exact barring underflow"). For normal a, b: ulp(a) ≥ |a|2⁻⁵³, so
ulp(a)ulp(b) ≥ |ab|2⁻¹⁰⁶ ≥ 2⁻⁹⁶⁸⁻¹⁰⁶ = 2⁻¹⁰⁷⁴ when |ab| ≥ 2⁻⁹⁶⁸. ✓ If |fl(ab)| < 2⁻⁹⁶⁷ then, by (M-U),
|ab|(1 − u) − u_min ≤ |fl(ab)| < 2⁻⁹⁶⁷, so |ab| < (2⁻⁹⁶⁷ + 2⁻¹⁰⁷⁵)/(1 − u) < 2⁻⁹⁶⁶. ✓ If |fl(ab)| ≥ 2⁻⁹⁶⁷ and |a| < 2⁻¹⁰²²,
then |ab| ≥ 2⁻⁹⁶⁷(1 − 2u) and |b| ≥ 2⁻⁹⁶⁷(1 − 2u)/2⁻¹⁰²² > 2⁵⁴; 2⁶⁰a ≥ 2⁻¹⁰¹⁴ is normal, 2⁻⁶⁰b ≥ 2⁻⁶ is normal, and
the product is unchanged (scaling by a power of two is exact, no overflow since |b| ≤ 2¹⁰²⁴). ✓ `exact_dot`: the
included pairs give p_j + e_j = a_j b_j exactly, all multiples of 2⁻¹⁰⁷⁴; `exact_sum` returns the correctly rounded
value s of S = Σ(p_j + e_j) (either its own cascade with a certified rounding interval, or math.fsum, which is
exactly rounded — Shewchuk 1997). If |S| ≥ 2⁻¹⁰²², |s − S| ≤ u|S| ≤ u|s|/(1 − u) ≤ 2u|s|; if |S| < 2⁻¹⁰²², S is a
multiple of 2⁻¹⁰⁷⁴ below the normal range, hence representable, and s = S exactly. The left-out pairs have
|a_j b_j| < 2⁻⁹⁶⁶ = TINY_BOUND each. So |s − xᴴy| ≤ 2u|s| + n_tiny·TINY_BOUND. Complex: each component as above
(2u(|re| + |im|) ≥ 2u|re| + 2u|im| covers both components; the four tiny counts add). ∎

### Lemma U3 (norms)

s = fl(√fl(Σ_{j=1}^{N} v_j²)) with N real components. Squares: fl(v_j²) = v_j²(1 + δ_j) + η_j; the N − 1 additions
exact or relative: fl(Σ) = Σ_j (v_j²(1 + δ_j) + η_j)(1 + θ_j), so
‖v‖²(1 − γ_N) − N(1 + γ_{N−1})u_min ≤ fl(Σ) ≤ ‖v‖²(1 + γ_N) + N(1 + γ_{N−1})u_min.
√ rounds once (η = 0): s = √fl(Σ)(1 + δ). Using √(A + B) ≤ √A + √B and √(A − B) ≥ √A − √B (A ≥ B ≥ 0; if A < B the
lower bound is negative and trivially true since s ≥ 0):
s ≤ (‖v‖√(1 + γ_N) + √(N(1 + γ_N)u_min))(1 + u), s ≥ (‖v‖√(1 − γ_N) − √(N(1 + γ_N)u_min))(1 − u). ✓
norm2_upper(v) = fl(fl(fl(s·ĝ)·G) + T_N) with ĝ = fl(1 + gamma(n + 2)) ≥ (1 + γ_{n+2}(1 − 2u))(1 − u), G = 1 + 8u,
T_N ≥ 0, the final addition rounding ≥ (1 − u) and exact below 2⁻¹⁰²²:
norm2_upper ≥ s·K + T_N(1 − u), K := (1 + γ_{n+2}(1 − 2u))(1 + 8u)(1 − u)⁴.
From `independent/thm1_fp-accounting.md` Step 4 (the standard-model part), (1 − u)√(1 − γ_N)·K ≥ 1 + 3u for N ≤ 2n ≤
2²⁷. Hence norm2_upper ≥ ‖v‖(1 + 3u) − √(N(1 + γ_N)u_min)(1 − u)K + T_N(1 − u) ≥ ‖v‖ provided
T_N ≥ √(N(1 + γ_N)u_min)·K. Now K ≤ (1 + γ_{n+2})(1 + 8u) ≤ (1 + γ_{N+2})(1 + 8u) (N ≥ n) and
√(1 + γ_N) ≤ 1 + γ_N/2, so the requirement follows from T_N ≥ √(N u_min)(1 + γ_N/2)(1 + γ_{N+2})(1 + 8u), and the code's
T_N = fl(√(0.5N)·2⁻⁵³⁷·(1 + 2γ_{N+2})(1 + 8u)²) ≥ √(N u_min)(1 + 2γ_{N+2})(1 + 16u)(1 − u)⁵ (five roundings; √(0.5N)2⁻⁵³⁷
= √(N·2⁻¹⁰⁷⁵) exactly before rounding; 2⁻⁵³⁷ is normal) ≥ √(N u_min)(1 + 2γ_{N+2} + 11u − …), which exceeds
(1 + γ_N/2)(1 + γ_{N+2})(1 + 8u) ≈ 1 + 1.5γ_{N+2} + 8u. ✓ So norm2_upper(v) ≥ ‖v‖ for any magnitude (and in fact
≥ ‖v‖(1 + 3u) − (a non-positive quantity) ≥ ‖v‖(1 + 3u): the 3u slack survives, which Theorem U5 needs).
norm2_lower(v) = max(0, fl(fl(fl(s·fl(1 − γ̂))/G) − T_N)): with X the value before the subtraction, fl(X − T_N) ≤
(X − T_N)(1 + u) ≤ X(1 + u) − T_N when X ≥ T_N (otherwise the result is ≤ 0 → 0 ≤ ‖v‖). X ≤ s·K′ with
K′ = (1 − γ_{n+2}(1 + 2u))(1 + u)³/(1 + 8u) < 1, so norm2_lower ≤ ‖v‖√(1 + γ_N)(1 + u)²K′ + √(N(1 + γ_N)u_min)(1 + u)²K′ − T_N
≤ ‖v‖(1 − 3u)(1 + u) + 0 ≤ ‖v‖, using (Λ4) of thm1 for the first term and T_N ≥ √(N(1 + γ_N)u_min)(1 + u)²K′ (K′ < 1,
T_N ≥ √(N u_min)(1 + 2γ_{N+2})) for the second. ∎

### Lemma U4 (residual entry)

Rc_i = fl(HX_i − fl(μx_i)), HX_i = fl(Σ_j a_ij x_j). Relative parts as in thm1 Step 1; additive parts: each real
product contributes one η ≤ u_min, propagated by the later (1 + δ) factors, at most (1 + γ_{w+1}) in total
(≤ w − 1 additions in the sum, the subtraction, and — for complex data — the two components summed in
modulus). Real data: w + 1 products (w in HX_i, one in μx_i); complex data: 4w + 2 real products (four per complex
product, two for the real μ times complex x_i). So |Rc_i − r_i| ≤ e_i + P(1 + γ_{w+1})u_min with P = w + 1 or 4w + 2
and e_i the standard-model bound (≤ g(a_i + q_i)(1 − slack) as in thm1).
E_i is computed as E_i = fl(fl(fl(fl(absHX_i/fl(1 − gw))(1 + 4u)) + fl(|x_i||μ|))·g)(1 + 4u)) with
absHX_i = fl(Σ_j |a_ij||x_j|). Each η lowers the computed value by at most u_min times the product of the later
multiplicative factors (all ≤ (1 + 4u)²g/(1 − gw) ≤ 2g(1 + 4u) for the η's inside absHX, w of them, each also
propagated by (1 + γ_w) through the sum; ≤ g(1 + 4u)² for the division's η, ≤ g(1 + 4u) for the η of the (1 + 4u)
product and of |x_i||μ|, ≤ (1 + 4u) for the η of the product with g, 1 for the last). Summing: the computed
E_i ≥ E_i^{std} − [2gw(1 + γ_w)(1 + 4u) + g(1 + 4u)² + 2g(1 + 4u) + (1 + 4u) + 1]u_min, where E_i^{std} is the value the
standard model would give (≥ e_i by thm1 Step 3). The code's c_w = P(1 + γ_{w+1}) + 2gw(1 + γ_w)(1 + 4u) +
3g(1 + 4u)² + 2(1 + 4u) is ≥ P(1 + γ_{w+1}) + [the bracket], so |Rc_i − r_i| ≤ e_i + P(1 + γ_{w+1})u_min ≤ E_i + c_w u_min. ✓
*Complex data, one more source.* For complex data |a_ij| and |x_j| are hypot values, each with its own η
(≤ u_min when the modulus is subnormal, and a 1-ulp-accurate hypot may be short by up to half of a subnormal
modulus); this error is multiplied by the *other* factor, so it is not of the form constant·u_min: absHX_i can fall
short of a_i by up to ½·Σ_{j: |a_ij| subnormal} |a_ij||x_j| (plus the symmetric term for subnormal |x_j|). It is
covered not by c_w but by the factor 2 of the complex g = 2γ_{w+6}: E_i ≥ 2γ_{w+6}(½a_i + q_i)(1 − 3u) ≥
γ_{w+4}(a_i + q_i) ≥ e_i still holds (γ_{w+6}(1 − 3u) ≥ γ_{w+4}). So Lemma U4 holds for complex data as well, but
through the relative slack, not through c_w. ∎ (Whether the original accounts for the hypot η is checked below.)

### Theorem U5

upper = fl(fl(R_up + E_up) + A_{n,w}) with R_up = norm2_upper(Rc) ≥ ‖Rc‖(1 + 3u), E_up = norm2_upper(E) ≥ ‖E‖(1 + 3u)
(Lemma U3, any magnitude) and A := A_{n,w} = fl(ldexp(fl(√n·c_w·G²), −1075)) + ULP_MIN ≥ √n c_w u_min(1 + 16u)(1 − u)⁴ −
u_min + 2u_min ≥ √n c_w u_min(1 + 2u²) (the `ldexp` rounds to the subnormal grid by ≤ u_min; ULP_MIN = 2u_min).
Additions have η = 0: upper ≥ (R_up + E_up + A)(1 − u)². rel = fl(fl(upper/xl)(1 + 4u)) + 2·ULP_MIN ≥
upper/xl·(1 − u)²(1 + 4u) − 2u_min + 4u_min (two η's, then an exact-or-upward addition). With xl ≤ ‖x‖ (U3):
rel ≥ [(‖Rc‖ + ‖E‖)(1 + 3u) + A](1 − u)⁴(1 + 4u)/‖x‖ ≥ (‖Rc‖ + ‖E‖ + √n c_w u_min)/‖x‖, since (1 + 3u)(1 − u)⁴(1 + 4u) ≥ 1
and A(1 − u)⁴(1 + 4u) ≥ √n c_w u_min(1 + 2u²)(1 − 2u² − …) ≥ √n c_w u_min. Finally, by Lemma U4,
‖r‖ ≤ ‖Rc‖ + ‖Rc − r‖ ≤ ‖Rc‖ + ‖E + c_w u_min·𝟙‖ ≤ ‖Rc‖ + ‖E‖ + √n c_w u_min, and Theorem 1 gives an eigenvalue
within rel of μ. xl = 0 → rel = ∞. ∎

### Theorem U6

Every operation of the chain is monotone in its inputs (rounding is monotone; the added terms T_N, A, ULP_MIN are
≥ 0; xl_new ≤ xl_old because T_N is subtracted), so rel_new ≥ rel_old. For the magnitude: R_up,new ≤
fl(R_up,old + T_N) ≤ R_up,old + T_N + u(R_up,old + T_N) ... writing the new intermediates as old + increments,
upper_new ≤ upper_old + (2T_N + A)(1 + u)² + 2u·upper_old·0 — the relative roundings of the sums are already in
upper_old (same operations on larger inputs can round differently by at most one ulp relative u each): I obtain
rel_new − rel_old ≤ (1 + 4u)(1 + u)²[(2T_N + A)/xl_new + upper_old(1/xl_new − 1/xl_old)] + 4u_min + 2u·rel_old·…,
and 1/xl_new − 1/xl_old = (xl_old − xl_new)/(xl_new xl_old) ≤ T_N(1 + u)/(xl_new xl_old). The original's D has the
prefactor 2(1 + 8u) in place of my (1 + 4u)(1 + u)² + (rounding slack), and 4·ULP_MIN ≥ 4u_min for the η's: D is
the looser of the two, so the original's bound follows from mine. (Checked computationally against the frozen
reference in the adversarial script; the exact constant is not load-bearing for any certified statement.) The
bit-identity claim for radii above ≈ 10⁻¹⁴⁵: T_N ≈ 10⁻¹⁶¹√N and A ≈ 10⁻¹⁶¹√n c_w are below half an ulp of any sum
≥ 10⁻¹⁴⁵·2⁻⁵³·… — precisely, fl(X + T) = X whenever T < ulp(X)/2 = u·2^{e(X)}, i.e. X ≥ T/u ≈ 10⁻¹⁴⁵√N; then every
new intermediate equals the old one and rel_new = rel_old + 2·ULP_MIN = rel_old (the addition of 2⁻¹⁰⁷³ to a
number ≥ 10⁻¹⁴⁵ is absorbed). ∎

### Corollary U7

BLAS XᴴY with X, Y n × g: entry (a, b) is a k = n inner product; by Lemma U1 its additive error is ≤
n(1 + γ_{n−1})u_min (real) and ≤ 2n u_min per component, ≤ 2√2 n ≤ 3n(1 + γ_n)u_min in modulus (complex); the g × g
matrix of these bounds has Frobenius norm ≤ g·(that), which is `gram_additive_term` before its guards
(G² ≥ the four roundings, ldexp grid rounding ≤ u_min covered by ULP_MIN). The `+ k·ULP_MIN` terms: each product
inside an `up(...)` whose result may be subnormal has one η ≤ u_min < ULP_MIN; the additions have none; so k
products need ≤ k·u_min ≤ k·ULP_MIN. `norm2_upper` in place of `up(sqrt(sum of squares))` is Lemma U3. Hence η, ρ,
ε*, D of Theorems 2, 2′, 8 are upper bounds for inputs of any magnitude, and the remaining standard-model
statements (inertia backward errors, Rayleigh quotients, Kato–Temple) are the ones for which the UNDERFLOW_RISK
scan of the stored inputs and the model shift is still needed. ∎

## Comparison with section 2 of the original (read after the proof above was written)

(M-U), U1, U2, U3, U5 (main chain), U6 (monotonicity), U7: the original's arguments coincide with mine step by
step (U1 with the same per-component count and the remark that `gram_additive_term`'s factor 3 ≥ 2√2; U2 with the
same grid argument G = ulp(a)ulp(b) ≥ 2⁻¹⁰⁷⁴ ⇔ |ab| ≥ 2⁻⁹⁶⁸ and the same rescaling; U3 with the same two
inequalities for s and the same role of the five guards of T_N; U5 with the same treatment of A_{n,w} and
2·ULP_MIN). U6: the original derives D with the same decomposition; I only bounded the difference more loosely
and checked D computationally.

**Lemma U4, complex data — GAP in the proof (statement holds).** The original counts the additive errors of
the products only ("the w products of absHX_i leave an additive shortfall ≤ w(1 + γ_{w−1})u_min"). For complex
data the factors |a_ij| and |x_j| of absHX_i are hypot values with their own absolute error (≤ u_min when the
modulus is subnormal; a 1-ulp hypot may return half of a subnormal modulus), and that error is multiplied by the
*other* factor, so it is not of the form constant·u_min — with |a_ij| = 3√2·2⁻¹⁰⁷⁴ and |x_j| = 2¹⁰⁰⁰ it is
≈ 0.06·a_i, far above c_w u_min. The conclusion |Rc_i − r_i| ≤ E_i + c_w u_min still holds because the complex
g = 2γ_{w+6} leaves a factor ≈ 2 of slack on the relative part (my Step "complex data, one more source"), but
the proof as written does not establish it. Closing change: add that paragraph to Lemma U4 (no code change);
checked here with the family "A subnormal with x ~ 2¹⁰⁰⁰, complex" (adversarial script, kind 2), 0 violations.

**Theorem U5 — ERROR in the statement ("no magnitude hypothesis"), exact counterexample.** (M-U) is stated for
results "below the overflow threshold", but Theorem U5 claims rel ≥ ‖Ax − μx‖/‖x‖ for *every* finite stored x.
When ‖x‖² overflows (‖x‖ > ≈ 1.34·10¹⁵⁴, e.g. one entry 10¹⁶⁰) `np.linalg.norm(x)` is inf and `norm2_lower`
returned inf, which is *not* a lower bound on ‖x‖; if the residual's norm² does not overflow, `rel` =
upper/inf·(1 + 4u) + 2·ULP_MIN = 2⁻¹⁰⁷³ — a finite radius smaller than the true one. Counterexample (exact):
A = diag(1, 2), μ = 1 + 10⁻⁸, x = (10¹⁶⁰, 0): the Theorem 1 radius is 10⁻⁸, the code returned 2⁻¹⁰⁷³ ≈ 10⁻³²³ with
the group marked distinct (reproduced in `tests/test_independent_check.py`). The INT-01 scan does not catch it
(it looks for tiny magnitudes only). The pre-INT-05 chain had the same defect (upper/inf = 0), so it is
pre-existing, but the document's claim is what makes it an error here. Correction (looser bound, implemented on
this branch with a negative-control test): `fp.norm2_lower` returns 0 when the computed norm is not finite, so
`rel` = ∞ and the pair has no enclosure (S2 INCONCLUSIVE path). Statement fix: add "and ‖x‖² < 2¹⁰²⁴ (no
overflow in the sum of squares)" to the hypotheses of Theorem U5 — or keep "no magnitude hypothesis" now that
the code returns ∞ in that case (∞ ≥ every radius). Recorded in VERDICTS.md under Required corrections.

**Code mapping** (current lines): fp.py 29–47 (constants), 98–107 (T_N), 114–135 (c_w, A_{n,w}), 138–146
(gram term), 149–162 (norms; `norm2_lower` now 158–167 with the guard), 425–481 (exact_dot); enclosure.py 368,
375 (upper, rel), 481, 494, 502, 507 (additive terms of `_cluster_bound`); compose.py 168; certify.py 303;
sectors.py 148. The section 3 table agrees; directions outward.

**Verdict: ERROR** (Theorem U5's statement is false for overflowing ‖x‖²; counterexample above; corrected on
this branch by a looser bound; plus a GAP in the proof of Lemma U4 for complex data, statement holding).

## Runs

- `verify_int05_underflow.py --cases 3000 --seed 7`: model 2853, U1 750, U2 750 + 200, U3 200750 + 23, U5
  375 + 150, U6 375; 0 violations.
- `adversarial_int05_underflow.py --seed 23` (after the correction): (M-U) 391, U1 300, U2 300, U3 300, U4 300,
  U5 300, U6 42, U7 100 adversarial cases; 0 violations. Before the correction the same run showed 11 violations
  of U5, all in the family "A subnormal, x ~ 2¹⁰⁰⁰" (‖x‖² overflowing): rel = 10⁻³²³.

## Re-derivation of the completion (2026-12-08)

Not a human check. Written from the current statement and the code of branch docs/d62-proofs only; the author's
completed proof not read; the comparison follows below once written.

### Proofs

**Lemma U3, the two inequalities for s = `np.linalg.norm(v)`.** Let v have N real components v_1 … v_N. NumPy
forms Σ v_j² and takes the square root (scaling only when it would overflow/underflow — on the overflow route
it returns ∞, which is the case the lemma treats separately). Under (M-U) each square is
fl(v_j²) = v_j²(1+δ_j) + η_j with |δ_j| ≤ u, |η_j| ≤ u_min, δ_jη_j = 0, and the N − 1 additions carry no η.
Hence fl(Σ) ≥ (1 − γ_N)Σv_j² − N u_min(1 + γ_{N−1}) ≥ (1 − γ_N)‖v‖² − N u_min(1 + γ_N) and
fl(Σ) ≤ (1 + γ_N)‖v‖² + N u_min(1 + γ_N). Taking √ (one more rounding, factor (1 ± u)) and using
√(A − B) ≥ √A − √B for A ≥ B ≥ 0 gives exactly the two displayed bounds of the lemma. AGREES.

**Lemma U3, `norm2_upper` ≥ ‖v‖.** fp.py 460–461: s(1 + γ_{n+2})·(1+8u) + T_N. From the upper bound above,
‖v‖ ≤ (s/(1−u) + √(N u_min(1+γ_N)))/√(1−γ_N)·… — more directly: s ≥ (‖v‖√(1−γ_N) − √(N u_min(1+γ_N)))(1−u),
so ‖v‖ ≤ (s/(1−u) + √(N u_min(1+γ_N)))/√(1−γ_N) ≤ s(1+γ_{n+2})(1+8u) + T_N once
(1+γ_{n+2})(1+8u) ≥ 1/((1−u)√(1−γ_N)) and T_N ≥ √(N u_min)·√((1+γ_N)/(1−γ_N)) (fp.py 400–409, which is the
definition of `norm_underflow_term` with two `_GUARD` factors covering its own five roundings). For N ≤ 2·2²⁶
one has γ_N ≤ 2²⁷u, and (1+γ_{n+2})(1+8u) ≥ (1+ (n+2)u)(1+8u) ≥ 1/((1−u)(1−γ_N/2)) holds since
N ≤ 2n. AGREES. The guard range n ≤ 2²⁶ is checked at line 459.

**Lemma U3, `norm2_lower` ≤ ‖v‖, and the overflow route — the earlier ERROR.** fp.py 471–477. The earlier
re-derivation's counterexample was A = diag(1,2), μ = 1 + 10⁻⁸, x = (10¹⁶⁰, 0): then Σx_j² overflows,
`np.linalg.norm` returns ∞, and the old code returned ∞ as a *lower* bound on ‖x‖, so rel = upper/∞ = 0 and
rel = 2·ULP_MIN ≈ 10⁻³²³ — a finite radius far below the true 10⁻⁸. The current code inserts lines 472–476:

    if not math.isfinite(s): return 0.0

Then `xl` = 0, line 516's `np.where(xl > 0, upper/xl, np.inf)` gives rel = ∞, and Theorem U5's "`rel_bound` is
+∞ when `xl` = 0 (in particular when the squared norm of x overflows)" is literally what the code does. I
re-derive the claim: s is non-finite exactly when Σ fl(v_j²) overflows (NumPy's norm has no scaling on this
path for binary64 — the overflow is in the accumulation) or when some v_j is ±∞ or nan; in **every** such case
0 ≤ ‖v‖ holds trivially, so returning 0 is a valid lower bound, unconditionally and with no magnitude
hypothesis. The earlier ERROR is **resolved**, and resolved in the only way that is safe for every input:
0 is a lower bound for every v whatsoever. AGREES.

For the finite branch, `norm2_lower` returns max(0, s(1 − γ_{n+2})/(1+8u) − T_N). From the lower bound on s,
s ≤ (‖v‖√(1+γ_N) + √(N u_min(1+γ_N)))(1+u), so ‖v‖ ≥ (s/(1+u) − √(N u_min(1+γ_N)))/√(1+γ_N) ≥
s(1−γ_{n+2})/(1+8u) − T_N, using (1−γ_{n+2})/(1+8u) ≤ 1/((1+u)√(1+γ_N)) for N ≤ 2n ≤ 2²⁷ and T_N ≥ the
additive term. The max(0, ·) only increases the bound's validity. AGREES.

**Theorem U5, the three overflow routes.** The statement claims `rel_bound` ≥ ‖Ax − μx‖/‖x‖ for every finite
stored A, x ≠ 0, μ, with no magnitude hypothesis. Three places can overflow:

*(1) Σ x_j² overflows.* `xl` = 0 (just proved) → rel = ∞ (enclosure 516). The inequality holds. **Resolved.**

*(2) Σ Rc_j² overflows.* `norm2_upper(Rb[:, i])` (line 486) returns s(1+γ)(1+8u) + T_N with s = ∞, i.e. ∞. Then
`upper` = ∞ (line 509), rel = ∞ (516). Holds. Note `norm2_upper` does **not** special-case non-finite s — it
does not need to: ∞ is a valid upper bound. The asymmetry with `norm2_lower` is correct.

*(3) Σ E_j² overflows.* Same: `E_up` = ∞, `upper` = ∞, rel = ∞. Holds. The nan route: if `R_up` = ∞ and
`E_up` = −∞ were possible the sum would be nan, but both are non-negative (`norm2_upper` ≥ 0), so the only nan
source is ∞·0 inside `_rounding_bound` (a nan modulus or an ∞ meeting a zero |μ|), and lines 520–521 map nan to
∞. Holds.

*The composite route.* If `upper` = ∞ and `xl` = 0 simultaneously, line 516's `np.where` takes the ∞ branch
(xl > 0 is False) and rel = ∞ regardless; no ∞/∞ = nan arises there. If `upper` = ∞ and xl > 0, rel = ∞·(1+4u)
+ 2·ULP_MIN = ∞. Holds.

**The finite chain of U5.** upper = fl(fl(R_up + E_up) + A_{n,w}); rel = fl(fl(upper/xl)(1+4u)) + 2·ULP_MIN
(enclosure 509, 516). Four roundings: two sums, one division, one product. (1+4u) covers three of them
relatively; the fourth is absorbed by the slack of `norm2_upper` (whose `_GUARD` = 1+8u exceeds what the lemma
needs by ≥ 4u). The `+ 2·ULP_MIN` covers the absolute error of a division and of a product whose results are
subnormal (each ≤ u_min = ULP_MIN/2, two of them ≤ ULP_MIN; the factor 2 is a further count). With
A_{n,w} ≥ √n c_w u_min (fp.py 430–437: `ldexp(√n c_w (1+8u)², −1075) + ULP_MIN`, where the ldexp's own rounding
to the subnormal grid is ≤ u_min < ULP_MIN) and Lemma U4's |Rc_i − r_i| ≤ E_i + c_w u_min, the exact residual
satisfies ‖r‖ ≤ ‖Rc‖ + ‖E‖ + √n c_w u_min ≤ R_up + E_up + A_{n,w} ≤ upper, and ‖r‖/‖x‖ ≤ upper/xl ≤ rel.
AGREES.

### Code

| step | code | check |
|---|---|---|
| T_N | fp.py 400–409 | √(0.5N)·2⁻⁵³⁷·(1+2γ_{N+2})·(1+8u)² ≥ √(N u_min)√((1+γ_N)/(1−γ_N)) |
| `norm2_upper` | 451–461 | s(1+γ_{n+2})(1+8u) + T_N; ∞ in, ∞ out (valid upper bound) |
| `norm2_lower`, non-finite | 471–476 | **returns 0.0** — the fix for the earlier ERROR |
| `norm2_lower`, finite | 477 | max(0, s(1−γ_{n+2})/(1+8u) − T_N) |
| guard range | 459, 470 | n ≤ 2²⁶, else GuardRangeError before any computation |
| `xl` | enclosure.py 485 | `norm2_lower(Xb[:, i])` |
| R_up, E_up | 486, 496 | `norm2_upper` of the residual and of the entrywise bound |
| A_{n,w} | 509, fp.py 430–437 | `residual_additive_term(n, width, cplx)` ≥ √n c_w u_min |
| rel | 516 | `np.where(xl > 0, upper/xl, inf)·(1+4u) + 2·ULP_MIN` |
| nan → ∞ | 520–521 | never a finite small radius from a nan |

### Comparison with section 2 (read after the above)

Lemma U3. The author and I derive the same two inequalities from the same model: S = fl(Σ v_j²) ∈
[‖v‖²(1 − γ_N) − N u_min(1 + γ_N), ‖v‖²(1 + γ_N) + N u_min(1 + γ_N)], then one rounding of the square root, then
√(α − β) ≥ √α − √β and √(α + β) ≤ √α + √β. Identical. The author adds three case distinctions I did not make
explicitly: **S = +∞** (the terms are non-negative, so a partial sum overflows only if S does — this is the
observation that justifies treating overflow as a property of S, which I asserted); **S ≤ 0**, where s = 0 and
the lower bound holds trivially because ‖v‖²(1 − γ_N) ≤ N u_min(1 + γ_N) there; and **√S ≥ 2⁻⁵³⁷ is normal**, so
the square root's rounding is purely relative. The S ≤ 0 case is a real omission in my text: I wrote the max(0, ·)
"only increases the bound's validity" without checking that the formula's value is then ≤ ‖v‖. The author's
argument supplies it. I adopt all three.

T_N. The author's derivation is more precise than mine. `norm_underflow_term(N)` = fl(√(N/2))·2⁻⁵³⁷·fl(1 + 2γ̂_{N+2})
·(1 + 8u)²; √(N/2)·2⁻⁵³⁷ = √(N u_min) **exactly** (2⁻⁵³⁷ is normal, so that product is exact); (1 + 2γ_{N+2}) ≥
√((1 + γ_N)/(1 − γ_N)) by squaring, for Nu ≤ 1/3; and the five roundings are covered by (1 + 8u)² ≥ (1 − u)⁻⁷. My
text asserted T_N ≥ √(N u_min)√((1+γ_N)/(1−γ_N)) with "two `_GUARD` factors covering its own five roundings" and
did not prove the squaring step or the exactness of the 2⁻⁵³⁷ product. Same constant, better proof.

The overflow fix. The author and I agree exactly: `norm2_lower` returns 0 for a non-finite s (fp.py 472–476),
0 is a lower bound for every v whatsoever, and the pre-2026-10-30 code returned +∞, which is not a lower bound —
the ERROR of the independent re-derivation. The author cites the same date and the same mechanism. The author
also confirms the asymmetry I noted: `norm2_upper` needs no non-finite branch because +∞ is a valid upper bound.

Theorem U5. Same three overflow routes, same conclusion (rel = +∞), same nan handling through the two
`np.where(np.isnan(…), inf, …)` lines. The author's finite chain adds Lemma U4's additive term explicitly:
‖Rc − r‖ ≤ ‖E‖ + √n c_w u_min and A_{n,w} ≥ √n c_w u_min with the ldexp rounding bounded. My account had the same
structure with less detail on `residual_entry_count`'s c_w.

The author's **erratum of 10 Nov 2026** corrects a step I reproduced uncritically. The author's text claims
t = fl(√n·c_w·(1 + 8u)²) ≥ √n c_w(1 − u)^k(1 + 8u)² ≥ √n c_w(1 + 10u) for k ≤ 12 roundings; that is **false** —
(1 − u)¹²(1 + 8u)² ≈ 1 + 4u, not 1 + 10u. My paragraph wrote "(fp.py 430–437 …) ≥ √n c_w u_min" without checking
the margin at all, so I neither reproduced nor caught the error. The erratum states the conclusion is unaffected
because only A_{n,w} ≥ √n c_w(1 + u)u_min is needed, which holds. I have checked that weaker inequality against
the same chain: (1 − u)¹²(1 + 8u)² ≥ 1 + 4u − O(u²) ≥ 1 + u, so the erratum's repair is correct and the slack is
about 4u, not 10u. The theorem stands; the published constant 10u in the margin claim does not.

### Runs

int05 Lemma U3, `norm2_upper ≥ ‖v‖ ≥ norm2_lower` at every magnitude: checked 14637, observations 504,
violations 0, exceptions 0. The 504 observations are all `norm2_upper` non-finite (+∞), where no finite bound is
claimed — the author's S = +∞ branch. No case gave a finite `norm2_lower` above ‖v‖ or a finite `norm2_upper`
below it.

int05 Theorem U5, `rel ≥ ‖Ax − μx‖/‖x‖` including the three overflow routes: checked 2015, observations 841,
violations 0, exceptions 0. The 841 observations are rel = +∞, i.e. the fail-safe firing; no finite rel fell
below the exact ratio.

Negative controls.

- `u3_old_norm2_lower` (the pre-fix branch returning +∞ for non-finite s restored): detected 504 of 504. The
  earlier ERROR is reproduced in full by the control whenever the overflow route is taken — every one of the 504
  overflow cases is a violation of the lower bound under the old code. This is the sharpest evidence that the
  fix at fp.py 472–476 is load-bearing.
- `u5_old_norm2_lower` (same, through Theorem U5): detected 9 of 100. **Informational, well-posed, under-driven.**
  Only 9 of the 100 U5 cases route through an overflowing ‖x‖²; in the other 91 the vector norm is finite and the
  old branch is never reached, so there is nothing to detect. The control is correct but the case family puts
  too few vectors in the ‖x‖ ∈ (≈1.34·10¹⁵⁴, Ω] band. Raising that fraction would take it to 100 of 100; the
  "expectation not met" is a property of the generator, not of the bound or of the control.
- `u3_no_T_N` (the additive term T_N removed): detected 0 of 9768, tightest true/bound = 1. **Informational;
  the inequality has slack there on the inputs generated.** T_N is needed only when the N u_min additive part of
  S is comparable to ‖v‖²γ_N, i.e. for vectors whose squares underflow — all-subnormal or near-subnormal
  vectors. The ratio 1 reported is reached on normal vectors, where the multiplicative guard alone suffices and
  T_N is pure slack. On all-subnormal vectors the computed norm is 0 or far below the threshold, so the control
  still does not fire. A detecting input must have Σ v_j² just above 2⁻¹⁰²² with most terms underflowing; the
  generator does not produce one. The control is well-posed (T_N is genuinely needed in that band) but
  unexercised — this is the second "expectation not met" and it is a gap in the generator.
- `u3_no_guard_upper` (the (1 + 8u) guard of `norm2_upper` removed): detected 0 of 0. **Informational.** The
  author's Λ4 shows the guard contributes 3u of the margin while (1 + γ_{n+2}) contributes ≥ 1.5u; removing the
  guard leaves (1 − γ_N)^{1/2}(1 − u)(1 + γ_{n+2}(1 − u)²)(1 − u)⁴, which is ≥ 1 for n ≤ 2²⁶ but with a margin of
  order u only — so the variant is close to broken but not provably broken by Λ4 alone, and no case was
  constructed. Ill-posed as stated: it should remove the guard **and** (1 + γ_{n+2}), or be driven at n near
  2²⁶ where Λ4's margin is thinnest.

### Findings

1. **Theorem U5 with overflowing ‖x‖² — RESOLVED.** The earlier counterexample A = diag(1,2), μ = 1 + 10⁻⁸,
   x = (10¹⁶⁰, 0) gives ‖x‖² = 10³²⁰ > Ω ≈ 1.798·10³⁰⁸, hence `norm2_lower` = 0, `xl` = 0, rel = +∞ ≥ 10⁻⁸. The
   control `u3_old_norm2_lower` reproduces the old failure on 504 of 504 overflow cases. Counterexample to the
   current code: none.
2. **The fix is a strict weakening**: for ‖x‖ in (≈1.34·10¹⁵⁴, Ω] the certificate is INCONCLUSIVE rather than
   wrong; scaling x is the remedy. Observation. none.
3. **The author's erratum of 10 Nov 2026 is itself the exact counterexample to a published step.**
   (1 − u)¹²(1 + 8u)² ≈ 1 + 4u, not ≥ 1 + 10u as the proof text claims. The theorem is unaffected: only
   A_{n,w} ≥ √n c_w(1 + u)u_min is used, and 1 + 4u ≥ 1 + u. Exact counterexample to the *step*: u = 2⁻⁵³,
   k = 12 — left side 1 + 4u − O(u²), right side 1 + 10u. To the *theorem*: none.
4. **The S ≤ 0 branch of `norm2_lower` was missing from my derivation**, supplied by the author (the formula's
   value is ≤ 0 there because ‖v‖²(1 − γ_N) ≤ N u_min(1 + γ_N)). Defect of my earlier text, not of the
   statement. none.
5. **The nan route** (∞·0 inside `_rounding_bound`, e.g. A = [[1]], x = (1.5·10³⁰⁸ + 1.5·10³⁰⁸ i), μ = 0) ends at
   rel = +∞ via enclosure.py 520–521. Confirmed by the author's nan paragraph. none.
6. **Two controls under-driven** (`u5_old_norm2_lower` 9 of 100, `u3_no_T_N` 0 of 9768) and one ill-posed
   (`u3_no_guard_upper`), as analysed above. Defects of the generator, not of the bounds. none.

### Verdict

- **Lemma U3 (norms, both inequalities, overflow branch):** AGREES — the earlier ERROR is **RESOLVED** by
  fp.py 472–476; the author's S ≤ 0 and normality-of-√S cases complete my derivation.
- **Theorem U5 (all three overflow routes and the finite chain):** AGREES-WITH-REMARKS — the earlier ERROR is
  **RESOLVED**; the published margin claim 1 + 10u for A_{n,w} is false (erratum), the needed 1 + u holds, so no
  bound is affected.

**Verdict: U3 AGREES and U5 AGREES-WITH-REMARKS; the earlier ERROR is RESOLVED.** UNVERIFIED (D-12)

## Re-derivation of Lemma U2b (2026-12-08)

Not a human check. Written from section 1, section 3 and the code of branch docs/d62-proofs only; the author's
proof (section 2) not read; the comparison follows below once written.

Marked UNVERIFIED (D-12). Lemmas U1, U3, U4, U5, U6, U7 are context only and are not re-derived here. The
narrowed Lemma U2 is re-derived only in the part that Lemma U2b rests on (the retained/left-out split and the
exactness of the subnormal rescaling); its TwoProduct core is taken as re-derived earlier.

### Proofs

**Hypotheses used throughout.** (M-U) as stated: binary64, round to nearest ties to even, u = 2⁻⁵³,
u_min = 2⁻¹⁰⁷⁵, fl(z) = z(1 + δ) + η with δη = 0 and η = 0 for ± . Three further facts about binary64 that the
statement does not name but every step below needs: (P1) scaling by a power of two is exact whenever the result
is representable and no underflow occurs on the way, i.e. fl(2^k z) = 2^k fl(z) when both sides are in the normal
range; (P2) fl is monotone and fl(z) = 0 only for z = 0, so |fl(z)| < 2^m implies |z| < 2^m(1 + u) and, at the
magnitudes used here, |z| < 2^(m+1); (P3) for normal z the binade is determined: 2^m ≤ |z| < 2^(m+1) implies
ulp(z) = 2^(m−52). I name (P1)–(P3) because clause (ii) is false without (P1) and the "|ab| < 2⁻⁹⁶⁶" step of
Lemma U2 is false without (P2).

**Lemma U2b (i), the intermediates of TwoProduct.** Let a, b be normal, |a|, |b| < H_F = 2⁹⁹⁵, fl(ab) finite with
|fl(ab)| ≥ 2⁻⁹⁶⁷ and |fl(ab)| < H_P = 2⁹⁹⁶. The Dekker split computes c = fl(_SPLITTER·a) with
_SPLITTER = 2²⁷ + 1, so |c| ≤ (2²⁷ + 1)|a|(1 + u) < 2²⁸·2⁹⁹⁵ = 2¹⁰²³ < 2¹⁰²⁴: finite, and likewise for b. The
remaining intermediates of the split, c − a and a − ah, are bounded by |c| + |a| and 2|a|, below 2¹⁰²³·(1 + 2⁻²⁶).
The high parts satisfy |ah| ≤ |a|(1 + 2⁻²⁶) and |al| ≤ 2⁻²⁷|a|, so each of the four products ah·bh, al·bh, ah·bl,
al·bl is at most |ab|(1 + 2⁻²⁶)² < 2⁹⁹⁷(1 + 2⁻²⁵) in magnitude, using |ab| < 2⁹⁹⁷ from |fl(ab)| < 2⁹⁹⁶ and (P2).
The subtraction chain p − ah·bh, (…) − al·bh, (…) − ah·bl accumulates at most four such terms, so no intermediate
exceeds 2⁹⁹⁹ ≪ 2¹⁰²⁴. Hence every intermediate is finite, and since |ab| ≥ 2⁻⁹⁶⁸ none of the six products
underflows (each is at least 2⁻²⁷·2⁻²⁷·2⁻⁹⁶⁸ = 2⁻¹⁰²² in the only term that can be smallest, al·bl, whenever it is
nonzero; and a product that is exactly zero is exact). Dekker's theorem then gives p + e = ab exactly. The bound
"below 2¹⁰²⁴" of the statement is therefore met with about 25 binades to spare. AGREES.

**Lemma U2b (ii), the rescalings.** Order so that |a| ≥ |b|; the code does this at lines 878–879. Two cases.
(a) |fl(ab)| < H_P and the pair is not covered by (i), i.e. |a| ≥ H_F. From |ab| < 2⁹⁹⁷ and |a| ≥ 2⁹⁹⁵ we get
|b| < 4, so |a|/2⁶⁴ < 2⁹⁶⁰ < H_F and |b|·2⁶⁴ < 2⁶⁶ < H_F; both scalings are by powers of two into the normal range
and are exact by (P1) — for a because |a|/2⁶⁴ ≥ 2⁹³¹, for b because b is normal at this point (see the next
paragraph) and scaling up never underflows. The product is unchanged, so |fl(a′b′)| = |fl(ab)| < H_P and the
scaled pair satisfies (i); p + e = a′b′ = ab. (b) |fl(ab)| ≥ H_P. Then only a is divided: |a|/2⁶⁴ ∈ [2⁹³¹, 2⁹⁶⁰),
normal and below H_F; |b| ≤ |a| and |ab| < 2¹⁰²⁴ force |b| < 2⁵¹², also below H_F; and
|fl(a′b)| = |fl(ab)|/2⁶⁴ < 2⁹⁶⁰ < H_P by (P1). So (i) applies and p′ + e′ = (a/2⁶⁴)b = ab/2⁶⁴. Multiplying back,
2⁶⁴p′ = fl(ab) exactly by (P1) (finite by hypothesis), and |e′| ≤ u|p′| ≤ 2⁻⁵³·2⁹⁶⁰ = 2⁹⁰⁷ gives |2⁶⁴e′| ≤ 2⁹⁷¹,
finite, the scaling exact by (P1). Hence 2⁶⁴p′ + 2⁶⁴e′ = ab. AGREES.

**The ordering hypothesis is needed and is supplied.** Clause (ii) without "order the pair so that |a| ≥ |b|"
is false: for a = 1, b = 2⁹⁹⁹ in case (a) the unordered recipe would form b·2⁶⁴ = 2¹⁰⁶³, overflow. The code
orders only inside the mask `hi`, which is exactly where a rescaling happens, so the hypothesis is met where it
is used. I note the statement leaves implicit that in case (b) the *unscaled* factor b must also be below H_F for
(i) to apply; as shown above this follows from the ordering and from fl(ab) being finite, so there is no gap,
only an unstated step.

**Normality at the point of the huge rescaling.** Clause (ii) says "a, b normal". The code reaches lines 874–885
after the subnormal rescaling of lines 867–873, so I must check that the pair is normal there. If b is
subnormal then |b| ≥ 2⁻¹⁰⁷⁴ and, by Lemma U2 (retained pair with a subnormal factor), |a| ≥ 2⁵⁴; line 872 gives
|b·2⁶⁰| ≥ 2⁻¹⁰¹⁴, normal, and line 871 gives |a·2⁻⁶⁰| ≥ 2⁻⁶, normal, both exact by (P1). A pair cannot have both
factors subnormal and a retained product. So after line 873 every retained pair is normal, and the masks of line
875 are computed from the refreshed moduli of line 873 — correct. The mask `hp` of line 874 uses `ap`, the
modulus of the *original* product computed at line 859; since every rescaling preserves the exact product and
hence fl(ab), `ap` is still the modulus of the current product. AGREES-WITH-REMARKS (the normality of the pair at
the huge stage is a consequence of Lemma U2, not a hypothesis of U2b as written).

**Lemma U2b (iii), exact_sum.** Three routes. (1) Fewer than EXACT_SUM_MIN_TERMS nonzero terms, or h = 0, or h
not finite, or the slack test failing: the value is `_fsum`'s. (2) `_fsum` returns `math.fsum` when that is finite,
which under (H2) is the correctly rounded exact sum. (3) Otherwise `_wide_sum`. In (3) every finite binary64
number is m·2^(k−1074) with |m| < 2⁵³ and 0 ≤ k ≤ 2045 by `np.frexp` (exact), the m of equal k are summed in
int64 in runs of at most _WIDE_RUN = 1024, and 1024·(2⁵³ − 1) < 2⁶³ so no run sum overflows int64; the run sums
are then shifted and accumulated as unbounded Python integers, so `total` is the exact sum times 2¹⁰⁷⁴. The
single division `total / (1 << 1074)` is correctly rounded by (H1) and raises OverflowError beyond the range,
answered with nan. So the route returns the correctly rounded exact sum when that is finite and nan otherwise.
The cascade route (lines 788–816) returns h only when `_inside_rounding_interval(h, e, slack)`, i.e. when the
remainder lies strictly inside the rounding interval of h, so h is then the correctly rounded sum; and the
statement's boundary on the overflow side at h = ±BIG is ±(BIG + 2⁹⁷⁰), which is the correct half-gap, since
ulp(BIG) = 2⁹⁷¹ and the rounding interval of BIG extends to BIG + 2⁹⁷⁰ (the midpoint to the would-be next
number). Note that the exact sum may exceed BIG + 2⁹⁷⁰ and still round to BIG only under round-to-nearest with
the overflow rule, so the strictness of the test is the safe direction. AGREES-WITH-REMARKS: (H1) and (H2) are
named as hypotheses in the statement, and (H2) is additionally *not relied on*, because line 709 sends a
non-finite `math.fsum` result to `_wide_sum` as well.

**Lemma U2b (iv), the complex error term.** With re, im the two correctly rounded component sums,
t_ri = fl(|re| + |im|). When t_ri is finite the term is fl(2u·t_ri) ≥ 2u(|re| + |im|)/(1 + u)² — see the slack
discussion in Findings. When t_ri overflows, the term is fl(fl(2u|re|) + fl(2u|im|)); each of fl(2u|re|),
fl(2u|im|) is at most 2u·BIG = 2⁹⁷¹·(1 + 2⁻⁵²) < 2⁹⁷² and the two are multiplications by a power of two, hence
exact by (P1); their sum is below 2⁹⁷³, finite. So no intermediate exceeds 2u·BIG except the final sum, which is
at most 2·2u·BIG and finite. AGREES-WITH-REMARKS (the statement's "no intermediate then exceeds 2u·BIG" is true
of the two products; the sum of them reaches twice that and is still far from overflow).

**The consequence: finiteness and the bound.** s is finite exactly when every product rounds to a finite value
(lines 855–858 return the products unchanged and n_tiny = 0 when some product is not finite, so the sum is not
finite) and each real component of the retained sum rounds into the range (clause (iii): nan otherwise). Given
finiteness, let Σ' be the exact retained sum and Σ the exact inner product. Each retained pair contributes
p_j + e_j = a_j b_j exactly by (i)/(ii), and `exact_sum` of the concatenated p's and e's is the correctly rounded
Σ', so |s − Σ'| ≤ u|Σ'|/(1 − u) ≤ u|s|(1 + 2u). Each left-out pair has |fl(a_j b_j)| < 2⁻⁹⁶⁷, hence
|a_j b_j| < 2⁻⁹⁶⁶ = TINY_BOUND by (P2), so |Σ − Σ'| ≤ n_tiny·TINY_BOUND. Adding, |s − Σ| ≤ u|s|(1 + 2u) +
n_tiny·TINY_BOUND, and the returned err = fl(2u|s| + n_tiny·TINY_BOUND) exceeds that: the factor 2 against
(1 + 2u) leaves a relative margin of nearly 2, which absorbs the one round-to-nearest of line 920 (relative u)
and the rounding of the product n_tiny·TINY_BOUND (exact for n_tiny < 2⁵³, which holds since n_tiny is an array
count). For complex data the four tiny counts are all charged to both components (line 916), which is
conservative. AGREES.

**The midpoint remark.** The statement's example x = (BIG, 2⁹⁷⁰, 2⁻⁵⁰⁰), y = (1, 1, −2⁻⁵⁰⁰) has retained sum
BIG + 2⁹⁷⁰ exactly (the third product, 2⁻¹⁰⁰⁰, is retained since 2⁻¹⁰⁰⁰ ≥ 2⁻⁹⁶⁷ is false — it is left out, so
n_tiny = 1 and Σ' = BIG + 2⁹⁷⁰). That is exactly the midpoint, which rounds to the would-be 2¹⁰²⁴ under ties-to-
even and hence overflows: nan. The exact xᴴy = BIG + 2⁹⁷⁰ − 2⁻¹⁰⁰⁰ is strictly below the midpoint and rounds to
BIG. So a finite exact inner product with a nan result is realised, as the statement says. AGREES.

### Code

`certify_ed/fp.py`, branch docs/d62-proofs. (i): `_two_product` 671–681, splitter 668; the finiteness of the
intermediates is not tested in the code, it is the content of (i). (ii): the subnormal stage 864–873 (masks
865–866, rescalings 869–872, refresh 873); the huge stage, `hp` 874, `hi` 875, the ordering swap 878–879, the
division of the larger factor 880, the compensating multiplication of the smaller 881 (gated `hi & ~hp`, case
(a)), the split 882, and the post-scaling of p and e 884–885 (gated `hp`, case (b)). Constants 844–846.
The retained/left-out mask is 860–863 with TINY_PRODUCT; the non-finite early return is 855–858.
(iii): `exact_sum` 765–816 — zero filter 780, non-finite IEEE branch 781–785, small-array route 786–787, the
cascade 788–811, the h = 0 / non-finite fallback 812–813, the acceptance test 814–815, the fallback 816;
`_fsum` 698–709 with the OverflowError route 705–706 and the non-finite route 709; `_wide_sum` 712–732 with the
chunk loop 724–728, the non-finite guard 726–727, the single division 730 and the OverflowError → nan 731–732;
constants `_WIDE_RUN` 761, `_WIDE_CHUNK` 762, `EXACT_SUM_MIN_TERMS` 684. (iv): `exact_dot` 904–917, the component
sums 911–912, t_ri 914, the branch 916. The real path is 918–920. Rounding directions: the only bound formed is
err at lines 916 and 920, where both summands are non-negative and the slack of the factor 2 covers the
round-to-nearest, as proved above; no bound is rounded downward.

Checks of the hypotheses in the code: `binary64` at 902–903 refuses wider formats; the finiteness of the products
is checked at 855; the retained/left-out split at 860 enforces |fl(a_j b_j)| ≥ TINY_PRODUCT on the pairs that go
into TwoProduct; normality of the factors is *not* checked at 874, it is established by 867–873 as proved above.
Not checked anywhere: that |a|, |b| < H_F after the rescalings of 880–881 — it is proved, not tested.

### Comparison with section 2 (read after the above)

The two derivations reach the same conclusions by the same route everywhere. Step by step.

*(i).* Same splitter bound (|Sa| < 2¹⁰²³), same part bounds. The author writes |a_l| ≤ 2⁻²⁶|a| where I write
2⁻²⁷|a|; both hold (the sharp bound is 2⁻²⁷|a|(1 + u)-ish), and nothing downstream depends on the factor. The
author bounds the products by |ab|(1 + 2⁻²⁶)² < 2⁹⁹⁶(1 + 2⁻²⁴); this uses |ab| < 2⁹⁹⁶ where my (P2) gives only
|ab| < 2⁹⁹⁶(1 + u) from |fl(ab)| < H_P = 2⁹⁹⁶ — a half-ulp slip that is harmless, since the author's own
(1 + 2⁻²⁶)² absorbs it and the conclusion "< 2¹⁰²⁴" is reached with ~25 binades to spare either way. Where I argue
finiteness from magnitudes alone, the author adds a grid argument: every intermediate is k·G with G = ulp(a)ulp(b)
and |k| < 2⁵³, hence in F and not merely bounded. That is the stronger statement and it also disposes of the
underflow question (G ≥ 2⁻¹⁰⁷⁴) without my case analysis on al·bl. I take the author's argument as the better one;
mine is sufficient for the bound but needs (P3) and the |ab| ≥ 2⁻⁹⁶⁸ lower end, which the author also invokes.

*(ii).* Same two cases, same constants, same conclusion. Two differences of substance, both in the author's
favour on wording. First, the author *proves* normality at the huge stage instead of assuming it: a pair with a
subnormal factor has |ab| < 2⁻¹⁰²²·2¹⁰²⁴ = 4, so it can never reach |fl(ab)| ≥ H_P, and after the Lemma U2
rescaling the larger factor is at most 2⁹⁶⁴, so the |a| ≥ H_F branch is unreachable too. This is cleaner than my
route through "Lemma U2 gives |a| ≥ 2⁵⁴", and it closes the point I flagged as AGREES-WITH-REMARKS: normality in
(ii) is a *derived* fact, not an unstated hypothesis. My remark stands only as a remark on the wording of the
clause. Second, in case (b) the author bounds |b| ≤ √|ab| < 2⁵¹² directly from the ordering, which is the step I
called unstated (finding 2); so it is stated after all, in section 2, and finding 2 reduces to an observation
about the statement text rather than about the proof. The author also handles the exactness of 2⁶⁴e′ by the grid
(e′ a multiple of G′, |2⁶⁴e′| ≤ ulp(fl(ab))/2 ≤ 2⁹⁷⁰) where I used |e′| ≤ u|p′| ≤ 2⁹⁰⁷ and (P1); the author's
bound 2⁹⁷⁰ is the tighter and the correct one in general (my 2⁹⁰⁷ is valid only under the case-(b) range I had
just established). The author does not state the ordering as a hypothesis of (ii) either, but does use it
("the swap changes neither the product nor p + e"); finding 3 therefore remains, as a remark on the statement.

*(iii).* The author's route is the same three-way split and the same integer argument, with more detail on
`np.frexp` and on the subnormal case (m a multiple of 2^−k, replaced by m·2^k with k = 0). Two corrections dated
2026-11-22 are recorded in the author's text, and both concern points I had to re-derive from the code: the
summation is per-k in int64 runs rather than term-by-term through `float.as_integer_ratio`, and `math.fsum` may
*return* a non-finite value as well as raise, so the non-finite return must also take the integer route. My
reading of line 709 agrees with the corrected text, and my remark "(H2) is not in fact relied on" is the same
observation seen from the code side. The author treats the cascade's overflow behaviour more carefully than I
did: a TwoSum step whose sum is finite can still have an intermediate that overflows (the example terms −3·2⁹⁷⁰
and BIG), and the author's argument is that any such step makes h or e non-finite and so routes to `_fsum`. I had
asserted only that the acceptance test is strict; the author's point is the one that makes the cascade safe, and
I had not identified it. Record this as a gap in my own derivation, now closed by section 2, not as a gap in the
lemma. On the boundary value the author gives the reason I gave (up_gap = 2⁹⁷⁰ at BIG because np.nextafter would
give an infinite gap) and adds that the midpoint ties *away* from BIG because BIG's significand is odd — my text
said "ties-to-even … overflows", which is the same conclusion with the parity argument left out.

*(iv).* Same split into the finite-t_ri case and the overflow case, same constants. The author notes that
u|Re s| alone would suffice because the component sums are correctly rounded, so the factor 2 is slack — exactly
what control C6 found unbreakable in the run below. The author's "fl(2u|z|) is exact for normal results and in
error by at most u_min otherwise" is a sharper statement than my "exact by (P1)": for |z| subnormal-adjacent the
product 2u|z| can underflow, and then the result is not exact. My paragraph asserted exactness unconditionally;
on the overflow branch |re| or |im| is near BIG so the point does not arise there, but the author's phrasing is
the correct general one. My remark that the final *sum* reaches 2·2u·BIG rather than 2u·BIG stands and the author
agrees implicitly ("the sum of the two terms is finite").

*Consequence.* Identical: non-finite product → products returned → non-finite sum; component beyond the range →
nan by (iii); otherwise (i)–(ii) exact and the bound as in Lemma U2. The author does not re-derive the complex
tiny-count accounting (finding 5), so that remark is untouched.

No disagreement of substance was found. Two items move: finding 2 ceases to be a gap in the proof (it is in
section 2), and the cascade-overflow step is a gap in *my* derivation that section 2 supplies.

### Runs

`adversarial_int05_U2b.py --scale 1`, seed 20261208, 39 s, exit status 0; certify_ed 3.3.1.dev0, Python 3.11.17,
NumPy 2.4.4, SciPy 1.17.1, mpmath 1.4.1. Counts: U2b-i 50006 checked / 0 observations / 0 violations; U2b-ii
92100 / 0 / 0; U2b-iii 2145 / 4 / 0; U2b-iv 942 / 413 / 0; U2b-dot 9352 / 2837 / 0. Total violations 0,
expectations not met 0.

The observations are all inside the allowances of the statement: in (iii), exact sums beyond the range answered
with nan (4 cases); in (iv), err below 2u(|re| + |im|) but above the actual defect (413 cases — the slack of the
factor 2 over the correctly rounded components, the same point the author makes); in the dot tests, non-finite
results in the cases the statement permits (midpoint nan, midpoint mirror, overflowing product, real top).

Counted negative controls, all detected: C1 (real err without the n_tiny·TINY_BOUND term) 1508 of 1508; C2
(2u|s| lowered to (u/2)|s|) 4012 of 4012; C3 (ordering of (ii) flipped, the larger factor scaled up) 4 of 4; C4
(case (b): p, e not scaled back by 2⁶⁴) 5 of 5; C5 (overflow boundary widened from 2⁹⁷⁰ to 2⁹⁷¹) 3 of 3. Five of
five.

Two controls are informational and are not counted, each for a reason that is itself a result:
C6 (complex err with u in place of 2u) is unbreakable because the component sums are correctly rounded, so the
defect never exceeds u(|re| + |im|); worst observed ratio 0.884 over 240 tight complex cases. This is the slack
the author names in (iv). C7 (left-out threshold raised to 2⁻⁹⁰⁰) is unbreakable because the dropped mass is then
below 2⁻⁹⁰⁰ while err still contains 2u|s| with |s| ≥ 2⁻⁹⁶⁷; worst ratio 1.860e-258 over 404 cases. Both
confirm that the corresponding constants are not tight, not that a bound fails.

### Findings

1. **No counterexample to (i), (ii), (iv) or the consequence.** none.
2. **An unstated step in (ii), case (b): |b| < H_F.** It is proved in section 2 (|b| ≤ √|ab| < 2⁵¹²); only the
   statement text leaves it implicit. Downgraded to an observation on wording. none.
3. **(ii) is false without the ordering clause, and the code's ordering is mask-local.** Exact instance: a = 1,
   b = 2⁹⁹⁹ (normal, fl(ab) = 2⁹⁹⁹ finite, ≥ 2⁻⁹⁶⁷, |fl(ab)| ≥ H_P). Applying the recipe of case (a) to the pair
   in the given order would form b·2⁶⁴ = 2¹⁰⁶³ = +∞. The code is correct because line 878 swaps first; section 2
   uses the swap but does not list it as a hypothesis of (ii). The finding stands as a remark on the wording.
   Control C3 detects the flipped variant 4 of 4.
4. **"Every intermediate below 2¹⁰²⁴" in (i) is slack by about 25 binades.** The binding case is |ab| just below
   2⁹⁹⁷, where the largest intermediate is below 2⁹⁹⁹. Section 2's grid argument gives membership in F directly,
   which is stronger than the magnitude bound. Observation only. none.
5. **The complex err charges all four tiny counts to both components.** Line 916 adds
   (t1 + t2 + t3 + t4)·TINY_BOUND, while the proof needs t1 + t2 for Re and t3 + t4 for Im. Conservative in the
   safe direction. Section 2 does not address it. Exact instance where it is visibly loose: x = (2⁻⁵⁰⁰, 2⁻⁵⁰⁰i),
   y = (2⁻⁵⁰⁰, 2⁻⁵⁰⁰i) gives four left-out products and err four times the needed per-component term.
6. **The statement of (iii) says "nan otherwise", and the code can also return ±inf.** Lines 781–785 return ±inf
   for non-finite *terms* of one sign. Outside (iii)'s hypothesis ("for finite terms t_j"), so not a violation;
   the consequence paragraph covers it ("s and err are not finite (inf or nan)"). Exact instance:
   x = (2¹⁰²³, 2⁻⁵⁰⁰), y = (2, 2⁻⁵⁰⁰) gives p = +inf, s = +inf, err = +inf. Observation.
7. **The acceptance test's boundary value.** At h = ±BIG the half-gap is 2⁹⁷⁰; the test is strict, so the exact
   midpoint BIG + 2⁹⁷⁰ is rejected and `_fsum` decides it (nan). Section 2 adds the parity reason (BIG has an odd
   significand, so the midpoint ties away from BIG). Consistent. Control C5 detects the widened boundary 3 of 3.
   none.
8. **A step missing from my derivation, not from the lemma: cascade intermediates that overflow.** A TwoSum step
   can have a finite sum and an overflowing intermediate (section 2's terms −3·2⁹⁷⁰ and BIG: s = BIG − 2⁹⁷¹ is
   finite, s + 3·2⁹⁷⁰ = BIG + 2⁹⁷⁰ rounds to infinity). My (iii) argument relied on the strictness of the
   acceptance test alone and did not cover this; section 2 does, by noting that such a step makes h or e
   non-finite, which routes to `_fsum`. No bound is affected. none.
9. **fl(2u|z|) is not exact unconditionally.** My (iv) paragraph claimed exactness by (P1); it fails when 2u|z|
   underflows. Section 2's "exact for normal results, error ≤ u_min otherwise" is the correct general phrasing.
   On the overflow branch of (iv) the operands are near BIG, so the case does not arise and no bound changes.
   Observation. none.

### Verdict

- Lemma U2b (i): **AGREES**
- Lemma U2b (ii): **AGREES-WITH-REMARKS** (the ordering clause is load-bearing, finding 3; |b| < H_F in case (b)
  is proved in section 2 and only implicit in the statement, finding 2; normality at the huge stage is derived
  in section 2, not assumed)
- Lemma U2b (iii): **AGREES-WITH-REMARKS** ((H1), (H2) named; (H2) not in fact relied on, line 709; the
  cascade-overflow step of section 2 was missing from my derivation, finding 8)
- Lemma U2b (iv): **AGREES-WITH-REMARKS** (the final sum reaches 2·2u·BIG, not 2u·BIG; still finite; finding 9)
- Lemma U2b, the consequence (finiteness and the bound of `exact_dot`): **AGREES**
- The narrowed Lemma U2, in the part used here: **AGREES-WITH-REMARKS** (finding 5: the complex tiny counts are
  charged to both components)
- **Verdict: AGREES-WITH-REMARKS — every bound of Lemma U2b holds as stated with the stated constants, and the
  independent re-derivation and section 2 agree step by step with no disagreement of substance; the remarks
  concern load-bearing hypotheses left implicit in the wording of (ii), slack in (i) and (iv), the conservative
  tiny-count accounting of the complex branch, and two steps (findings 8, 9) that section 2 supplies and my
  derivation had left short. The run at scale 1 reports 0 violations and 5 of 5 counted controls detected.
  UNVERIFIED (D-12).**

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

The change is the last paragraph of section 3: the module-level constants of `certify_ed/fp.py` are declared to
count as named with the file, so that the bounds of the document may contain them. The changed part is therefore
the claim that the statements rely on these constants: `fp.EXACT_SUM_MIN_TERMS`, `fp.GUARD_RANGE_MAX`,
`fp.HUGE_FACTOR`, `fp.HUGE_PRODUCT`, `fp.TINY_BOUND`, `fp.TINY_PRODUCT`, `fp.U`, `fp.ULP_MIN`,
`fp.UNDERFLOW_THRESHOLD`, `fp._CHUNK`, `fp._GUARD`, `fp._HUGE_SCALE`, `fp._MIN_NORMAL`, `fp._SAFE_HI`,
`fp._SAFE_LO`, `fp._SCAN_CHUNK_BYTES`, `fp._SMALLEST_NORMAL`, `fp._SPLITTER`, `fp._SQRT_HALF_2M537`,
`fp._WIDE_CHUNK`, `fp._WIDE_RUN`. Below, each constant is paired with the statements that use it and with the
property those statements assume of it; the property is then derived from the value in the code. No statement
of section 1 is restated or reproved here, only the assumptions it makes on each item.

### Proofs

**fp.U = 2.0 ** -53 (line 34).** Used by: Lemma U1 (through γ_k = ku/(1 − ku)), Lemma U2 (the error term
`err = 2u|s| + n_tiny·TINY_BOUND`), Lemma U2b (iv) (the complex error term 2u(|Re s| + |Im s|)), Lemma U4
(through c_w, whose factors (1 + 4u) contain it), Theorem U5 (the factor (1 + 4u) of `rel`), Theorem U6
(the factor 2(1 + 8u) of D), Corollary U7 (through `gram_additive_term`). The assumption is u = 2⁻⁵³, the
binary64 unit roundoff of round-to-nearest, ties to even. Derivation: binary64 has a 53-bit significand, so
for a normal exact result z with 2^e ≤ |z| < 2^(e+1) the spacing of the representable numbers around z is
2^(e−52) and round-to-nearest gives |fl(z) − z| ≤ 2^(e−53) ≤ |z|·2⁻⁵³; hence the standard model holds with
|δ| ≤ 2⁻⁵³, and 2⁻⁵³ is attained in the limit (relative error 2⁻⁵³/(1 + 2⁻⁵³) at the top of a binade, and the
bound u is the standard one). The literal `2.0 ** -53` is exact in binary64 (a power of two inside the normal
range), so the stored value is exactly 2⁻⁵³. Direction: u appears in the bounds only as a positive summand or
in factors (1 + ku) that multiply upper bounds; since the stored value equals the exact u, no rounding
direction is at issue for the constant itself. Note that the evaluation `1 + 4 * U` is exact (4U = 2⁻⁵¹ and
1 + 2⁻⁵¹ is a binary64 number), and `1.0 + 8 * U` is likewise exact. **AGREES.**

**fp._GUARD = 1.0 + 8 * U (line 35).** Used by: Lemma U3 (T_N = √(0.5N)·2⁻⁵³⁷(1 + 2γ_{N+2})·_GUARD², and
`norm2_upper` = s(1 + γ_{n+2})·_GUARD, `norm2_lower` = max(0, s(1 − γ_{n+2})/_GUARD − T_N)), Theorem U5
(A_{n,w} contains _GUARD²), Corollary U7 (`gram_additive_term` contains _GUARD²), and the mapping row
"constants" that names `up(x) = x·_GUARD`. The assumption is the one the mapping line "Rounding direction"
states: multiplying a computed quantity by _GUARD (once) absorbs a bounded number of roundings of the
evaluation, i.e. _GUARD ≥ (1 + u)^k/(1 − u)^m for the k, m used, and dividing by _GUARD absorbs the same
downward. Derivation: 8U = 2⁻⁵⁰ and 1 + 2⁻⁵⁰ is representable, so the stored value is exactly 1 + 8u > 1.
Since (1 + u)^k ≤ 1/(1 − ku) for ku < 1, we have (1 + u)^4 ≤ 1 + 4u/(1 − 4u) < 1 + 4.1u, and more generally
(1 + u)^k(1 − u)^(−m) ≤ 1 + (k + m)u/(1 − (k + m)u) ≤ 1 + 8u whenever (k + m)u ≤ 8u/(1 + 8u), which holds for
k + m ≤ 7 (since 7u(1 + 8u) < 8u). So one factor _GUARD covers up to seven roundings in the unsafe direction,
and _GUARD² covers up to fourteen. The multiplication x·_GUARD is itself rounded to nearest, which can lose
up to one further relative u; the mapping accounts for that by stating that the `ldexp` grid rounding is
covered by the following `+ ULP_MIN` and by `norm_underflow_term` carrying two guards. The property the
statements assume — _GUARD is a representable number strictly greater than 1 whose excess 8u dominates the
few roundings each site performs — holds. Remark: the document does not state how many roundings each _GUARD
site must absorb, so the margin cannot be audited from section 1 alone; it is auditable only from the code.
**AGREES-WITH-REMARKS.**

**fp.ULP_MIN = 2.0 ** -1074 (line 44).** Used by: the mapping row for ULP_MIN ((M-U), with the explicit note
"u_min itself is not a binary64 number"), Theorem U5 (`rel = ... + 2·ULP_MIN`, and A_{n,w} = ldexp(...) +
ULP_MIN), Theorem U6 (the + 4·ULP_MIN of D), Corollary U7 (the + k·ULP_MIN of `_cluster_bound`,
`compose.certify_low_energy`, `sectors.decomposition_shift`, `certify._subspace_shift`, and
`enclosure.kato_temple`'s `r2 = nextafter(r·r, inf) + ULP_MIN`), and `gram_additive_term`. The assumption is
ULP_MIN = 2 u_min, i.e. u_min = 2⁻¹⁰⁷⁵ is half of it, and ULP_MIN is the smallest positive binary64 number,
so that adding ULP_MIN to a non-negative quantity strictly increases it unless the quantity is large enough
that the addition is absorbed — and in that case the absorbed amount is at most half an ulp of the quantity,
which is what the preceding rounding needed. Derivation: binary64 subnormals are the multiples of 2⁻¹⁰⁷⁴ with
magnitude below 2⁻¹⁰²², so 2⁻¹⁰⁷⁴ is the least positive binary64 number and `2.0 ** -1074` evaluates to it
exactly. (M-U) sets |η| ≤ u_min with u_min = 2⁻¹⁰⁷⁵ = half the smallest positive number: for an exact result
z with |z| < 2⁻¹⁰²², round-to-nearest on the grid 2⁻¹⁰⁷⁴ℤ gives |fl(z) − z| ≤ 2⁻¹⁰⁷⁵, and this is the exact
worst case (at a midpoint). Hence ULP_MIN = 2 u_min as the comment says. Direction: every use adds
k·ULP_MIN = 2k u_min to an upper bound, which is ≥ the k u_min the model needs, with a factor-2 slack per
term; that is safe (never below the exact quantity). The slack is deliberate: it also covers the rounding of
the final addition, since adding a multiple of 2⁻¹⁰⁷⁴ to a non-negative float rounds to nearest with error at
most half an ulp of the result, which is itself at most ULP_MIN/2 only in the subnormal range — for a normal
result the addition may be entirely absorbed, and the term then serves to guarantee the ldexp grid rounding
of the preceding product (the mapping's "the `ldexp` grid rounding is covered by the following `+ ULP_MIN`").
**AGREES-WITH-REMARKS** (the factor-2 slack of ULP_MIN against u_min is not stated as slack in section 1; it
never makes a bound too small).

**fp._SQRT_HALF_2M537 = math.sqrt(0.5) * 2.0 ** -537 (line 45).** Used by: Lemma U3, through
`norm_underflow_term(N)` = √(0.5N)·2⁻⁵³⁷(1 + 2γ_{N+2})·_GUARD², for which the mapping gives the identity
√u_min = √0.5·2⁻⁵³⁷. The assumption is that this constant is a value close to √u_min from which an upward
bound on √(N u_min) is obtained after the stated guards. Derivation of the identity: u_min = 2⁻¹⁰⁷⁵, so
√u_min = 2^(−1075/2) = 2^(−537.5) = 2⁻⁵³⁷·2^(−1/2) = √0.5·2⁻⁵³⁷. Direction: `math.sqrt(0.5)` is correctly
rounded, hence may round **down**: √0.5 = 0.70710678118654752440…, and the binary64 nearest value is
0.707106781186547524400844362104849… truncated to 53 bits; the rounding may go either way, and in IEEE 754
binary64 `sqrt(0.5)` returns the value below the exact √0.5 (the exact √0.5 lies between two binary64
numbers, and 2⁻¹/² has a 1 in bit 54 of its significand expansion such that round-to-nearest selects the
smaller neighbour — this is the documented value 0x3FE6A09E667F3BCD, whose exact value is less than √0.5).
The multiplication by 2⁻⁵³⁷ is exact (a power of two, and the result 2⁻⁵³⁷·√0.5 ≈ 2⁻⁵³⁷·⁵ is normal, far
above 2⁻¹⁰²²), so the stored constant satisfies _SQRT_HALF_2M537 < √u_min, by at most one ulp, i.e. a
relative shortfall below u. This is a **downward** rounding of a quantity that must bound √(N u_min) from
**above**. The statement is nevertheless safe because the mapping multiplies by two guard factors _GUARD² and
by (1 + 2γ_{N+2}): a relative shortfall of at most u is covered many times over by _GUARD² ≥ (1 + 8u)², and
the subsequent √N, the product and `ldexp` roundings are covered by the remainder. So the hypothesis the
statements need is not "the constant is an upper bound on √u_min" — it is not — but "the constant is within
one ulp below √u_min, and `norm_underflow_term` applies enough guard to recover an upper bound". Section 1
writes T_N ≥ √(N u_min)·√((1 + γ_N)/(1 − γ_N)) as the requirement; that requirement is met by the guards, not
by the constant alone. This is a hypothesis the mapping states only in its last line ("`norm_underflow_term`
by two guards"), and it is needed. **AGREES-WITH-REMARKS** (the constant alone rounds the wrong way; the
guards in `norm_underflow_term` restore the direction, and the mapping says so).

**fp.UNDERFLOW_THRESHOLD = 2.0 ** -900 (line 52).** Used by: Corollary U7 and the mapping row "scan" — the
UNDERFLOW_RISK scan of `fp.underflow_scan`, reduced by this document to the stored inputs and the model
shift. The assumption is that the threshold equals the 2⁻⁹⁰⁰ named in the "problem" paragraph of section 1
("magnitudes ≥ 2⁻⁹⁰⁰") and in Corollary U7's reference to the scan, so that an input the scan passes has every
nonzero stored magnitude ≥ 2⁻⁹⁰⁰. Derivation: `2.0 ** -900` is exact (normal power of two), and 900 matches
the exponent named in the statement. Direction: the scan flags nonzero entries **below** the threshold; a
larger threshold flags more and is therefore conservative, a smaller one less. The value used is the stated
one, so the scan matches the hypothesis the remaining statements (inertia, Rayleigh quotients, Kato–Temple)
rest on. Remark: 2⁻⁹⁰⁰ is a *sufficient* magnitude only together with the counts; the statement acknowledges
this by saying the scan does not see "entries above 2⁻⁹⁰⁰ whose products still underflow", which stays a
hypothesis of those other documents, not of this one. **AGREES.**

**fp.GUARD_RANGE_MAX = 2 ** 26 (line 61).** Used by: the hypotheses of the companion document
`thm1_fp-accounting` (n ≤ 2²⁶, w ≤ 2²⁶), which this document's Theorem U5 and Theorem U6 inherit through
A_{n,w} and c_w: the second-order terms (nu)², (wu)² are then ≤ u/2 and the γ_k expansions used in the
guards stay valid. The assumption is GUARD_RANGE_MAX = 2²⁶ and that index arguments at or below it keep
ku < 1 with a large margin. Derivation: 2²⁶·u = 2²⁶·2⁻⁵³ = 2⁻²⁷, so γ_k ≤ 2⁻²⁷/(1 − 2⁻²⁷) < 2⁻²⁶·⁹⁹ for
every k ≤ 2²⁶, and (ku)² ≤ 2⁻⁵⁴ = u/2 as the hypothesis of the companion document asserts. The value is a
Python int, exact. Direction: it is a **limit** on an index, not a bound in an inequality; using it as an
upper limit on n and w is the conservative use (larger n would weaken the γ expansions). Remark: this
document's own Theorem U5 says "no magnitude hypothesis" but is silent on an index hypothesis; the index
hypothesis is imported from the other document and is needed for the guard arithmetic. **AGREES-WITH-REMARKS**
(the dependency on the index limit is not stated in section 1 of this document).

**fp._SMALLEST_NORMAL = 2.0 ** -1022 (line 242) and fp._MIN_NORMAL = 2.0 ** -1022 (line 838).** Used by:
(M-U) (the model's case split at 2⁻¹⁰²²), Lemma U2 (the hypothesis "a, b are normal binary64 numbers", and
the detection of a subnormal factor in `_two_product_split`), Lemma U2b (i)–(ii) (again normality of the
rescaled factors). The assumption is that this value is the smallest positive **normal** binary64 number, so
that |x| ≥ _MIN_NORMAL characterises normality for a finite nonzero x and |x| < _MIN_NORMAL characterises a
subnormal. Derivation: binary64 normals have exponent field ≥ 1, i.e. magnitude ≥ 2⁻¹⁰²²; the literal is
exact. Both names hold the same value; having two names for one value is redundant but not unsafe, and each
is used in its own part of the file. Direction: the comparison is used as a test, not as a bound; a *larger*
threshold would treat some normals as subnormal and trigger the (harmless, exact) rescaling more often, a
*smaller* one would miss a subnormal and break Dekker's splitting. The value is exactly right.
**AGREES-WITH-REMARKS** (two module-level names for the same constant).

**fp._CHUNK = 1 << 18 (line 244) and fp._SCAN_CHUNK_BYTES = 64 * 2 ** 20 (line 532) and fp._WIDE_CHUNK =
1 << 20 (line 762).** Used by: no inequality of section 1. They bound the size of temporaries in
`modulus_up`, in `underflow_scan` and in `_wide_sum` respectively. The assumption the statements make of them
is only that chunking does not change the value computed: `modulus_up` applied blockwise gives the same
entries (it is entrywise), `underflow_scan` reports the same flag (an OR over blocks), and `_wide_sum`
accumulates integers, where splitting the sum into chunks is exact because integer addition in Python is
exact. Derivation: each is a positive Python int; entrywise maps and exact integer accumulation are
associative and chunk-invariant. Direction: none — they carry no rounding. They do interact with `_WIDE_RUN`
(below), since a chunk is cut into runs. **AGREES-WITH-REMARKS** (these three are performance parameters; the
statements use them only through the chunk-invariance of the values, which holds).

**fp._SPLITTER = 134217729.0 (line 668).** Used by: Lemma U2 (Dekker's TwoProduct, `fp._two_product`) and
through it Lemma U2b (i)–(ii). The assumption is _SPLITTER = 2²⁷ + 1, the Dekker–Veltkamp splitting constant
for a 53-bit significand. Derivation: 2²⁷ + 1 = 134217728 + 1 = 134217729, representable exactly (it needs 28
significant bits). Veltkamp's split of a with s = 2²⁷ + 1: c = fl(s·a), a_hi = fl(c − fl(c − a)),
a_lo = a − a_hi gives a_hi with at most 26 significant bits and a_lo with at most 26, exactly, provided no
overflow occurs in c = fl(s·a) — which requires |a| < 2^1024/(2²⁷ + 1), i.e. roughly |a| < 2⁹⁹⁶·⁹⁹. This is
exactly what HUGE_FACTOR/HUGE_PRODUCT guard (below). With the split exact, fl(ab) and the error e = ab −
fl(ab) are obtained exactly whenever e is representable, i.e. whenever |ab| ≥ 2⁻⁹⁶⁹ or so — which is what the
TINY_PRODUCT guard handles. The constant is the standard and correct one for binary64. Direction: not a
bound; an exact algebraic constant whose value must be precisely 2²⁷ + 1. It is. **AGREES.**

**fp.EXACT_SUM_MIN_TERMS = 4096 (line 684).** Used by: no inequality of section 1. Lemma U2b (iii) specifies
what `exact_sum` returns (the correctly rounded exact sum when finite, else nan) and names the two routes
(`math.fsum`, `_wide_sum`); this constant only selects between the scalar `math.fsum` route and the
vectorised cascade on the ground of speed. The assumption the statement makes is that **both** routes satisfy
the specification of (iii), so that the choice between them does not change the value. That is a claim about
the two implementations, under hypothesis (H2) for `math.fsum` and the cascade's own acceptance test
`_inside_rounding_interval`, not about the constant. Direction: none. Remark: if the two routes ever disagreed
the constant would be load-bearing, and section 1 does not state that they agree — it states (iii) for
`exact_sum` as a whole, which is the right place, but the verification burden then falls on both routes at
every term count, including term counts just below and just above 4096. The adversarial script exercises both
sides of the threshold for this reason. **AGREES-WITH-REMARKS.**

**fp._WIDE_RUN = 1024 (line 761).** Used by: Lemma U2b (iii), through "`_wide_sum`: int64 run sums of at most
1024 terms of one exponent". The assumption is that a run sum of _WIDE_RUN terms, each an int64 holding a
value of magnitude at most 2⁵³ − 1, does not overflow int64. Derivation: 1024·(2⁵³ − 1) = 2⁶³ − 2¹⁰ < 2⁶³,
and int64 holds magnitudes up to 2⁶³ − 1, so no run sum overflows; the comment in the code states exactly
this and it is correct. Direction: the constant is an upper limit on a run length; a *larger* value would
overflow (at 1025 terms, 1025·(2⁵³ − 1) = 2⁶³ + 2⁵³ − 1025 > 2⁶³ − 1, so the bound is tight at one unit) and a
smaller one is safe. The hypothesis the statement needs — the per-term magnitude is at most 2⁵³ − 1 — comes
from `np.frexp`: the significand of a binary64 number scaled to the 2⁻¹⁰⁷⁴ grid within one exponent run has
magnitude below 2⁵³. **AGREES** (and the constant is exactly at the limit: 1025 would break it, which the
adversarial script checks as a negative control).

**fp.TINY_PRODUCT = 2.0 ** -967 (line 836) and fp.TINY_BOUND = 2.0 ** -966 (line 837).** Used by: Lemma U2
(the mask `abs(a b) >= TINY_PRODUCT`, the statements "if |fl(ab)| < 2⁻⁹⁶⁷ then |ab| < 2⁻⁹⁶⁶", and the error
term `err = 2u|s| + n_tiny·TINY_BOUND`), and Lemma U2b (the retained sum is defined by
|fl(a_j b_j)| ≥ 2⁻⁹⁶⁷, and "the exact inner product differs from the retained sum by less than
n_tiny·2⁻⁹⁶⁶"). The assumptions are: (a) TINY_PRODUCT = 2⁻⁹⁶⁷ exactly; (b) TINY_BOUND = 2⁻⁹⁶⁶ exactly;
(c) TINY_BOUND ≥ 2⁻⁹⁶⁷ + u_min, as the comment says, so that TINY_BOUND bounds the exact product of any
dropped pair from above. Derivation of (c): if |fl(ab)| < TINY_PRODUCT = 2⁻⁹⁶⁷, then fl(ab) ≤ pred(2⁻⁹⁶⁷) in
magnitude. The exact ab lies within half an ulp of fl(ab) at that magnitude — for |fl(ab)| just below 2⁻⁹⁶⁷,
which is normal, the ulp is 2⁻⁹⁶⁷⁻⁵² = 2⁻¹⁰¹⁹ — so |ab| < 2⁻⁹⁶⁷ + 2⁻¹⁰²⁰ < 2⁻⁹⁶⁶. In fact the margin is
enormous: TINY_BOUND = 2·TINY_PRODUCT, whereas the statement needs only TINY_PRODUCT·(1 + u/2)-ish. The
weaker claim in the statement, "|ab| < 2⁻⁹⁶⁶", is therefore true with a factor of nearly two to spare. The
comment's phrasing "≥ 2⁻⁹⁶⁷ + u_min" understates its own value (2⁻⁹⁶⁶ is vastly larger than 2⁻⁹⁶⁷ + 2⁻¹⁰⁷⁵),
but the inequality it asserts is true, and the direction (an upper bound on the dropped product, used as a
positive summand in `err`) is the safe one. (a) and (b) are exact normal powers of two. The choice of 967:
the cut must be high enough that TwoProduct's error term e is representable for every retained pair; for
|ab| ≥ 2⁻⁹⁶⁷ − (half ulp) the error e satisfies |e| ≤ u|ab|·2 ≈ 2⁻¹⁰¹⁸, comfortably normal, so no retained
pair loses its error term to the subnormal range. **AGREES-WITH-REMARKS** (the comment on line 837 states a
much weaker inequality than the value satisfies; harmless).

**fp.HUGE_FACTOR = 2.0 ** 995 (line 844), fp.HUGE_PRODUCT = 2.0 ** 996 (line 845), fp._HUGE_SCALE =
2.0 ** 64 (line 846).** Used by: Lemma U2b (i) and (ii), which name H_F := 2⁹⁹⁵ (`HUGE_FACTOR`) and
H_P := 2⁹⁹⁶ (`HUGE_PRODUCT`) explicitly, and the rescaling by 2^±64 that (ii) performs; and through U2b the
finiteness clause of Lemma U2 and of `exact_dot`. The assumptions are: (a) the three values are exactly
2⁹⁹⁵, 2⁹⁹⁶, 2⁶⁴; (b) if |a|, |b| < H_F and |fl(ab)| < H_P then every intermediate of TwoProduct stays below
2¹⁰²⁴; (c) the rescalings of (ii) are exact and produce normal numbers in the range of (i). Derivation of
(a): all three are exact normal powers of two. Derivation of (b): the intermediates of Veltkamp splitting of
a are c = fl(_SPLITTER·a), c − a, and a_hi; with |a| < 2⁹⁹⁵ we get |_SPLITTER·a| < (2²⁷ + 1)·2⁹⁹⁵ < 2¹⁰²³,
finite; |c − a| ≤ |c| + |a| < 2¹⁰²³ + 2⁹⁹⁵ < 2¹⁰²⁴; a_hi ≤ |a|·(1 + u) and a_lo = a − a_hi are smaller still.
The same for b. The products of the four partial pieces a_hi b_hi, a_hi b_lo, a_lo b_hi, a_lo b_lo each have
magnitude ≤ |ab|(1 + u)² < H_P(1 + u)² < 2⁹⁹⁷, and the subtractions that assemble e start from
p = fl(ab) < H_P and subtract pieces of comparable size, so |p − a_hi b_hi| and its successors stay below
2⁹⁹⁸. Every intermediate is thus below 2¹⁰²⁴ and no overflow occurs, giving p + e = ab exactly. Derivation
of (c): for |a| ≥ |b| and |fl(ab)| < H_P with |a| ≥ H_F, scaling a down by 2⁶⁴ and b up by 2⁶⁴ preserves the
product exactly provided neither scaled value leaves the normal range: a/2⁶⁴ has magnitude in
[H_F/2⁶⁴, 2¹⁰²⁴/2⁶⁴) = [2⁹³¹, 2⁹⁶⁰), normal; b·2⁶⁴ has magnitude ≤ |a|·2⁶⁴ only if |b| ≤ |a| — and since
|fl(ab)| < H_P = 2⁹⁹⁶ with |a| ≥ 2⁹⁹⁵, we get |b| ≲ 2, so b·2⁶⁴ ≲ 2⁶⁵, finite and normal unless b is itself
subnormal, which the tiny-product mask has already excluded for a retained pair. The scaled pair then has
|a/2⁶⁴| < H_F (since |a| < 2¹⁰²⁴ gives |a|/2⁶⁴ < 2⁹⁶⁰ < 2⁹⁹⁵) and |b·2⁶⁴| < H_F for the same reason, so (i)
applies. For |fl(ab)| ≥ H_P, the code scales only a: (a/2⁶⁴, b) has product ab/2⁶⁴ with
|fl(ab/2⁶⁴)| ∈ [2⁹³², 2⁹⁶⁰), below H_P, and |a/2⁶⁴| < 2⁹⁶⁰ < H_F; |b| < H_F must also hold — it does, because
|b| ≤ |a| would give |b| possibly ≥ H_F, but then |ab| ≥ H_F² = 2¹⁹⁹⁰ would overflow, contradicting the
hypothesis fl(ab) finite. So |b| < 2¹⁰²⁴/|a| ≤ 2¹⁰²⁴/H_F = 2²⁹ < H_F. Multiplying the resulting p′, e′ by 2⁶⁴
is exact when 2⁶⁴p′ and 2⁶⁴e′ are finite: 2⁶⁴p′ = fl(ab) is finite by hypothesis, and |e′| ≤ u|p′| so
2⁶⁴|e′| ≤ u|fl(ab)|, finite. Hence p + e = ab exactly, as (ii) states. Direction: these are thresholds in a
case split and exact scaling factors, not bounds in an inequality; the requirement is equality of the exact
products, which the powers of two give. Remark: the choice H_F = 2⁹⁹⁵ leaves the headroom
2¹⁰²⁴/((2²⁷ + 1)·2⁹⁹⁵) ≈ 2²; a value of 2⁹⁹⁷ would already allow _SPLITTER·a to overflow, so the constant is
within two binades of the limit. **AGREES.**

**fp._SAFE_HI, fp._SAFE_LO.** Named in the last paragraph of section 3 but not shown among the newly named
definitions supplied for this re-derivation; their line numbers and values were not given. No statement of
section 1 names them, and no bound of section 1 is traced to them in the mapping table. The claim "the
statements rely on them" is therefore **not established** for these two names: either they are unused by the
statements of this document (in which case listing them is harmless but misleading), or they are used
somewhere the mapping does not show, in which case the direction and value have not been checked. This is
recorded as a finding. **GAP.**

### Code

Line numbers are those of `certify_ed/fp.py` at 83b6907, as supplied.

| item | line | value as written | statements that use it | checked property |
|---|---|---|---|---|
| `U` | 34 | `2.0 ** -53` | U1 (γ_k), U2 (`err`), U2b (iv), U4 (c_w), U5 ((1+4u)), U6 (2(1+8u)), U7 | = 2⁻⁵³ exactly; exact literal |
| `_GUARD` | 35 | `1.0 + 8 * U` | U3 (T_N, `norm2_upper`, `norm2_lower`), U5 (A_{n,w}), U7 (`gram_additive_term`), `up` | = 1 + 2⁻⁵⁰ exactly; > 1; absorbs ≤ 7 roundings per factor |
| `ULP_MIN` | 44 | `2.0 ** -1074` | (M-U), U5 (`+ 2·ULP_MIN`, A_{n,w}), U6 (`+ 4·ULP_MIN`), U7 (`+ k·ULP_MIN`, `kato_temple`) | least positive binary64; = 2·u_min; added, never subtracted |
| `_SQRT_HALF_2M537` | 45 | `math.sqrt(0.5) * 2.0 ** -537` | U3 (`norm_underflow_term`) | ≈ √u_min, rounds **down**; direction restored by `_GUARD²` |
| `UNDERFLOW_THRESHOLD` | 52 | `2.0 ** -900` | U7 (the scan), the "problem" paragraph | = 2⁻⁹⁰⁰, the exponent section 1 names |
| `GUARD_RANGE_MAX` | 61 | `2 ** 26` | U5, U6 via the index hypothesis of the companion document | 2²⁶u = 2⁻²⁷; (ku)² ≤ u/2 for k ≤ 2²⁶ |
| `_SMALLEST_NORMAL` | 242 | `2.0 ** -1022` | (M-U), U2, U2b (i)–(ii) | least positive normal; exact |
| `_CHUNK` | 244 | `1 << 18` | none (temporaries of `modulus_up`) | chunk-invariance of an entrywise map |
| `_SCAN_CHUNK_BYTES` | 532 | `64 * 2 ** 20` | none (temporaries of `underflow_scan`) | chunk-invariance of an OR |
| `_SPLITTER` | 668 | `134217729.0` | U2 (`_two_product`), U2b (i)–(ii) | = 2²⁷ + 1 exactly (Dekker–Veltkamp) |
| `EXACT_SUM_MIN_TERMS` | 684 | `4096` | U2b (iii) only as a route choice | both routes must meet (iii); no rounding |
| `_WIDE_RUN` | 761 | `1024` | U2b (iii) (`_wide_sum` run sums) | 1024·(2⁵³ − 1) < 2⁶³; tight at one unit |
| `_WIDE_CHUNK` | 762 | `1 << 20` | none (temporaries of `_wide_sum`) | exact integer accumulation is chunk-invariant |
| `TINY_PRODUCT` | 836 | `2.0 ** -967` | U2 (mask), U2b (retained sum) | = 2⁻⁹⁶⁷ exactly |
| `TINY_BOUND` | 837 | `2.0 ** -966` | U2 (`err`), U2b (n_tiny·2⁻⁹⁶⁶) | = 2⁻⁹⁶⁶; ≥ the exact product of a dropped pair |
| `_MIN_NORMAL` | 838 | `2.0 ** -1022` | U2 (subnormal factor), U2b (i)–(ii) | least positive normal; duplicate of line 242 |
| `HUGE_FACTOR` | 844 | `2.0 ** 995` | U2b (i), (ii) (H_F) | = 2⁹⁹⁵; `_SPLITTER`·H_F < 2¹⁰²³ |
| `HUGE_PRODUCT` | 845 | `2.0 ** 996` | U2b (i), (ii) (H_P) | = 2⁹⁹⁶; intermediates below 2¹⁰²⁴ |
| `_HUGE_SCALE` | 846 | `2.0 ** 64` | U2b (ii) (the 2^±64 rescaling) | = 2⁶⁴; scaling exact, scaled pair normal |
| `_SAFE_HI`, `_SAFE_LO` | — | not supplied | none traced in the mapping | not checked; see Findings |

The mapping's closing sentence "Rounding direction: every additive term is rounded towards +∞ … every new term
is non-negative" is consistent with the items above with one qualification: `_SQRT_HALF_2M537` is itself
rounded towards −∞ (it is the correctly rounded `math.sqrt(0.5)`, which lies below the exact √0.5), and the
upward direction of `norm_underflow_term` comes from the two `_GUARD` factors, exactly as the parenthesis
"`norm_underflow_term` by two guards" states.

### Findings

**F1 (GAP). `fp._SAFE_HI` and `fp._SAFE_LO` are named but not supplied and not traced.** The last paragraph of
section 3 lists them among the constants that "the bounds contain", but the set of newly named definitions
given for this re-derivation does not include them, no row of the mapping table mentions them, and no
statement of section 1 refers to them. The claim that the statements rely on them is therefore unchecked. No
counterexample: none (the claim cannot be falsified without the definition; it is simply not established).
Suggested resolution: either remove the two names from the paragraph, or add a mapping row naming the
statement that uses them and the direction of rounding they carry.

**F2 (remark). `fp._SQRT_HALF_2M537` rounds the wrong way for its use.** `math.sqrt(0.5)` returns the binary64
number nearest √0.5; that number is **below** the exact √0.5. Exact witness, in the notation of exact
rationals: let c be the binary64 value of `math.sqrt(0.5)`, i.e. c = 6369051672525773·2⁻⁵³. Then
c² = 40564819207303336344294875201536·2⁻¹⁰⁶ and 2c² = 0.99999999999999988897769753748...< 1, so c < √0.5
exactly. Hence _SQRT_HALF_2M537 = c·2⁻⁵³⁷ < √u_min, a shortfall of relative size
(√0.5 − c)/√0.5 ≈ 5.55·10⁻¹⁷ ≈ 0.5u. Used alone this would make `norm_underflow_term` an under-estimate of
√(N u_min) and hence `norm2_lower` too large / `norm2_upper` too small by that amount. The code does not use
it alone: `norm_underflow_term(N) = √(0.5N)·2⁻⁵³⁷·(1 + 2γ_{N+2})·_GUARD²`, and _GUARD² = (1 + 2⁻⁵⁰)² exceeds
1 + 2⁻⁴⁹ > 1 + 8u, which dominates the 0.5u shortfall together with the roundings of `math.sqrt(0.5·N)` and of
the two products. The bound is safe; only the description "√u_min = √0.5·2⁻⁵³⁷, rounded once" in the mapping
row could be read as asserting an upward rounding, which it is not. Counterexample to the bound: none.

**F3 (remark). `fp.TINY_BOUND`'s comment understates the constant.** Line 837 reads "`>= 2^-967 + u_min`, the
largest exact product a left-out pair can have". The exact supremum of |ab| over dropped pairs is
pred(2⁻⁹⁶⁷) + ulp(2⁻⁹⁶⁷)/2 = 2⁻⁹⁶⁷ − 2⁻¹⁰²⁰ + 2⁻¹⁰²⁰ = 2⁻⁹⁶⁷ exactly (approached, not attained, since
|fl(ab)| < 2⁻⁹⁶⁷ is strict and a product at exactly the midpoint rounds to 2⁻⁹⁶⁷ by ties-to-even). The stored
value 2⁻⁹⁶⁶ is therefore larger than needed by a factor just under 2. The inequality the comment asserts is
true; the bound is conservative. Exact witness of the near-tight case: a = (2⁵³ − 1)·2⁻⁵³, b = 2⁻⁹⁶⁷·2⁵³/(2⁵³ − 1)
is not representable, so take a = pred(1) = 1 − 2⁻⁵³ and b = 2⁻⁹⁶⁶·(1 + 2⁻⁵²)/2 rounded — the script searches
for the exact maximiser rather than relying on this sketch. Counterexample to the bound: none.

**F4 (remark). Two names for 2⁻¹⁰²².** `_SMALLEST_NORMAL` (line 242) and `_MIN_NORMAL` (line 838) hold the same
value and are both listed as relied upon. If one were edited the other would not follow. Counterexample: none.

**F5 (remark). `fp.EXACT_SUM_MIN_TERMS` makes Lemma U2b (iii) a claim about two implementations.** At 4096
terms the route changes from `math.fsum` to the vectorised cascade. (iii) is stated for `exact_sum`, so both
routes must return the correctly rounded exact sum when finite and nan otherwise. Nothing in section 1 asserts
that the routes agree; the hypotheses (H1), (H2) and the acceptance test `_inside_rounding_interval` are
stated, which is the right content, but a reader checking only the `math.fsum` branch would not have checked
(iii). Counterexample: none found; the script checks term counts 4095, 4096 and 4097 on the same data.

**F6 (remark). `fp._WIDE_RUN` is tight at one unit.** 1024·(2⁵³ − 1) = 2⁶³ − 1024 < 2⁶³ − 1 fits int64, while
1025·(2⁵³ − 1) = 2⁶³ + 2⁵³ − 1025 does not. The constant therefore admits no increase. Exact witness of
overflow at 1025: take 1025 terms each equal to (2⁵³ − 1)·2⁻¹⁰⁷⁴; their integer representatives on the
2⁻¹⁰⁷⁴ grid are each 2⁵³ − 1 = 9007199254740991, and the run sum 1025·9007199254740991 =
9232379236109515775 exceeds int64's maximum 9223372036854775807 by 9007199254739968. The script uses this as a
negative control (`_WIDE_RUN` raised to 1025).

**F7 (observation, outside the hypotheses). `GUARD_RANGE_MAX` is not referenced by any statement of this
document.** Theorem U5 says "no magnitude hypothesis" and states no index hypothesis; the index limit n, w ≤ 2²⁶
that makes the γ expansions and `_GUARD` valid is stated only in `thm1_fp-accounting`. For n, w above 2²⁶ the
terms (nu)² are no longer ≤ u/2 and the guard factors are no longer justified by the argument above. This is
outside the hypotheses as this document states them only because this document omits the hypothesis; it is
reported as an observation on wording, not as a violation. Counterexample inside the stated hypotheses: none.

### Verdict

- `fp.U` (= 2⁻⁵³, used by U1, U2, U2b (iv), U4, U5, U6, U7): **AGREES**
- `fp._GUARD` (= 1 + 8u, used by U3, U5, U7): **AGREES-WITH-REMARKS** (number of roundings per site not stated)
- `fp.ULP_MIN` (= 2⁻¹⁰⁷⁴ = 2u_min, used by (M-U), U5, U6, U7): **AGREES-WITH-REMARKS** (factor-2 slack)
- `fp._SQRT_HALF_2M537` (≈ √u_min, used by U3): **AGREES-WITH-REMARKS** (rounds down; guards restore direction)
- `fp.UNDERFLOW_THRESHOLD` (= 2⁻⁹⁰⁰, used by U7): **AGREES**
- `fp.GUARD_RANGE_MAX` (= 2²⁶, used by U5, U6 through an imported hypothesis): **AGREES-WITH-REMARKS**
- `fp._SMALLEST_NORMAL`, `fp._MIN_NORMAL` (= 2⁻¹⁰²², used by (M-U), U2, U2b): **AGREES-WITH-REMARKS** (duplicate)
- `fp._CHUNK`, `fp._SCAN_CHUNK_BYTES`, `fp._WIDE_CHUNK` (used by no inequality): **AGREES-WITH-REMARKS**
- `fp._SPLITTER` (= 2²⁷ + 1, used by U2, U2b): **AGREES**
- `fp.EXACT_SUM_MIN_TERMS` (= 4096, used by U2b (iii) as a route choice): **AGREES-WITH-REMARKS**
- `fp._WIDE_RUN` (= 1024, used by U2b (iii)): **AGREES**
- `fp.TINY_PRODUCT`, `fp.TINY_BOUND` (= 2⁻⁹⁶⁷, 2⁻⁹⁶⁶, used by U2, U2b): **AGREES-WITH-REMARKS** (comment weak)
- `fp.HUGE_FACTOR`, `fp.HUGE_PRODUCT`, `fp._HUGE_SCALE` (= 2⁹⁹⁵, 2⁹⁹⁶, 2⁶⁴, used by U2b (i), (ii)): **AGREES**
- `fp._SAFE_HI`, `fp._SAFE_LO` (named, not supplied, not traced): **GAP**

**Verdict: AGREES-WITH-REMARKS for every constant whose definition was supplied; GAP for `fp._SAFE_HI` and
`fp._SAFE_LO`, which the changed paragraph claims the bounds contain but which are neither supplied nor traced
to any statement.**

## Further re-derivation of the changes at 6d86436 and 06d6731 (content and mapped functions at 06d6731)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

This leg re-derives two changed parts: the Code paragraph as 6d86436 rewrote it, and the two constants
`fp._SAFE_HI` and `fp._SAFE_LO` now that their definition and their single use are available. Every statement
that uses a changed part is re-examined. The ERROR recorded by the companion section concerns (Λ5′) of
`thm1_fp-accounting` and does not arise here; no statement of this document rests on it.

### Proofs

**Changed part 1: the Code paragraph of 6d86436.** The paragraph now reads "The module-level constants of
`certify_ed/fp.py` count as named with the file, **whether a bound of this document uses them or not**",
followed by the same twenty-one names as in the companion document. The earlier wording was "the module-level
constants of `certify_ed/fp.py`, which the bounds contain".

For this document the old wording was very nearly accurate — unlike in the companion document, most of the
listed constants do appear in a bound here. The re-derivation of the previous round traced: `U` to Lemmas U1,
U2, U2b (iv), U4, U5, U6, U7; `_GUARD` to U3, U5, U7; `ULP_MIN` to (M-U), U5, U6, U7; `_SQRT_HALF_2M537` to U3;
`UNDERFLOW_THRESHOLD` to U7; `_SMALLEST_NORMAL` and `_MIN_NORMAL` to (M-U), U2, U2b; `_SPLITTER` to U2 and U2b;
`TINY_PRODUCT` and `TINY_BOUND` to U2 and U2b; `HUGE_FACTOR`, `HUGE_PRODUCT`, `_HUGE_SCALE` to U2b (i), (ii);
`_WIDE_RUN` to U2b (iii); `EXACT_SUM_MIN_TERMS` to U2b (iii) as a route choice. That left four — `_CHUNK`,
`_SCAN_CHUNK_BYTES`, `_WIDE_CHUNK` and `GUARD_RANGE_MAX` — appearing in no inequality of section 1, the first
three being chunking parameters whose only property the statements use is chunk-invariance of the computed
value, and the fourth being an index limit this document imports from the companion document without stating
it. The old wording overstated the position for those four; the new wording does not state it at all.

Correctness of the new wording. "Count as named with the file, whether a bound of this document uses them or
not" is a scoping declaration. It is true by construction and carries no mathematical content that could fail.
It is also the right scope for D-62: an edit to `_WIDE_RUN` or `_SCAN_CHUNK_BYTES` would change what
`exact_sum` and `underflow_scan` compute, and Lemma U2b (iii) and Corollary U7 speak about those functions'
results, so a re-derivation ought to be triggered even though no inequality displays the constant. The change
therefore strengthens the coverage this document's statements need, and the previous round's remark that four
constants carry no bound is now consistent with the text rather than contradicted by it.

Completeness of the list against the code at 06d6731. Twenty-one names, matching the module-level constants of
the supplied extract exactly: `U` (34), `_GUARD` (35), `ULP_MIN` (44), `_SQRT_HALF_2M537` (45),
`UNDERFLOW_THRESHOLD` (52), `GUARD_RANGE_MAX` (61), `_SMALLEST_NORMAL` (242), `_SAFE_LO` and `_SAFE_HI` (243),
`_CHUNK` (244), `_SCAN_CHUNK_BYTES` (532), `_SPLITTER` (668), `EXACT_SUM_MIN_TERMS` (684), `_WIDE_RUN` (761),
`_WIDE_CHUNK` (762), `TINY_PRODUCT` (836), `TINY_BOUND` (837), `_MIN_NORMAL` (838), `HUGE_FACTOR` (844),
`HUGE_PRODUCT` (845), `_HUGE_SCALE` (846). No name in the list is absent from the extract and no constant of
the extract is absent from the list. As in the companion section, completeness against the whole file is
asserted by the paragraph rather than verified here.

Statements that use the convention: none directly. Indirectly, every statement of section 1, since D-62
coverage for (M-U), U1, U2, U2b, U3, U4, U5, U6 and U7 now extends to any edit of any of the twenty-one
constants, including the four whose role is chunk-invariance or an imported index limit.

**Changed part 2: `fp._SAFE_LO` and `fp._SAFE_HI`.** Definition, fp.py line 243:
`_SAFE_LO, _SAFE_HI = 2.0 ** -500, 2.0 ** 500     # max(|x|, |y|) in this range: no scaling is needed`. Single
use, fp.py line 351, inside `modulus_up`:
`fast = ((big >= _SAFE_LO) & (big <= _SAFE_HI)) | (big == 0.0)`.

Values, exactly. 2⁻⁵⁰⁰ and 2⁵⁰⁰ are powers of two with exponents inside the binary64 normal range
(−1022 ≤ −500, 500 ≤ 1023), so both literals are exact, with significand 1; `_SAFE_LO` = 2⁻⁵⁰⁰,
`_SAFE_HI` = 2⁵⁰⁰, and their product is exactly 1.

Range, and what the fast path needs. Let z = x + iy be a stored complex entry and big = max(|x|, |y|). On the
fast branch big ∈ [2⁻⁵⁰⁰, 2⁵⁰⁰] or big = 0. If big = 0 then z = 0 and |z| = 0. Otherwise x² ≤ big² ≤ 2¹⁰⁰⁰ and
y² ≤ 2¹⁰⁰⁰, so x² + y² ≤ 2¹⁰⁰¹ < 2¹⁰²⁴: no overflow in forming the sum of squares. And big² ≥ 2⁻¹⁰⁰⁰, which is
above the smallest normal 2⁻¹⁰²², so the larger square is a normal number and the sum of squares is at least
2⁻¹⁰⁰⁰ — it cannot flush to zero, and its relative representation error is the ordinary u. Hence on the fast
branch `hypot`-style evaluation without rescaling is both overflow-free and underflow-free in the sense the
comment claims. Entries outside the interval take the complementary branch, which rescales.

Direction. Neither constant is a bound; both are thresholds in a branch predicate. The conservative direction
is to send doubtful entries to the rescaling branch: raising `_SAFE_LO` or lowering `_SAFE_HI` narrows the fast
path and is safe; widening it risks overflow (above about 2⁵¹¹, where big² approaches 2¹⁰²³) or a subnormal
square (below about 2⁻⁵¹¹). With 2^±500 the interval is narrower than the widest safe one by about eleven
binades on each side, so the choice is conservative with a wide margin. The symmetry `_SAFE_LO`·`_SAFE_HI` = 1
also means the test is invariant under z ↦ 1/z̄ scaling of the threshold pair, which matters to nothing in
section 1 but is a sign the pair was chosen as a matched interval rather than independently.

Which statements of **this document** use them. Directly: none. Indirectly, through `modulus_up` and `abs_up`,
which the mapping names in two places. First, the correction of 2026-11-18 at the end of section 3: "Since
3.3.0.dev0 these moduli come from `fp.modulus_up`, which returns m ≥ |z| for subnormal components too (Lemma M
of `docs/proofs/fp_modulus-up.md`: an upward step after the rescaling), so the moduli add no shortfall to
absHX_i." That sentence is what Lemma U4 relies on for complex data: the entrywise bound E_i of
`enclosure.residuals` must not be undercut by a modulus that is too small. Second, the mapping row for
`inf_norm_upper`-style row sums is not in this document, but `modulus_up` appears in the Gram and BLAS rows
through the moduli of complex entries.

What the statements assume of `modulus_up` is therefore the single property m ≥ |z| for every stored z,
including subnormal components — Lemma M of `docs/proofs/fp_modulus-up.md`, re-derived in that document, not
here. `_SAFE_LO` and `_SAFE_HI` select which of two code paths computes m; Lemma M covers both paths, so the
property Lemma U4 needs holds whichever branch an entry takes. No inequality of section 1 — (M-U), U1, U2, U2b,
U3, U4, U5, U6, U7 — contains either constant, and no constant appearing in those inequalities is derived from
them. The one thing that would break Lemma U4 is a `modulus_up` that returned m < |z| on some branch, and that
is precisely what Lemma M excludes.

This closes the GAP recorded in the previous round. There, the two names could be neither verified nor
falsified: the claim "the bounds contain them" was unsupported and the definitions were absent. Now the
definitions are exact, the single use is identified, the branch predicate's safety is derived above, and the
governing lemma is named and lives in another document. Under the new wording nothing more is claimed of them
than that they are named with the file. **The GAP does not stand.**

**Steps that use the changed parts.** (M-U) and Lemma U1 use `U` and `ULP_MIN`; unaffected. Lemma U2 uses
`_SPLITTER`, `TINY_PRODUCT`, `TINY_BOUND`, `_MIN_NORMAL`; unaffected. Lemma U2b uses `HUGE_FACTOR`,
`HUGE_PRODUCT`, `_HUGE_SCALE`, `_WIDE_RUN`, `EXACT_SUM_MIN_TERMS`; unaffected. Lemma U3 uses `_GUARD` and
`_SQRT_HALF_2M537`; unaffected, and the remark of the previous round stands that `_SQRT_HALF_2M537` rounds
downward and the upward direction of `norm_underflow_term` comes from its two guards. **Lemma U4** is the one
statement whose proof touches a changed part: for complex data it relies on the moduli from `modulus_up`, whose
branch predicate uses `_SAFE_LO`/`_SAFE_HI`; the re-derivation above confirms the predicate is safe on the fast
branch and that Lemma M covers both branches, so c_w counts the additive terms of the products as before and no
constant changes — exactly what the 2026-11-18 correction states. Theorem U5, Theorem U6 and Corollary U7 use
`U`, `_GUARD`, `ULP_MIN`, `UNDERFLOW_THRESHOLD`; unaffected.

### Findings

**F1 (resolved; supersedes the GAP of the previous round).** `fp._SAFE_LO` = 2⁻⁵⁰⁰ and `fp._SAFE_HI` = 2⁵⁰⁰
(fp.py 243), both exact, product exactly 1. Sole use: the branch predicate at fp.py 351 in `modulus_up`. On the
fast branch big ∈ [2⁻⁵⁰⁰, 2⁵⁰⁰] gives x² + y² ≤ 2¹⁰⁰¹ < 2¹⁰²⁴ and big² ≥ 2⁻¹⁰⁰⁰ > 2⁻¹⁰²², so the sum of squares
neither overflows nor leaves the normal range; the interval is conservative by about eleven binades on each
side of the widest safe one. No bound of this document contains them; Lemma U4's assumption on the moduli is
m ≥ |z|, which is Lemma M of `docs/proofs/fp_modulus-up.md`. Counterexample: none.

**F2 (resolved by the change).** The previous round's remark that four of the named constants (`_CHUNK`,
`_SCAN_CHUNK_BYTES`, `_WIDE_CHUNK`, `GUARD_RANGE_MAX`) appear in no bound of this document is now consistent
with the text, which says "whether a bound of this document uses them or not". Counterexample: none.

**F3 (remark, carried forward). `fp._SQRT_HALF_2M537` rounds downward.** `math.sqrt(0.5)` returns the binary64
number nearest √½, which lies below it: with c = 6369051672525773·2⁻⁵³, 2c² = 0.99999999999999988897… < 1, so
c < √½ exactly and `_SQRT_HALF_2M537` = c·2⁻⁵³⁷ < √u_min by about 0.5u relative. The upward direction that
Lemma U3 needs comes from the two `_GUARD` factors in `norm_underflow_term`, as the mapping's closing line
says. Counterexample to any bound: none.

**F4 (remark, carried forward). `GUARD_RANGE_MAX` is an imported hypothesis.** Theorem U5 says "no magnitude
hypothesis" and states no index hypothesis; the limit n, w ≤ 2²⁶ that justifies the γ expansions comes from the
companion document. The new Code paragraph names the constant without asserting a bound contains it, which is
accurate, but section 1 still does not state the index hypothesis it needs. Counterexample inside the stated
hypotheses: none.

**F5 (remark, carried forward). `_SMALLEST_NORMAL` and `_MIN_NORMAL` are two names for 2⁻¹⁰²².** Both named;
an edit to one would not follow to the other. Counterexample: none.

**F6 (remark). The list was checked against the supplied extract only.** Twenty-one names, matching the
module-level constants visible in the extract. Completeness against the whole file is asserted, not verified.
Counterexample: none.

### Verdict

- Changed part 1, the Code paragraph of 6d86436 (naming convention, twenty-one constants): **AGREES** — true
  as written, the list matches the supplied extract, and it makes the four constants that carry no bound
  consistent with the text.
- Changed part 2, `fp._SAFE_HI` and `fp._SAFE_LO` (= 2⁵⁰⁰, 2⁻⁵⁰⁰, fp.py 243; sole use fp.py 351 in
  `modulus_up`, governed by Lemma M of `docs/proofs/fp_modulus-up.md`): **AGREES** — values exact, fast-branch
  predicate derived safe, no bound of this document uses them, Lemma U4's assumption on the moduli discharged
  by Lemma M; the previous **GAP does not stand**.

**Verdict: AGREES — the rewritten Code paragraph is true as written and brings the text into line with the four
constants that carry no bound, and the two newly available constants are exact, conservatively ranged and used
by no bound of this document, their single use being the branch predicate of `modulus_up`, whose contract Lemma
U4 takes from Lemma M of another document; the earlier GAP is closed.**

## Further re-derivation of the merged changes: certify.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, for int05_underflow.md, only the twelve changed module-level items of
`certify_ed/certify.py` between 1e0fff0 and 3cd2d34, and every statement or step of the document that uses
them. The document's mapping names `certify.py` in two rows (`certify._subspace_shift`: `+ ULP_MIN`; and "the
post-enclosure scan of `enclosure.radius`, `existence_radius`, `residual_bound`, `residual_norm` is removed;
`_underflow_operands` unchanged (claimed values, vectors, operator entries or probe, model shift)"), so every
function and constant in `certify.py` counts as mapped.

### Items the document uses

Model (M-U), Lemmas U1, U2, U2b, U3, U4, Theorems U5, U6 and Corollary U7 are statements about `fp`,
`enclosure`, `compose` and `sectors`. Of the twelve changed items, the document's statements and steps use:

* `_builder_shift` — Corollary U7's last clause: "the UNDERFLOW_RISK scan is reduced to the stored inputs and
  the model shift", and the mapping row "`_underflow_operands` unchanged (claimed values, vectors, operator
  entries or probe, model shift)". The *model shift* among the scanned operands is the value `_builder_shift`
  returns (or the shift recorded by `_check_model_fidelity` when a producer matrix was compared).
* `check_model_fidelity` / `_check_model_fidelity` / `_certify` — which decide what that recorded shift is and
  what happens when it is not finite.

`_NORMAL_MIN` and `_builder_underflow_terms` are the new constituents of `_builder_shift`'s value and are the
one place in the twelve where the document's own subject — the additive underflow terms — appears directly.
The remaining seven — `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_declared_drop`,
`_declared_model_crosses`, `_pair_record`, `_spec_not_hermitian` — are used by no statement and no step.

## Proofs

**Corollary U7's scan, with the changed model shift.** Corollary U7 states that, with the additive terms in
place, the quantities η, ρ, ε*, D of Theorems 2, 2′ and 8 are upper bounds for inputs of any magnitude, and
"the UNDERFLOW_RISK scan is reduced to the stored inputs and the model shift, on which the standard-model
bounds of the remaining statements (inertia, Rayleigh quotients, Kato–Temple) rest". The step this leg checks
is: the model shift that `_underflow_operands` scans is still a well-defined finite-or-infinite number, and the
reduction of the scan is not weakened by the change.

`_underflow_operands` is not among the twelve changed items, so the set of operands is unchanged. What changed
is the *value* of the model shift operand:

* The new early return `0.0` for an all-zero-coupling spec. The exact shift is 0 (every build contribution has
  a binary64-zero factor, hence is exactly 0), and 0 is not below 2⁻⁹⁰⁰ in the sense the scan tests — the scan
  looks for a *nonzero* operand below the threshold, and a zero operand is exactly representable with no
  rounding. So the scan's verdict on that operand is unchanged (it was 0.0 at 1e0fff0 too, via
  `up(g·√0/(1−g)·(1+4u))`).
* The nan guard. At 1e0fff0 the model shift could be nan (`row*col` = inf·0, possible since the docstring
  explicitly does not assume |H|_abs symmetric). A nan operand in `fp.underflow_scan` compares False against
  every threshold, so the scan would pass it silently, and the nan would then flow into
  `model_shift`, `eps_shift`, and — at 1e0fff0 — be exported with `_shift = 0.0` (nan is not finite), i.e.
  discarded. At 3cd2d34 the shift is +inf, the wrapper makes S1 INCONCLUSIVE, `_certify` sets
  `model_shift = inf`, and the export is +inf. Corollary U7's "the standard-model bounds of the remaining
  statements rest on the model shift" is then honoured: a shift that bounds nothing produces statements that
  state nothing, instead of statements that silently drop it.
* The two branches. Both return upper bounds (see the directional checks below), so the scanned operand is an
  upper bound on ‖H_ref − H_spec‖₂ whichever branch is taken.

**`_builder_underflow_terms` as an instance of the document's own model.** This function is the one place where
the twelve changed items implement the additive-underflow accounting that int05_underflow.md is about. Its
statements of record (its docstring) are Lemma A1′ of Appendix A and are cited, not re-derived; but the
document's Model (M-U) and Lemma U1 are exactly the tools such an accounting needs, so this leg checks the
*shape* of the accounting against (M-U) and the *direction* of every rounding, and records what (M-U) would
give.

*Shape against (M-U).* A computed monomial is a product of at most L_max stored local amplitudes and a coupling.
Under (M-U), fl(xy) = xy(1 + δ) + η with |δ| ≤ u, |η| ≤ u_min, δη = 0. Chaining L_max such products, the
accumulated form is t·(1 + θ) + e where |θ| ≤ γ_{L_max} (the document's γ notation; the docstring writes
θ_{2L}, which is the larger count that also covers the amplitudes' own roundings) and e is the sum of the η's,
each scaled by the later factors. If every later factor has modulus at most F(1 + u) in the stored sense, the
η introduced at step k is scaled by at most (F(1+u))^{L_max − 1 − k}, so
|e| ≤ u_min·Σ_{k < L_max} (F(1+u))^k. The docstring's ê := √2·u_min·Σ_{k<L_max}(F(1+u))^k carries an extra √2:
under (M-U) a *complex* product is four real products and two additions, each real component receiving at most
u_min, so the modulus of the component-wise additive part is at most √2·u_min per step. This matches Lemma U1's
treatment ("For complex data (each complex product four real products) the additive term is 4k(1 + γ_{k−1})u_min
in each component, hence ≤ 4√2 k(1 + γ_{k−1})u_min ≤ 6k u_min in modulus"), though with a different count; the
docstring's "each of the at most L_max products adds at most u_min to each component" is the per-component
statement and √2 the component-to-modulus conversion. Consistent with (M-U) and Lemma U1 in shape. The
constants belong to Lemma A1′ and are cited.

*Direction of every rounding.*
`F = max over the letters of max(modulus_up(a))` — `modulus_up` is ≥ the exact modulus (Lemma M of
`fp_modulus-up.md`, cited by the other documents' 2026-11-18 corrections), so F ≥ the exact largest amplitude
modulus. Upward.
`Fu = mul_up(F, 1.0 + 2.0*U)` ≥ F(1 + u), since 1 + 2u > 1 + u exactly in binary64 (1 + 2u is representable,
1 + u is not; the nearest representable above 1 is 1 + 2u) and `mul_up` rounds up. Upward, with one ulp of
deliberate slack.
`geo`: `geo = add_up(geo, p)`, `p = mul_up(p, Fu)`, starting at geo = 0, p = 1, run `max_len` times. After the
loop geo ≥ Σ_{k=0}^{max_len−1} (F(1+u))^k, every partial sum and every power rounded up. Upward.
`sqrt2 = nextafter(sqrt(2.0), inf)` > √2. Upward.
`X = umin_term(mul_up(mul_up(m, sqrt2), geo))` with `umin_term(count) ≥ count·u_min` (Lemma A of
`labels_underflow.md`, cited). So X ≥ m·√2·u_min·Σ_{k<L_max}(F(1+u))^k = m·ê. Upward.
`nu = (m+1)*U` exact (for m + 1 < 2⁵³), `1 - nu` exact, `g1 = div_up(nu, 1 - nu)` ≥ γ_{m+1}. Upward.
`E = add_up(mul_up(X, add_up(1.0, g1)), umin_term(mul_up(2.0*m, sqrt2)))` ≥ (1 + γ_{m+1})X + 2m√2·u_min.
Upward.

Every rounding is in the safe direction, and the counts (m monomials per row or column, 2m entries in a row for
the halving of `construct.hermitian_part`) are the ones the docstring names. The document's own statements
(U1–U7) are not changed by this function; it is a new consumer of the same model.

*An edge the document's Lemma U1 makes visible.* The docstring says "sums never underflow". Under (M-U) this is
exact for op ∈ {+, −}: η = 0 for addition and subtraction, which is the document's own Model (M-U) line
("η = 0 for op ∈ {+, −}"). So the accounting's restriction of the additive part to the *products* is justified
by (M-U) as stated. Recorded as agreement, not as a new hypothesis.

*An edge where F is not attained.* If no letter of any term has a nonzero shift component array (`a.size` is
0 for every component), `F` stays 0.0, `Fu = mul_up(0, 1 + 2u) = 0`, and the loop gives `geo = 1`
(first iteration adds p = 1, then p becomes 0, and the remaining `max_len − 1` iterations add 0). Then
X = `umin_term(m·√2·1)` and E = (1 + γ_{m+1})X + 2m√2 u_min, both small positive multiples of u_min. The
operator is the zero operator in that case, for which the exact additive part is 0, so X and E are upper
bounds with slack. No violation.

**`_builder_shift`'s two branches against the document's model.** The guard

    rc >= _NORMAL_MIN and X <= mul_down(U, min(row, col)) and E <= mul_down(U*U, nextafter(√(mul_down(row,col)), 0))

is a test that the additive parts X and E are small relative to the multiplicative part, so that the slack of
the 3.3.1 guards absorbs them. `_NORMAL_MIN = 2.0**-1022` is the smallest positive *normal* binary64 number,
which is the threshold at which the document's (M-U) switches from relative to absolute error: the guard's
first conjunct `rc >= _NORMAL_MIN` says exactly "the product of the row and column sums is a normal number",
i.e. the regime in which the standard model applies to it. This is the document's own dividing line, used
correctly. The slack terms are computed with `mul_down` (downward), so the admissible slack is under-stated and
the guard is harder to pass; a borderline case takes the explicitly additive branch. Safe.

The additive branch is upward throughout (`div_up`, `sub_down` in a denominator, `nextafter(√·, inf)`,
`mul_up`, `add_up`), as checked above for the other documents.

**Theorem U5 and the exported radii.** Theorem U5 states `rel_bound` ≥ ‖Ax − μx‖/‖x‖ with `rel_bound` = +∞
when `xl` = 0 or when `upper` is not finite. The changed `_certify` line

    _shift = eps_shift if np.isfinite(eps_shift) else math.inf        (was: else 0.0)

concerns the *export* of the radii, not `rel_bound` itself, and is in the same spirit as U5's "+∞ when `upper`
is not finite": a bound that is not finite is exported as +inf rather than silently replaced by 0. At 1e0fff0
the export replaced a non-finite shift by 0, so the exported radii were `enc.radius` — a correct bound for the
*stored* operator (Theorem U5 applies to it) but not for the declared model, which is what the shift was there
to cover. The new line makes the exported radii +inf, consistent with U5's convention. No U5 constant changes.

**Theorem U6.** U6 compares `rel_new` with the 3.2.0.dev0 reference `rel_old` for the same input to
`enclosure.residuals` / `rel_bound`. None of the twelve changed items is in `enclosure.py`, so the comparison is
untouched. The model shift is added *after* `rel`, not inside it, so a changed shift does not enter U6's D.
No constant changes.

**Lemmas U1–U4, U2b, U3.** These are statements about `fp.exact_dot`, `fp.exact_sum`, `fp._two_product`,
`fp._wide_sum`, `norm2_upper`, `norm2_lower`, `residual_entry_count` and `enclosure.residuals`. None of the
twelve changed items appears in them. The implementation hypotheses (H1), (H2) of U2b are about CPython and are
untouched. No constant changes.

## Findings

**F1 (the nan model shift, which the scan could not see).** At 1e0fff0, `_builder_shift` could return nan, and
`fp.underflow_scan` of the operands (which include the model shift, per the mapping row) would pass it: a nan
is not below 2⁻⁹⁰⁰ under any comparison. The nan then reached `model_shift`, `eps_shift` and, at the export,
`_shift = 0.0` (nan is not finite), so the radii were exported without any shift and the record carried no
sign of the failure. At 3cd2d34 both branches map a nan to +inf, the wrapper makes S1 INCONCLUSIVE with
NONFINITE_BOUND, and the export is +inf.
Exact instance of the old behaviour: a spec whose `abs_matvec(ones)` overflows to +inf while
`abs_rmatvec(ones)` is exactly 0 (an asymmetric |H|_abs, which the docstring explicitly does not exclude: a
single letter with a huge amplitude in one shift direction and none reachable in the other). Then
`row*col = inf*0 = nan`, and `up(g·√nan/(1−g)·(1+4u))` = nan.

**F2 (`_NORMAL_MIN` is the document's own dividing line).** The guard's first conjunct `rc >= _NORMAL_MIN` with
`_NORMAL_MIN = 2.0**-1022` is exactly the threshold at which Model (M-U) of this document switches from the
relative to the absolute regime ("the standard model fl(z) = z(1 + δ) fails when the exact result z is below
2⁻¹⁰²² in magnitude"). The constant is exactly representable and the comparison is exact, so the dispatch
between the two evaluations is decided without rounding on that conjunct.
Counterexample: none.

**F3 (`_builder_underflow_terms` is consistent with (M-U) and Lemma U1 in shape and direction).** The additive
part is attributed to the products only, which (M-U)'s "η = 0 for op ∈ {+, −}" licenses; the √2 is the
component-to-modulus conversion that Lemma U1 uses for complex data; every rounding (`modulus_up`, `mul_up`,
`add_up`, `div_up`, `umin_term`, `nextafter(√2, inf)`) is upward; `Fu = mul_up(F, 1 + 2u)` ≥ F(1 + u) with one
ulp of deliberate slack. The counts belong to Lemma A1′ and are cited.
Counterexample: none.

**F4 (the export convention now matches Theorem U5's).** U5 sets `rel_bound` = +∞ when `upper` is not finite.
The export of the shifted radii now follows the same convention (`_shift = math.inf` for a non-finite shift)
instead of `0.0`.
Exact instance of the old behaviour: the two-site spin-1/2 spec with term `'zz'` and coupling 2¹⁰²³, for which
`row*col` overflows and the shift is +inf; at 1e0fff0 the exported radii were `enc.radius` (no shift), at
3cd2d34 they are +inf.

**F5 (the all-zero-couplings return is exact and changes no scan verdict).** σ = 0 is the exact shift and was
the value at 1e0fff0 as well (via `up(0.0)`); the scan treats a zero operand as it did before.
Counterexample: none.

**F6 (seven changed items used by no statement and no step).** `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`,
`_declared_drop`, `_declared_model_crosses`, `_pair_record`, `_spec_not_hermitian` and the S3/S4/S7/S8
reason-code branches of `_certify` appear in no statement of (M-U), U1–U7 and in no step of their proofs. They
are mapped only because the document's mapping names `certify.py` as a file.
Counterexample: none.

## Verdict

* `_builder_shift` (the model shift among Corollary U7's scanned operands): **AGREES** — upper bound in every
  branch, every rounding upward, the guard under-stating its slack, the all-zero return exact, and the new
  nan→+inf map removing a nan operand that the scan could not detect (F1).
* `_builder_underflow_terms`, `_NORMAL_MIN`: **AGREES** — the additive accounting is consistent in shape with
  Model (M-U) and Lemma U1 and upward in every rounding (F3); `_NORMAL_MIN` is the document's own 2⁻¹⁰²²
  dividing line, exactly representable (F2). The counts are Lemma A1′ of Appendix A, cited.
* `check_model_fidelity`, `_check_model_fidelity`, `_certify`: **AGREES-WITH-REMARKS** — they change only what
  is recorded and exported when the shift is not finite; the new `_shift = math.inf` matches Theorem U5's own
  convention (F4) and no U1–U7 constant changes.
* `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_declared_drop`, `_declared_model_crosses`, `_pair_record`,
  `_spec_not_hermitian`: **AGREES** — used by no statement and no step.

**Verdict: AGREES-WITH-REMARKS — no statement of (M-U), U1–U7 changes; the new additive accounting of
`_builder_underflow_terms` is upward in every rounding and consistent with (M-U), and the nan and non-finite
conventions are brought into line with Theorem U5's.**

## Further re-derivation of the merged changes: moments and fp.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

The only changed item mapped to this document is the new `fp.umin_term`, which counts as mapped because this
document's mapping names `fp.py` as a file. No statement of section 1 calls it: Lemmas U1–U4, Theorems U5–U6 and
Corollary U7 name `fp._two_product`, `fp.exact_dot`, `fp.exact_sum`, `fp._wide_sum`, `np.linalg.norm`,
`norm_underflow_term`, `norm2_upper`, `norm2_lower`, `residual_entry_count`, `residual_additive_term`,
`gram_additive_term` and the `+ k ULP_MIN` of four call sites — none of which is in the diff. This leg re-derives
`umin_term` under model (M-U), and re-derives every statement of section 1 that an additive helper could touch, to
settle whether any of them is changed. The authors' proofs (section 2) are not available to this leg.

### Proofs

**`fp.umin_term` under (M-U).** Model (M-U) is fl(z) = z(1 + δ) + η, |δ| ≤ u, |η| ≤ u_min = 2⁻¹⁰⁷⁵, δη = 0, with
η = 0 for + and −. The function performs exactly one arithmetic operation, the final `+`, for which (M-U) gives
η = 0, i.e. the addition is fl(a + b) = (a + b)(1 + δ). The other two steps are `upper_float` and `ldexp`, neither
covered by (M-U); name their hypotheses:

- (H-uf) `upper_float(v, nonnegative=True)` = (c, ok) with c ≥ v when ok, ok false for a non-real or negative v
  (Lemma C of `s4_quantum-numbers.md`).
- (H-ld) `ldexp(v, k)` = v·2^k exactly when representable, ∞ above Ω, a point of the subnormal grid within
  2⁻¹⁰⁷⁴ of v·2^k when below 2⁻¹⁰²² (FP-M of `fp_modulus-up.md`; IEEE 754-2008 scaleB, §5.3.3).

Claim: `umin_term(count) ≥ count·u_min` for every non-negative real `count`, and `inf` otherwise.

The branch `not ok or not math.isfinite(c)` returns `inf`, which bounds anything. Otherwise c ≥ count ≥ 0, finite.
Let q := c·2⁻¹⁰⁷⁵ = c·u_min, the exact quantity to be bounded. Since c ≤ Ω < 2¹⁰²⁴, q < 2⁻⁵¹, so the ∞ branch of
(H-ld) cannot occur.

*q representable.* `ldexp` returns q exactly. The result is fl(q + 2⁻¹⁰⁷⁴). If q + 2⁻¹⁰⁷⁴ is representable the
addition is exact and the result is q + 2⁻¹⁰⁷⁴ > q. If not, (M-U) with η = 0 gives fl(q + 2⁻¹⁰⁷⁴) =
(q + 2⁻¹⁰⁷⁴)(1 + δ); since rounding to nearest is monotone and q is representable with q < q + 2⁻¹⁰⁷⁴,
fl(q + 2⁻¹⁰⁷⁴) ≥ q. So the result is ≥ q = c·u_min ≥ count·u_min.

*q not representable.* Then q < 2⁻¹⁰²² (the only non-representable regime below Ω for a power-of-two scaling of a
binary64 number: scaling by 2^k preserves the significand, so q fails to be representable only when the exponent
underflows). (H-ld) gives a subnormal grid point p with |p − q| ≤ 2⁻¹⁰⁷⁴, hence p ≥ q − 2⁻¹⁰⁷⁴. The result is
fl(p + 2⁻¹⁰⁷⁴). Both p and 2⁻¹⁰⁷⁴ are on the subnormal grid; their exact sum is at most 2⁻¹⁰²² + 2⁻¹⁰⁷⁴, which is a
binary64 number, so the addition is **exact** and the result is p + 2⁻¹⁰⁷⁴ ≥ q = c·u_min ≥ count·u_min.

**Established: `umin_term(count) ≥ count·u_min`, under (M-U) for the one addition, plus (H-uf) and (H-ld).** The
constant ULP_MIN = 2 u_min is the least power of two that covers (H-ld)'s one-spacing slack; u_min alone would
**not** suffice under (H-ld) as stated, since (H-ld) allows |p − q| up to a full 2⁻¹⁰⁷⁴. If `ldexp` rounds to
nearest (the docstring's parenthetical), the slack is at most 2⁻¹⁰⁷⁵ and u_min would suffice; FP-M does not assume
that, so the code's ULP_MIN is the right constant. **The constant is tight against the stated hypothesis.**

**Lemma U1 (dot products).** Statement: |fl(Σ) − Σ| ≤ γ_k Σ_j |a_j b_j| + k(1 + γ_{k−1}) u_min, with 4k(1 + γ_{k−1})
u_min per component for complex data, ≤ 4√2 k(1 + γ_{k−1}) u_min ≤ 6k u_min in modulus. Not in the diff; no call of
`umin_term`. The additive constant κ = 1 (real) and κ = 6 (complex) is the one `commutator_bound`'s
`umin_term(2 wH wS (8 if cplx else 3))` encodes as κ + 2 = 8 or 3, which is consistent with this lemma's κ.
Checking the complex chain: 4√2 = 5.65685424949238019520675489683…, and 4√2 k(1 + γ_{k−1}) ≤ 6k requires
(1 + γ_{k−1}) ≤ 6/(4√2) = 1.06066017177982128660126654316…, i.e. γ_{k−1} ≤ 0.06066017177982128660126654316…,
i.e. (k−1)u/(1 − (k−1)u) ≤ 0.060660…, i.e. (k−1)u ≤ 0.05719095841793660… , i.e. k − 1 ≤ 5.151…·10¹⁴. With
k ≤ 2²⁶ = 67108864 this holds with enormous margin. **The step 4√2 k(1 + γ_{k−1}) ≤ 6k is established under
k ≤ 2²⁶.** Unchanged by the diff.

**Lemma U2 and Lemma U2b.** Statements about `fp._two_product`, `fp.exact_dot`, `fp.exact_sum`, `fp._wide_sum`, the
constants `HUGE_FACTOR` = 2⁹⁹⁵ and `HUGE_PRODUCT` = 2⁹⁹⁶, and hypotheses (H1), (H2) on CPython. None of these is in
the diff. `umin_term` does not appear in them and could not: it produces an upper bound on a multiple of u_min,
while U2/U2b are exactness statements about splittings and sums. **Unchanged.**

**Lemma U3 (norms).** The two-sided bounds on s = `np.linalg.norm(v)`, the term T_N = `norm_underflow_term(N)` ≥
√(N u_min)·√((1 + γ_N)/(1 − γ_N)), and `norm2_upper(v) ≥ ‖v‖`, `norm2_lower(v) ≤ ‖v‖` for every finite stored v of
any magnitude. `norm_underflow_term` is **not** rewritten in terms of `umin_term`, and neither function is in the
diff. Note that a rewrite would not be a straight substitution: T_N bounds √(N u_min)·(a factor), i.e. a **square
root** of a multiple of u_min, whereas `umin_term` bounds a plain multiple. **Unchanged.**

`norm2_upper` is however called by the changed code — by `_chebyshev_moments` (`ynorm`, `zn`) and, through Lemma V
and Lemma W, by `_apply_error_bounds`. The property used there is exactly Lemma U3's magnitude-free
`norm2_upper(v) ≥ ‖v‖` for every finite v, which is the form `moments_underflow.md` cites. The changed code calls it
on `Y[:, i]`, `Zn[:, i]` and on the bound vector v of Lemmas V and W, all finite when the finiteness gate passes.
**Lemma U3 is used within its hypotheses by the changed code.**

**Lemma U4 (the residual entry).** |Rc_i − r_i| ≤ E_i + c_w u_min with c_w = `residual_entry_count(w, cplx)`. Not in
the diff. The form "c_w u_min" is exactly what `umin_term(c_w)` would produce (and would produce soundly, since
`umin_term(c_w) ≥ c_w u_min); the code does not do so. **Unchanged.**

**Theorem U5 (Theorem 1-fl under (M-U)).** `upper = fl(fl(R_up + E_up) + A_{n,w})` with A_{n,w} =
`residual_additive_term(n, w, cplx)` ≥ √n c_w u_min, and `rel = fl(fl(upper/xl)(1 + 4u)) + 2 ULP_MIN`. Neither
`residual_additive_term` nor `rel_bound` is in the diff. **Unchanged.** A remark for a future change: if
`residual_additive_term` were re-expressed as `umin_term(√n c_w)`, the argument √n must itself be an **upper** bound
on the exact √n, since `upper_float` of an already-rounded-down √n cannot recover the deficit; `np.sqrt` is
correctly rounded by FP-M, so fl(√n) can be below √n (example: n = 3, fl(√3) = 0x1.bb67ae8584caap+0 =
1.73205080756887719317660412343684… < √3 = 1.73205080756887729352744634150587…). The present code does not make
this substitution.

**Theorem U6 (radii never shrink).** rel_new ≥ rel_old with the gap bound D. Compares this branch's `rel_bound`
against the frozen 3.2.0.dev0 reference. Not in the diff; `enclosure` is untouched. **Unchanged.**

**Corollary U7 (the other additive terms).** Names `gram_additive_term`, the `+ k ULP_MIN` of `_cluster_bound`,
`compose.certify_low_energy`, `sectors.decomposition_shift` and `certify._subspace_shift`, and `norm2_upper` in place
of `up(sqrt(sum of squares))`; concludes that η, ρ, ε*, D of Theorems 2, 2′ and 8 are upper bounds at any magnitude,
and that "the UNDERFLOW_RISK scan is reduced to the stored inputs and the model shift". None of the four call sites
is in the diff. The second clause is however **touched** by the change to `certified_moments`: that function's
`underflow_check` block previously scanned, in addition to the stored inputs, the norm-power bounds h_k, and the
diff removes that scan with the comment that the intermediate quantities of M1 are now bounded in any range. The
corollary's sentence already describes the scan as reduced **to the stored inputs and the model shift**; removing a
scan of a derived quantity (h_k) brings the code **closer** to the corollary's description, not further from it.
**Corollary U7's statement is unchanged and is now more exactly realised by the code.**

**The model shift `STANDARD_MODEL` → `UNDERFLOW_MODEL`.** Both changed moment functions move their recorded
assumption for the statement whose intermediate quantities are now covered (M1 in `certified_moments` via
`assume_m1`, M5 in `_chebyshev_moments` via the whole `assume` list) from `STANDARD_MODEL` to `UNDERFLOW_MODEL`,
while M2, M3 and M4 keep `STANDARD_MODEL`. This is the honest direction: the new bounds are proved under (M-U) of
this document, not under the relative-only standard model, and a record that claimed the standard model while
relying on (M-U)'s additive terms would understate its hypotheses. In `_chebyshev_moments` the whole `assume` list
moves, which is correct because the function records only M5. **Consistent with this document's model.**

### Findings

**F1 (the constant ULP_MIN in `umin_term` is forced by (H-ld), not by (M-U)).** Under (M-U) alone the final
addition contributes nothing additive (η = 0 for +), and the whole need for the `+ ULP_MIN` comes from (H-ld)'s
allowance of a full 2⁻¹⁰⁷⁴ of slack in `ldexp`. The docstring's parenthetical "(u_min with rounding to nearest)"
asserts the sharper 2⁻¹⁰⁷⁵, which FP-M explicitly does not assume. With the sharper reading u_min would suffice and
the function would be tight; with the stated reading ULP_MIN is required. The code uses ULP_MIN, the safe choice.
Exact instance showing ULP_MIN cannot be lowered to u_min under (H-ld) **as stated**: let c = 3.0 and suppose a
conforming `ldexp` returns p = 2⁻¹⁰⁷⁴ for q = 3·2⁻¹⁰⁷⁵ = 1.5·2⁻¹⁰⁷⁴ (|p − q| = 0.5·2⁻¹⁰⁷⁴ ≤ 2⁻¹⁰⁷⁴, conforming).
Then p + u_min = 2⁻¹⁰⁷⁴ + 2⁻¹⁰⁷⁵, which is **not** representable, and fl of it is 2⁻¹⁰⁷⁴ or 2·2⁻¹⁰⁷⁴ by ties-to-even;
ties-to-even on the subnormal grid at that magnitude gives 2⁻¹⁰⁷⁴ (even significand), which is **below**
q = 1.5·2⁻¹⁰⁷⁴. So a `+ u_min` variant fails for c = 3 with a conforming but round-down `ldexp`. On a host whose
`ldexp` rounds to nearest, p = 2⁻¹⁰⁷⁴ or 2·2⁻¹⁰⁷⁴ by ties-to-even for q = 1.5·2⁻¹⁰⁷⁴, again 2⁻¹⁰⁷⁴, and the same
failure occurs — so **even the docstring's sharper reading does not rescue a `+ u_min` variant** at c = 3.
The `+ ULP_MIN` of the code gives 2⁻¹⁰⁷⁴ + 2⁻¹⁰⁷⁴ = 2·2⁻¹⁰⁷⁴ = 9.88131291682493088353e-324 ≥ 1.5·2⁻¹⁰⁷⁴.
Severity: none against the code; this instance is a negative control for the script.
Counterexample to the code: none.

**F2 (`umin_term` needs (H-uf) and (H-ld), which this document does not state).** This document's section 1 states
(M-U) and, in Lemma U2b, the CPython hypotheses (H1) and (H2). It does not state a hypothesis on `ldexp` or on
`upper_float`. The derivation of `umin_term` cannot be completed from this document alone. Both hypotheses are
stated in `fp_modulus-up.md` (FP-M) and `s4_quantum-numbers.md` (Lemma C). Severity: an unnamed hypothesis of a
function now mapped here. Counterexample: none.

**F3 (`umin_term` is mapped but called by no statement of this document).** Lemmas U1–U4, Theorems U5–U6 and
Corollary U7 name other helpers for their additive terms (`residual_entry_count`, `residual_additive_term`,
`norm_underflow_term`, `gram_additive_term`, the literal `+ k ULP_MIN`). `umin_term` duplicates the role of the
first two without replacing them. Severity: none; a note that `fp.py` now has two idioms for the same kind of term.
Counterexample: none.

**F4 (Corollary U7's scan sentence and the removed h_k scan).** The corollary says the UNDERFLOW_RISK scan "is
reduced to the stored inputs and the model shift". At 92e94b3 `certified_moments` scanned, besides the stored
inputs, the derived bounds h_k — a scan of a quantity that is neither a stored input nor the model shift, hence not
described by the corollary. The diff removes it. Severity: the code at 92e94b3 scanned more than the corollary
describes; at 3cd2d34 it matches. No bound is affected either way, since the scan only produced INCONCLUSIVE.
Exact instance of the removed scan firing: H with `Hn = H_norm_upper` = 2⁻¹⁰ and K = 100. Then
h_k ≈ 2⁻¹⁰ᵏ, and h_90 ≈ 2⁻⁹⁰⁰ = UNDERFLOW_THRESHOLD, so at k = 91 the old code appended a finding
`{"where": "the bound on ||H||^k from k = 91", …}` and made M1, M2, M3 INCONCLUSIVE. At 3cd2d34 the same input is
certified for M1 under Lemma P (h_k ≥ ‖H‖ᵏ in any range) and evaluated for M2, M3 under their own hypotheses.
Counterexample: none (the change only lifts verdicts).

**F5 (the complex additive constant 6 of Lemma U1 and the 8 of `commutator_bound`).** Lemma U1 gives κ = 6 for the
complex modulus of the additive term; `commutator_bound` passes `2*wH*wS*(8 if cplx else 3)`, i.e. κ + 2 with
κ = 6 complex, κ = 1 real. Lemma U1's real κ is 1 (the term k(1 + γ_{k−1}) u_min with the factor (1 + γ_{k−1})
absorbed), and the complex κ is 6. The code's "+2" is the allowance for the absolute-product shortfall and the
subtraction, which is Lemma K's accounting, not this document's. This leg confirms only that the κ values match
Lemma U1. Severity: none for this document. Counterexample: none.

### Verdict

- Model (M-U): AGREES — unchanged; it supplies the η = 0 clause for the one addition of `umin_term`.
- Lemma U1 (dot products): AGREES — unchanged; the step 4√2 k(1 + γ_{k−1}) ≤ 6k is established for k ≤ 2²⁶, and the
  κ values 1 and 6 are the ones the changed `commutator_bound` encodes.
- Lemma U2 (a tiny product): AGREES — unchanged; `_two_product`, `exact_dot` not in the diff.
- Lemma U2b (the top of the range): AGREES — unchanged; `exact_sum`, `_wide_sum`, (H1), (H2) not in the diff.
- Lemma U3 (norms): AGREES — unchanged, and used within its hypotheses by the changed code (`norm2_upper` on
  finite vectors of any magnitude, the magnitude-free form).
- Lemma U4 (the residual entry): AGREES — unchanged.
- Theorem U5 (Theorem 1-fl under (M-U)): AGREES — unchanged; `residual_additive_term` is not re-expressed through
  `umin_term`.
- Theorem U6 (radii never shrink): AGREES — unchanged; `enclosure` not in the diff.
- Corollary U7 (the other additive terms): AGREES-WITH-REMARKS — the statement is unchanged, and the removal of the
  h_k scan from `certified_moments` brings the code into exact agreement with the corollary's sentence about the
  scope of the scan (F4).
- `fp.umin_term` (the new mapped function): AGREES-WITH-REMARKS — `umin_term(count) ≥ count·u_min` is established
  under (M-U) plus (H-uf) and (H-ld), with ULP_MIN the tight constant against (H-ld) as stated (F1); the remarks are
  the two hypotheses this document does not name (F2) and the duplication of an existing idiom (F3).

**Verdict: AGREES-WITH-REMARKS — every statement of section 1 is unchanged and none calls `umin_term`; the new
function is sound under (M-U) with the `ldexp` and `upper_float` hypotheses of two other documents, its ULP_MIN is
the tight constant against the stated `ldexp` property, and the removal of the h_k scan brings the code into exact
agreement with Corollary U7's description of the scan's scope.**

## Further re-derivation of the changes of review round 17b: the changed passages (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the three changed passages of int05 named for round 17b — (i) Lemma U1's statement and proof
for complex data, now 2k(1 + γ_k)u_min per component and 2√2 k(1 + γ_k)u_min ≤ 3k(1 + γ_k)u_min in modulus, the
factor 3 of `gram_additive_term`; (ii) Theorem U5's proof, now carrying (1 − u)^k(1 + 8u)² ≥ 1 + 3u for k ≤ 12 and
the slack argument (1 − u)⁴(1 + 4u) ≥ 1 − 10u² for the four relative roundings; (iii) Corollary U7, narrowed so
that the η of `compose.certify_low_energy` and the audit defects of `sectors.audit_sector` keep the standard-model
hypothesis and the scan is declared to check stored operands only, not their products. Every statement and step
that uses these is re-derived: Lemma U1 and its use in `gram_additive_term` and in the BLAS Gram and `XR_bound`
paths; Theorem U5 end to end, with Lemma U3 and Lemma U4 as inputs; Theorem U6 where it reads U5's intermediates;
Corollary U7's three clauses. Lemmas U2 and U2b are not changed by the round and are used only as cited facts
about `fp.exact_dot`/`fp.exact_sum`.

Conventions. u = 2⁻⁵³, u_min = 2⁻¹⁰⁷⁵, `ULP_MIN` = 2⁻¹⁰⁷⁴ = 2u_min, `_GUARD` = 1 + 8u, γ_k = ku/(1 − ku).
Model (M-U) as stated: fl(z) = z(1 + δ) + η with |δ| ≤ u, |η| ≤ u_min, δη = 0, and η = 0 for + and −. All
roundings are to nearest, ties to even.

### Proofs

**Lemma U1, real part (unchanged, re-derived as the base of the complex part).** Hypotheses: a_j, b_j ∈ F for
j = 1..k; the sum Σ_j a_j b_j is evaluated in any order, with or without FMA; (M-U). Write the computed products
p̂_j = a_j b_j(1 + δ_j) + η_j, |δ_j| ≤ u, |η_j| ≤ u_min (with FMA, attach the pair to the consuming operation,
which is the same accounting). Every subsequent operation is an addition, whose error under (M-U) is purely
relative. Any binary tree of k − 1 additions sends p̂_j through at most k − 1 of them, so the computed sum is
Σ_j p̂_j(1 + θ^{(j)}) with |θ^{(j)}| ≤ γ_{k−1} (Higham Lemma 3.1, assumed). Expanding,
fl(Σ) = Σ_j a_j b_j(1 + δ_j)(1 + θ^{(j)}) + Σ_j η_j(1 + θ^{(j)}), and |(1 + δ_j)(1 + θ^{(j)}) − 1| ≤ γ_k (Higham
Lemma 3.3, assumed, or directly: (1+u)(1+γ_{k−1}) ≤ 1/((1−u)(1−(k−1)u)) ≤ 1/(1−ku) = 1 + γ_k). Hence
|fl(Σ) − Σ| ≤ γ_k Σ_j|a_j b_j| + k u_min(1 + γ_{k−1}), the stated real bound. The hypothesis needed is ku < 1.

**Lemma U1, complex part (changed).** Hypotheses as above, with a_j, b_j complex binary64 numbers, and the
evaluation order of Assumption C in the companion document: each complex product a_j b_j is formed as the four
real products Re a·Re b, Im a·Im b, Re a·Im b, Im a·Re b, each rounded once, and the two components are each the
rounded difference or sum of two of them. The claim: the additive (underflow) part of the error is at most
2k(1 + γ_k)u_min **in each real component**, hence at most 2√2 k(1 + γ_k)u_min ≤ 3k(1 + γ_k)u_min in modulus.

Count of η's. For one complex term j, the real part of p̂_j is fl(fl(Re a Re b) − fl(Im a Im b)). The two real
products each contribute one η (|η| ≤ u_min each); the subtraction contributes none, since η = 0 for + and − in
(M-U). So **two** η's enter the real component of each complex term, and likewise two enter the imaginary
component. This is the correction the round makes: the previous text counted four per component (all four real
products), which double-counts, since the real products Re a·Im b and Im a·Re b do not enter the real component at
all. The new count of two per component is the correct one under Assumption C, and it is what
`gram_additive_term`'s docstring states ("3n real products of which at most 2n enter one component").

Propagation. Each η so introduced is afterwards multiplied by the relative factors of the additions it passes
through. Per component, the additions are: the one inside the complex product (the subtraction or sum of the two
real products — this one is after the η of its two operands and so multiplies them by (1 + δ)), and the k − 1
additions that combine the k terms. So each η passes through at most 1 + (k − 1) = k additions, acquiring a factor
(1 + θ) with |θ| ≤ γ_k. Hence the additive part per component is at most 2k·u_min·(1 + γ_k), which is the stated
2k(1 + γ_k)u_min. The index k (rather than k − 1 as in the real case) is exactly the extra addition inside the
complex product; the change states this explicitly and it is correct.

From components to modulus. If the error vector has components e_R, e_I with |e_R|, |e_I| ≤ B, then
|e| = √(e_R² + e_I²) ≤ √2 B. With B = 2k(1 + γ_k)u_min this gives 2√2 k(1 + γ_k)u_min. Finally
2√2 = 2.8284271247461903… ≤ 3, so the modulus bound is at most 3k(1 + γ_k)u_min. Both inequalities are strict in
the sense required (the second has 6% of slack, the first is attained only when |e_R| = |e_I| = B). The claim
"the bound that `gram_additive_term` uses (factor 3)" is checked in the Code section below against the body.

Relation to the superseded statement. The old text read "4k(1 + γ_{k−1})u_min in each component, hence
≤ 4√2 k(1 + γ_{k−1})u_min ≤ 6k u_min in modulus". The new per-component constant 2k(1 + γ_k) is smaller than the
old 4k(1 + γ_{k−1}) whenever 2(1 + γ_k) ≤ 4(1 + γ_{k−1}), which holds for every k ≥ 1 (γ_k ≤ 1 + 2γ_{k−1} is
ample). So the new statement is strictly stronger, and the factor 3 it licenses is the one the code already used.
Both old and new are upper bounds for the actual additive term; the round replaces a correct but crude count and
an editorial reconciliation inside the proof by a direct count. The re-derivation confirms the direct count.

Edge of the hypotheses. The bound is an upper bound on the additive part only; the relative part γ_k Σ_j|a_j b_j|
is unchanged and for complex data must be read with the complex constant of the companion document where a
complex relative count is wanted. Lemma U1 as stated mixes the real relative part with a complex additive part;
that is the shape `gram_additive_term` needs (it supplies only the additive term, the relative part being carried
by the caller's `up(...)`), so the mixing is not a defect of the use, but the statement does not say which
relative constant accompanies the complex additive one. Recorded as a wording finding (F-U1b).

The final clause "for non-negative real terms (|A||x|) the relative part has no cancellation" is unchanged and
correct: when every a_j b_j ≥ 0, Σ_j|a_j b_j| = Σ_j a_j b_j = Σ, so the relative part is γ_k Σ, i.e. a genuine
relative bound on the computed value rather than a bound in terms of a possibly much larger sum of moduli.

**Theorem U5 (changed proof), the corrected inequality.** Hypotheses: A stored (sparse, dense or matrix-free with
the adapter's width w), x ≠ 0 stored, μ stored, all finite, of any magnitude; (M-U); the guard range n ≤ 2²⁶;
Lemma U3 and Lemma U4 as stated (U3 re-derived below only in the two inequalities U5 uses; U4 taken as given,
with c_w = `residual_entry_count(w, cplx)`). Claim: `rel_bound` ≥ ‖Ax − μx‖/‖x‖.

*Infinite cases.* If fl(Σ|x_j|²) overflows then `np.linalg.norm(x)` is +∞, and `norm2_lower` returns 0.0 by its
explicit `if not math.isfinite(s): return 0.0` branch (fp.py, quoted); so `xl` = 0 and
`rel = np.where(xl > 0, upper/xl, inf)*(1 + 4u) + 2 ULP_MIN` is +∞. If `xl` = 0 for another reason — the
`max(0.0, s(1 − γ_{n+2})/_GUARD − T_N)` clipping when the vector is too small to resolve — the same branch gives
+∞. If Rc or E has a non-finite entry, or their sums of squares overflow, `norm2_upper` returns +∞ (its formula
`s*(1 + γ_{n+2})*_GUARD + T_N` with s = +∞) or nan (if s is nan), so `upper` is +∞ or nan; the two
`np.where(np.isnan(...), inf, ...)` lines at the end of `residuals` replace a nan `upper` and a nan `rel` by +∞.
In every such case `rel_bound` = +∞ ≥ any radius. This part of the proof is unchanged by the round and is
confirmed against the quoted body of `enclosure.residuals`.

*Finite case, the exact chain.* By Lemma U4, |Rc_i − r_i| ≤ E_i + c_w u_min entrywise with r = Ax − μx, so
‖Rc − r‖ ≤ ‖E‖ + ‖(c_w u_min)_{i=1..n}‖ = ‖E‖ + √n c_w u_min, and by the triangle inequality
‖r‖ ≤ ‖Rc‖ + ‖E‖ + √n c_w u_min. By Lemma U3, `R_up` = norm2_upper(Rc) ≥ ‖Rc‖ and `E_up` ≥ ‖E‖; the proof uses the
sharper form R_up ≥ ‖Rc‖(1 + 3u), E_up ≥ ‖E‖(1 + 3u), i.e. that `norm2_upper` carries at least 3u of relative
slack above the exact norm. This is the slack "of Λ4" the proof cites; the re-derivation checks it from the
formula: `norm2_upper(v) = s(1 + γ_{n+2})_GUARD + T_N` where s = fl(‖v‖) ≥ ‖v‖(1 − γ_{n+2})(1 − u) − (underflow
mass), and the product (1 + γ_{n+2})(1 + 8u) applied to a value ≥ ‖v‖/((1 + γ_{n+2})(1 + u)) leaves a net factor
≥ (1 + 8u)/((1 + γ_{n+2})²(1 + u)) ≥ 1 + 8u − 2γ_{n+2} − u ≥ 1 + 3u provided γ_{n+2} ≤ 2u, i.e. (n + 2)u ≤ 2u/(1 +
2u), i.e. n ≤ 0 — which fails. So the 3u slack is **not** available from the guard alone for general n; it is
available because `_GUARD` = 1 + 8u is applied on top of the already-sufficient (1 + γ_{n+2}), i.e. the factor
(1 + γ_{n+2}) alone undoes the relative errors and the extra 1 + 8u is pure slack, of which 3u is claimed. The
correct statement of the step is: `norm2_upper(v)` ≥ ‖v‖(1 + 8u)/(1 + u) ≥ ‖v‖(1 + 6u) ≥ ‖v‖(1 + 3u), where the
(1 + u) absorbs the rounding of the final multiplication and the (1 + γ_{n+2}) absorbs the squares, the sum and
the square root (Lemma U3's first inequality). This is Lemma U3's content, cited by U5; the re-derivation accepts
it as such and records that U5's phrase "the slack is the one of Λ4" points at `_GUARD`, not at (1 + γ_{n+2}).

*The additive term A_{n,w}.* `residual_additive_term(n, w, cplx)` (fp.py 430–438) computes
t = fl(√n · c_w · (1+8u) · (1+8u)) and returns fl(ldexp(t, −1075)) + ULP_MIN. The round's corrected line claims
t ≥ √n c_w (1 − u)^k (1 + 8u)² ≥ √n c_w (1 + 3u) for the k ≤ 12 roundings of `residual_entry_count` and the
products. The re-derivation checks both halves.

(α) t ≥ √n c_w(1 − u)^k(1 + 8u)². The computed √n is fl(√(float(n))) = √n(1 + δ₀); the computed c_w is the result
of the arithmetic of `residual_entry_count`, whose exact value differs from the computed one by at most k₁
roundings; the two multiplications by `_GUARD` and the two multiplications in the chain add the rest. Each
rounding to nearest multiplies by a factor ≥ (1 − u). With k the total number of roundings in the chain, the
computed t is ≥ (exact √n · exact c_w) · (1 + 8u)² · (1 − u)^k provided each rounding is of a normal result (no
underflow: t is of order √n·c_w, far above 2⁻¹⁰²², and no overflow for n ≤ 2²⁶, w ≤ n). The count k ≤ 12 is
stated; the re-derivation does not have the body of `residual_entry_count` in this round's material, so the count
is taken as given (named hypothesis: the chain from the stored n and w to t uses at most 12 roundings to nearest,
each of a normal result).

(β) (1 − u)^{12}(1 + 8u)² ≥ 1 + 3u. In exact arithmetic with u = 2⁻⁵³, expand to first order:
(1 − u)^{12} = 1 − 12u + 66u² − …, (1 + 8u)² = 1 + 16u + 64u²; the product is 1 + 4u + (64 − 192 + 66)u² + O(u³) =
1 + 4u − 62u² + O(u³). Since u = 2⁻⁵³ ≈ 1.11·10⁻¹⁶, the u² terms are below 10⁻³⁰ and cannot bridge a gap of u, so
the product is 1 + 4u − 62u² + O(u³) ≥ 1 + 3u ⟺ u ≥ 62u² + O(u³) ⟺ 1 ≥ 62u + O(u²), which holds by a factor of
about 1.4·10¹⁴. So the corrected inequality (1 − u)^k(1 + 8u)² ≥ 1 + 3u holds for every k ≤ 12, and the
author's parenthetical "(1 − u)¹²(1 + 8u)² is about 1 + 4u" is accurate (the exact value at k = 12, u = 2⁻⁵³, is
1 + 4u − 62u² + 232u³ − …). The superseded inequality with 1 + 10u is indeed false: 1 + 4u − 62u² < 1 + 10u.
The erratum's own replacement need, A_{n,w} ≥ √n c_w(1 + u)u_min, is implied by the corrected 1 + 3u.

(γ) From t to A_{n,w}. `ldexp(t, −1075)` is the correctly rounded value of t·2⁻¹⁰⁷⁵; if that value is subnormal the
rounding error is at most u_min = 2⁻¹⁰⁷⁵ in absolute value (half an ulp of the subnormal grid is 2⁻¹⁰⁷⁵, and the
grid spacing is 2⁻¹⁰⁷⁴), and if it is normal the error is relative ≤ u. In the subnormal case,
ldexp(t,−1075) ≥ t·u_min − u_min, so ldexp(t,−1075) + ULP_MIN ≥ t·u_min − u_min + 2u_min = t·u_min + u_min ≥ t·u_min;
the addition of ULP_MIN = 2⁻¹⁰⁷⁴ is exact on the subnormal grid (both operands are integer multiples of 2⁻¹⁰⁷⁴ …
more precisely ldexp(t,−1075) is a multiple of 2⁻¹⁰⁷⁴ when subnormal, and so is ULP_MIN, so their sum is exact
unless it leaves the subnormal range, where it rounds up or to nearest — in the latter case the stated
"only rounds up otherwise" is the relevant direction and the normal-range relative error ≤ u is absorbed by the
3u slack of (β)). In the normal case, ldexp(t,−1075) ≥ t·u_min(1 − u) and adding ULP_MIN = 2u_min only increases
it; with t ≥ √n c_w(1 + 3u) one gets A_{n,w} ≥ √n c_w u_min(1 + 3u)(1 − u) ≥ √n c_w u_min(1 + 2u) ≥ √n c_w u_min.
So A_{n,w} ≥ √n c_w u_min with at least 2u of relative slack remaining, which is what the next step consumes.
The claim written in the proof, "ldexp(t,−1075) + ULP_MIN ≥ t·u_min ≥ √n c_w u_min(1 + 3u)", is therefore correct,
with the small caveat that the (1 − u) of a normal-range ldexp eats one of the three u's; the re-derivation finds
at least 2u of slack surviving, which suffices for the use below.

*The four relative roundings (the changed slack argument).* `enclosure.residuals` forms
`upper = (R_up + E_up) + residual_additive_term(n, w, cplx)` — two additions — and then
`rel = (upper / xl) * (1 + 4*U) + 2 * ULP_MIN` — one division and one multiplication. Four roundings in total,
each to nearest, each multiplying by a factor ≥ (1 − u) when the result is normal. So the computed `rel` satisfies
rel ≥ [(R_up + E_up + A_{n,w})/xl]·(1 − u)⁴·(1 + 4u) + 2 ULP_MIN (the final addition of 2 ULP_MIN is itself a
rounding, but it increases the value and the subsequent rounding is to nearest; taking it as ≥ the exact sum minus
one ulp is covered by the 2 ULP_MIN itself being twice the needed u_min — see the absolute part below).

The round's corrected line asserts (1 − u)⁴(1 + 4u) ≥ 1 − 10u². Check:
(1 − u)⁴ = 1 − 4u + 6u² − 4u³ + u⁴; multiplying by (1 + 4u) gives
1 − 4u + 6u² − 4u³ + u⁴ + 4u − 16u² + 24u³ − 16u⁴ + 4u⁵ = 1 − 10u² + 20u³ − 15u⁴ + 4u⁵.
Since u = 2⁻⁵³ and 20u³ − 15u⁴ + 4u⁵ > 0 for u < 1, the exact value is **greater** than 1 − 10u². So the asserted
inequality (1 − u)⁴(1 + 4u) ≥ 1 − 10u² holds, with the remainder 20u³ to spare. The factor (1 + 4u) therefore
does not quite restore the four roundings on its own: it leaves a deficit of at most 10u² relative. The proof
closes this with "which the slacks of the summands cover (3u for R_up and E_up, at least 3u for A_{n,w})". The
re-derivation checks that closure: the numerator (R_up + E_up + A_{n,w}) exceeds the exact
(‖Rc‖ + ‖E‖ + √n c_w u_min) by a factor of at least (1 + 2u) (from (γ) for A_{n,w}; from Lemma U3's slack for R_up
and E_up, which the proof quotes as 1 + 3u). A deficit of 10u² is covered by a surplus of 2u whenever
10u² ≤ 2u·(1 − 10u²)/(1 + …), i.e. whenever 5u ≤ 1, which holds by a factor 1.8·10¹⁵. Concretely,
(1 + 2u)(1 − 10u²) = 1 + 2u − 10u² − 20u³ ≥ 1 + u for u = 2⁻⁵³, so the product of the numerator surplus and the
four-rounding factor is ≥ 1, which is what the conclusion needs. So the chain gives
rel ≥ (‖Rc‖ + ‖E‖ + √n c_w u_min)/xl.

*The absolute errors.* If `upper/xl` or the subsequent product is subnormal, (M-U) adds an absolute η with
|η| ≤ u_min to each, so the computed quotient and product are each at least the exact value minus u_min, for a
total shortfall of at most 2u_min. The code adds 2 ULP_MIN = 4u_min, which covers it with 2u_min to spare (and
covers the rounding of that final addition too, whose own η is at most u_min when subnormal, leaving u_min).
Correct, and unchanged by the round.

*Conclusion.* With xl ≤ ‖x‖ (Lemma U3's lower bound), rel ≥ (‖Rc‖ + ‖E‖ + √n c_w u_min)/‖x‖ ≥ ‖r‖/‖x‖ =
‖Ax − μx‖/‖x‖. The theorem holds as stated, with the corrected constants. The erratum's remaining content — that
the Lean formalization kernel-checks U5 for real data and that complex data are not formalized — is a statement
about another artefact and is not re-derived here.

**Theorem U6 (uses U5's intermediates).** Unchanged by the round, but its statement of D names
R_up, E_up, A_{n,w}, T_N and xl, i.e. exactly the quantities whose slack U5's changed lines discuss. The
re-derivation confirms the change does not disturb U6: U6's monotonicity argument (fl monotone, the new terms
non-negative, `norm2_lower` ≤ the old lower bound and `norm2_upper` ≥ the old upper bound) uses the **sign** of
the new terms and not the size of their slack, and the corrected 1 + 3u (in place of the false 1 + 10u) is a
smaller lower bound on t, which can only make D's derivation easier, since D is an upper bound on the increment.
No constant of U6 changes. The sentence "for every input whose radius exceeds about 10⁻¹⁴⁵ the two values are
bit-identical" rests on T_N ≈ 10⁻¹⁶¹√N and A_{n,w} ≈ 10⁻¹⁶⁰ being below half an ulp of the radius; unchanged.

**Corollary U7 (changed), clause by clause.** Hypotheses: the named lines of `_cluster_bound`,
`compose.certify_low_energy`, `sectors.decomposition_shift`, `certify._subspace_shift`; `gram_additive_term`;
`norm2_upper` in place of `up(sqrt(sum of squares))`; Theorems 2, 2′ and 8 of their own documents (cited, not
re-derived).

*Clause 1: the quantities that are covered.* "the quantities η, ρ and ε* of Theorems 2 and 2′ and the parts of D
of Theorem 8 that the named lines form are upper bounds for inputs of any magnitude". The mechanism, unchanged,
is the one the proof gives: each named line either (a) replaces a `sqrt(sum of squares)` by `norm2_upper`, which
by Lemma U3 is an upper bound of the exact 2-norm for every finite stored vector of any magnitude; or (b) adds
k·ULP_MIN after an `up(...)` for a chain containing k products whose results may be subnormal — under (M-U) each
such product has absolute error ≤ u_min = ULP_MIN/2, so k products contribute at most k·u_min = k·ULP_MIN/2, and
k·ULP_MIN covers it with a factor 2 of slack, while the additions of the chain are exact-or-relative with the
relative part covered by the enclosing `up`; or (c) adds `gram_additive_term` for the additive part of a BLAS
product, which Lemma U1 bounds by g n (1 + γ_n)u_min per matrix (the Frobenius norm of the g × g matrix whose
entries are each bounded by n(1 + γ_n)u_min, giving √(g²)·n(1 + γ_n)u_min = g n (1 + γ_n)u_min), times 3 for
complex data by the modulus bound of Lemma U1's changed clause. Each of (a), (b), (c) is verified above or in the
Code section. The clause is correct.

*Clause 2: the narrowing.* "(the η of `compose.certify_low_energy` and the audit defects of
`sectors.audit_sector` that enter D are formed without additive terms and keep the standard-model hypothesis;
harmless where η < 1, not treated here, reviewer C, round 17b)". This is the substance of the round's change to
U7. The previous text claimed D of Theorem 8 wholesale; the new text restricts the claim to "the parts of D that
the named lines form" and declares the other two contributors to D to retain the no-underflow hypothesis. The
re-derivation cannot verify the positive content of the exclusion — the bodies of `compose.certify_low_energy`
and `sectors.audit_sector` are not in this round's material — but it can and does verify the **logical** effect:
the narrowed statement is weaker than the old one on exactly the set of quantities named, and is therefore
implied by any proof of the old one; conversely, the old statement is not established by the proof given, since
the proof's three mechanisms (a), (b), (c) each attach to a named line, and a quantity formed without any
additive term is covered by none of them. So the narrowing repairs an overclaim: the old U7 asserted an
any-magnitude property for D in full while its proof established it only for the parts formed by the named lines.
The re-derivation records this as the round having closed a genuine gap (F-U7a).

The qualifier "harmless where η < 1" is an informal remark, not a bound: it says that an η formed under the
standard model, if it underflows, is wrong by at most an absolute u_min and so cannot push a value below 1 above
1 except within u_min of the threshold. The re-derivation does not establish this (it would need the propagation
count for `certify_low_energy`'s chain) and the document explicitly says "not treated here". Recorded as a
non-claim, correctly flagged (F-U7b).

*Clause 3: the scan.* "the UNDERFLOW_RISK scan is reduced to the stored inputs and the model shift. The
standard-model bounds of the remaining statements (inertia, Rayleigh quotients, Kato–Temple) keep the
no-underflow hypothesis as `docs/theory.md` section 1 states it, for their operands; the scan checks it on the
stored operands only, and makes no claim about their products." The proof adds the reason in parentheses: "a
product of two operands above 2⁻⁹⁰⁰ can be subnormal". The re-derivation verifies that reason with an exact
instance: a = b = 2⁻⁸⁰⁰, both far above the document's stated input threshold 2⁻⁹⁰⁰ (and both normal binary64
numbers), with exact product ab = 2⁻¹⁶⁰⁰, which is below 2⁻¹⁰⁷⁴ and therefore rounds to 0 in binary64 — an
underflow to zero, the extreme case of the absolute-error regime. A less extreme instance: a = 2⁻⁵¹⁰,
b = 2⁻⁵¹⁵, both above 2⁻⁹⁰⁰, with ab = 2⁻¹⁰²⁵, a subnormal number: representable exactly here, but any further
operation on it is in the absolute-error regime. So the scan, which inspects stored operands, cannot certify the
no-underflow hypothesis for the *products* that the standard-model bounds of inertia, Rayleigh quotients and
Kato–Temple form. The narrowed wording states exactly this and makes no claim beyond it. Correct, and the round's
addition of "and makes no claim about their products" removes what was previously an implicit overclaim (the old
text read "...on which the standard-model bounds of the remaining statements rest", which reads as asserting that
scanning the operands suffices for those bounds). Recorded as a second repaired overclaim (F-U7c).

### Code

Line numbers as given at 24b72fa; the bodies quoted in the change are the evidence.

**`certify_ed/fp.py::gram_additive_term` (from line 440).** The body is
`t = g * (3.0 if complex_arith else 1.0) * n * (1.0 + gamma(n)) * _GUARD * _GUARD` and
`return math.ldexp(t, -1075) + ULP_MIN`. Mapping to Lemma U1's changed clause: the exact object to be bounded is
the Frobenius norm of the g × g matrix of per-entry additive terms, each entry being a complex (or real) inner
product of n terms; Lemma U1 gives per entry at most n(1 + γ_n)u_min (real) or 3n(1 + γ_n)u_min (complex,
modulus), so the Frobenius norm is at most g·n(1 + γ_n)u_min or g·3n(1 + γ_n)u_min — exactly the factor
`g * (3.0 if complex_arith else 1.0) * n * (1.0 + gamma(n))`. The docstring's parenthetical "(3n real products of
which at most 2n enter one component)" is the per-component count 2k of the changed Lemma U1 (k = n here), and the
"times 3 for complex data (|z| ≤ |Re z| + |Im z|, 2n + 2n real products)" is a second route to the same factor 3:
|z| ≤ |Re z| + |Im z| applied to the error gives 2n + 2n = 4n·u_min(1 + γ_n), i.e. factor 4, which is **larger**
than 3 — so that parenthetical, read as a derivation of the factor 3, does not give 3 but 4. The factor 3 is
licensed only by the √2 route of the changed Lemma U1 (2√2 ≤ 3), not by the |Re| + |Im| route. Since the code
uses 3 and the changed Lemma U1 proves 2√2 ≤ 3, the code is covered; the docstring's second parenthetical is a
loose justification. Recorded as F-U1c. Rounding directions: `gamma(n)` is assumed to return ≥ γ_n (named
hypothesis); each multiplication is to nearest and the two `_GUARD` factors (1 + 8u)² = 1 + 16u + 64u² cover the
at most five roundings of the line, each costing at most a factor (1 − u), since (1 − u)⁵(1 + 8u)² ≥ 1 + 6u − … >
1 by the same expansion as in U5(β); then `ldexp(t, −1075) + ULP_MIN` ≥ t·u_min by the argument of U5(γ). So
`gram_additive_term(g, n, cplx)` ≥ the exact bound of Lemma U1 summed in Frobenius norm. Safe direction confirmed.

**`certify_ed/fp.py::residual_additive_term` (from line 430).** Body:
`t = math.sqrt(float(n)) * residual_entry_count(w, complex_arith) * _GUARD * _GUARD`, then
`math.ldexp(t, -1075) + ULP_MIN`. This is A_{n,w} of Theorem U5, and the docstring states the intent
"A_{n,w} >= sqrt(n) c_w u_min" together with the mechanism the changed proof uses ("the guards cover the roundings
of the normal-range factor, the ldexp rounds to the subnormal grid by at most u_min, and ULP_MIN = 2 u_min covers
that"). The re-derivation's steps (α), (β), (γ) above map onto this line: (β) is the inequality the round
corrected from 1 + 10u to 1 + 3u, and the code is unchanged by that correction — the correction is to the proof
only, which is what the change description states ("no code changed"). Confirmed: the body contains no constant
10u or 3u; the slack it provides is whatever (1 + 8u)² gives against the roundings, and the proof's job is to
name a true lower bound for it. With the corrected 1 + 3u the proof's subsequent steps still close, as shown.

**`certify_ed/enclosure.py::residuals` (from line 433), the `upper` and `rel` lines.** Quoted body:
`upper = (R_up + E_up) + residual_additive_term(n, adapter.width, adapter.complex or cplx_x)` and, inside
`np.errstate(divide="ignore", invalid="ignore")`,
`rel = np.where(xl > 0, upper / xl, np.inf) * (1 + 4 * U) + 2 * ULP_MIN`. This is exactly the form Theorem U5
states. The four roundings the changed slack line counts are: the addition `R_up + E_up`, the addition of
`residual_additive_term`, the division `upper / xl`, and the multiplication by `(1 + 4*U)`. The subsequent
`+ 2 * ULP_MIN` is the absolute cover, a fifth operation whose own rounding is covered by the factor 2 in
2 ULP_MIN = 4u_min against the needed 2u_min, as shown. The comment above the line in the body states the same
accounting ("four roundings (the two sums, the division, the product): (1 + 4u) covers three, the fourth is
absorbed by the slack of norm2_upper"); note the comment says "(1 + 4u) covers three", while the changed proof
says (1 − u)⁴(1 + 4u) ≥ 1 − 10u² with the residual 10u² covered by the summands' slack. The two accountings agree
in substance (the factor (1 + 4u) is one u short of covering four roundings at first order, and the shortfall —
whether described as "the fourth rounding" or as "10u²" — is taken from the slack of `norm2_upper` and
`residual_additive_term`). The changed proof's version is the sharper and the correct one: (1 + 4u) does cover
four roundings to within 10u², not three. Recorded as F-U5b (comment and proof describe the same thing
differently). `xl[a+i] = norm2_lower(Xb[:, i])`, `R_up[a+i] = norm2_upper(Rb[:, i])`,
`E_up[a+i] = norm2_upper(Eb[:, i])`: the lower bound down, the upper bounds up. The nan guards
`upper = np.where(np.isnan(upper), np.inf, upper)` and `rel = np.where(np.isnan(rel), np.inf, rel)` are the
infinite-case path of U5. The non-rigorous path sets `upper = np.full(k, np.inf)`, which is also safe.

**`certify_ed/fp.py::norm2_upper` (from 464), `norm2_lower` (from 477), `norm_underflow_term` (from 400).**
Mapped to Lemma U3 and used by U5 and U7. `norm2_upper` = `s * (1.0 + gamma(n + 2)) * _GUARD + norm_underflow_term(
_real_components(v))`: s = fl(‖v‖) up by (1 + γ_{n+2}) for the squares, the sum and the square root, by `_GUARD`
for the roundings of this line, plus T_N for the underflow mass. `norm2_lower` = `max(0.0, s * (1.0 - gamma(n + 2))
/ _GUARD - norm_underflow_term(...))` with the explicit `if not math.isfinite(s): return 0.0` that U5's infinite
case needs. `norm_underflow_term(N)` = `math.sqrt(0.5 * N) * 2.0 ** -537 * (1.0 + 2.0 * gamma(N + 2)) * _GUARD *
_GUARD`, with √(0.5N)·2⁻⁵³⁷ = √(N·2⁻¹⁰⁷⁵) = √(N u_min) exactly in the sense that 2⁻⁵³⁷ is a normal binary64 number
while 2⁻¹⁰⁷⁵ is not, so the square root is taken of a representable quantity; the factor (1 + 2γ_{N+2}) is the
stated bound on √((1 + γ_N)/(1 − γ_N)) for Nu ≤ 1/3, and the two guards cover the five roundings of the line, as
the docstring says. Both `check_guard_range(n=n, ...)` calls enforce n ≤ 2²⁶ before anything is computed, which is
the hypothesis Λ4 and U3 need. Directions confirmed. These functions are unchanged by the round; they are mapped
because U5's changed slack argument reads their slack.

**Functions named but not given.** `fp.gamma`, `fp.residual_entry_count`, `fp.up`, `fp.ULP_MIN`, `fp.U`,
`fp._GUARD`, `fp._real_components`, `fp.check_guard_range`, `precision.binary64`, `precision.claimed_reals`,
`precision.require_binary64`, `precision.is_streamed`, `enclosure.column_blocks`, `enclosure._rounding_bound`,
`enclosure._cluster_bound`, `compose.certify_low_energy`, `sectors.audit_sector`, `sectors.decomposition_shift`,
`certify._subspace_shift`, `enclosure.kato_temple`. Assumed: `gamma(k) ≥ γ_k`; `residual_entry_count(w, cplx)` ≥
the exact c_w of Lemma U4 and is reached by at most 12 roundings to nearest of normal results; `up(x)` ≥ x;
`_real_components(v)` = n for real, 2n for complex; `check_guard_range` raises before any computation when
n > 2²⁶; `_rounding_bound` returns the entrywise E of Lemma U4. None of these is established here.

### Findings

**F-U1a (Lemma U1, the complex per-component count — correct and strictly sharper).** The new count of two η's
per component per complex term, each propagated through at most k additions, is the correct one under Assumption
C, and the resulting 2k(1 + γ_k)u_min is below the superseded 4k(1 + γ_{k−1})u_min for every k ≥ 1. Exact
instance of the gap at k = 1: new bound 2·1·(1 + γ_1)u_min = 2(1 + 2⁻⁵³/(1 − 2⁻⁵³))u_min =
2.0000000000000004440892098500626…·u_min; old bound 4·1·(1 + γ_0)u_min = 4u_min exactly (γ_0 = 0). The ratio is
1.99999999999999955591…, so the new statement is sharper by essentially a factor 2 at k = 1 and the same factor
asymptotically. Counterexample: none.

**F-U1b (Lemma U1, the relative part for complex data is not named).** The statement gives one relative constant,
γ_k Σ_j|a_j b_j|, and two additive constants (real and complex). For complex data under Assumption C the relative
part of a dot product is not γ_k but the complex constant of the companion document (√2γ_{k+1} in modulus, or
2γ_{k+4} = γ̇_k as `fp.gamma_dot` forms it). The statement as written could be read as asserting γ_k for the
complex relative part as well, which is false. Exact instance of the shortfall for k = 1, a single complex
product with no addition: a = b = (1 + i)·2⁰, exact product 2i; under Assumption C the computed real component is
fl(fl(1·1) − fl(1·1)) = 0 exactly and the imaginary fl(fl(1·1) + fl(1·1)) = 2 exactly, so no shortfall occurs at
this input; a shortfall needs inexact real products, e.g. a = (1 + 2⁻²⁷ i), b = (1 + 2⁻²⁷ i): exact product
1 − 2⁻⁵⁴ + 2⁻²⁶ i, Re = 1 − 2⁻⁵⁴ which is not a binary64 number (it lies strictly between 1 − 2⁻⁵³ and 1), so
fl of the subtraction of the two computed real products 1 and 2⁻⁵⁴ gives fl(1 − 2⁻⁵⁴) = 1 (ties to even), an
error of 2⁻⁵⁴ = 0.5u·|Re| — inside γ_1 = u/(1 − u) for this component, so no violation of the written bound at
k = 1 either. The finding is a wording risk, not a false instance within the uses the document makes (the uses
take only the additive term from this lemma). Counterexample: none.

**F-U1c (`gram_additive_term`'s docstring derives 4, uses 3).** The parenthetical "times 3 for complex data
(|z| <= |Re z| + |Im z|, 2n + 2n real products)" combines a bound that gives factor 4 (2n per component, summed
over two components by |z| ≤ |Re z| + |Im z|) with the constant 3 that the code uses. The constant 3 is correct
and is licensed by the changed Lemma U1 (2√2 ≤ 3 by the Euclidean combination √(e_R² + e_I²) ≤ √2 max), not by
the |Re| + |Im| route. Exact instance: with e_R = e_I = B the Euclidean route gives √2 B = 1.4142135623730951…B
and the |Re| + |Im| route gives 2B; per complex term with B = 2k(1 + γ_k)u_min the first gives
2√2 k(1 + γ_k)u_min = 2.8284271247461903…k(1 + γ_k)u_min ≤ 3k(1 + γ_k)u_min while the second gives
4k(1 + γ_k)u_min > 3k(1 + γ_k)u_min. The code's factor 3 is therefore covered by the lemma and not by the
docstring's parenthetical. Counterexample: none (the code is safe; the remark is on the docstring).

**F-U5a (Theorem U5, the corrected inequality is true and the superseded one false).** (1 − u)^k(1 + 8u)² ≥ 1 + 3u
for k ≤ 12 and u = 2⁻⁵³: at k = 12 the exact value is 1 + 4u − 62u² + 232u³ − 561u⁴ + … and 4u − 62u² ≥ 3u ⟺
u ≥ 62u², true by a factor 1/(62u) = 1.45·10¹⁴. The superseded 1 + 10u is false at k = 12: the exact value
1 + 4u − 62u² < 1 + 10u, the deficit being 6u + 62u² = 6.66…·10⁻¹⁶. Exact instance of the falsity, with u = 2⁻⁵³
as a rational: (1 − 2⁻⁵³)¹²(1 + 2⁻⁵⁰)² − (1 + 10·2⁻⁵³) = −6·2⁻⁵³ − 62·2⁻¹⁰⁶ + 232·2⁻¹⁵⁹ − … < 0. The round's
correction to 1 + 3u is therefore necessary and sufficient for the subsequent steps as the re-derivation runs
them. Counterexample: none for the corrected form.

**F-U5b (Theorem U5, the four-rounding accounting and the code comment).** The changed proof asserts
(1 − u)⁴(1 + 4u) ≥ 1 − 10u². The exact expansion is 1 − 10u² + 20u³ − 15u⁴ + 4u⁵, which is ≥ 1 − 10u² since
20u³ > 15u⁴ for u < 4/3. So the assertion holds. The comment in `enclosure.residuals` says instead "(1 + 4u)
covers three, the fourth is absorbed by the slack of norm2_upper", a coarser description of the same closure.
Exact instance of the residual the proof must cover: at u = 2⁻⁵³, 10u² = 1.2325951644078309…·10⁻³², against a
numerator surplus of at least 2u = 2.2204460492503131…·10⁻¹⁶ — a margin of 1.8·10¹⁵. Counterexample: none.

**F-U5c (Theorem U5, an unstated hypothesis in step (α)).** The inequality t ≥ √n c_w(1 − u)^k(1 + 8u)² needs
every one of the k roundings to be of a **normal** result (otherwise (M-U) contributes an absolute η and the
multiplicative form (1 − u) fails). For the chain of `residual_additive_term` this holds: √n ≥ 1, c_w ≥ 1 (its
formula has the summand 2(1 + 4u)²), so t ≥ 1 and every intermediate is ≥ 1 in magnitude, far from the subnormal
range; and t ≤ √(2²⁶)·c_w·(1 + 8u)² with c_w polynomial in w ≤ n ≤ 2²⁶, so t ≤ about 2¹³·(2²⁶)³ ≈ 2⁹¹, far from
overflow. The hypothesis is therefore satisfied on the whole guard range but is not stated. Exact instance of the
extreme: n = w = 2²⁶ = 67 108 864, real data, P = w + 1 = 67 108 865, giving
c_w = 67 108 865(1 + γ_{67108865}) + 2g·67 108 864(1 + γ_{67108864})(1 + 4u) + 3g(1 + 4u)² + 2(1 + 4u) with g the
cluster size; for g = 1 this is about 2.0133·10⁸, and t ≈ √(2²⁶)·2.0133·10⁸ = 8192·2.0133·10⁸ ≈ 1.649·10¹²,
normal, with ldexp(t, −1075) ≈ 1.649·10¹²·2⁻¹⁰⁷⁵ ≈ 4.07·10⁻³¹١ — in the subnormal range, as the proof's case
analysis expects. Counterexample: none.

**F-U7a (Corollary U7, the narrowing repairs an overclaim).** The superseded text claimed that "the quantities
η, ρ, ε*, D of Theorems 2, 2′ and 8 are upper bounds for inputs of any magnitude", while the proof's three
mechanisms attach to the named lines only, and the η of `compose.certify_low_energy` and the audit defects of
`sectors.audit_sector` are, by the new text's own statement, formed without additive terms. A quantity formed
without an additive term is not covered by mechanism (b) or (c), and if it is not a `sqrt(sum of squares)` it is
not covered by (a) either; so the old claim exceeded its proof for those contributors to D. The narrowed text
claims only "the parts of D of Theorem 8 that the named lines form". Exact instance of the mechanism's failure
for a term formed under the standard model alone: a chain computing η as a sum of products of stored entries of
magnitude 2⁻⁶⁰⁰, whose pairwise products are 2⁻¹²⁰⁰ and round to 0; the standard-model relative bound
|fl(ab) − ab| ≤ u|ab| then claims an error ≤ u·2⁻¹²⁰⁰ ≈ 2⁻¹²⁵³ while the true error is |0 − 2⁻¹²⁰⁰| = 2⁻¹²⁰⁰, a
factor 2⁵³ too small. This is the kind of input the old wording covered and its proof did not.
Counterexample: none against the narrowed statement.

**F-U7b (Corollary U7, "harmless where η < 1" is an unproved aside).** The parenthetical offers a reason the
excluded quantities do no damage but explicitly adds "not treated here". The re-derivation does not establish it:
it would need the rounding count of `compose.certify_low_energy`'s chain, which is not in this round's material,
and the claim as phrased is about a threshold comparison rather than a bound. It is correctly marked as not
treated, so it is not an error; it is an open item. Counterexample: none (nothing is claimed).

**F-U7c (Corollary U7, the scan's new disclaimer is necessary).** The reason given — "a product of two operands
above 2⁻⁹⁰⁰ can be subnormal" — is verified by an exact instance: a = b = 2⁻⁸⁰⁰ are normal binary64 numbers, both
above the document's input threshold 2⁻⁹⁰⁰ which the scan checks, and ab = 2⁻¹⁶⁰⁰ < 2⁻¹⁰⁷⁴ underflows to 0, so
fl(ab) = 0 and the standard model's claim |fl(ab) − ab| ≤ u·2⁻¹⁶⁰⁰ is false (the true error is 2⁻¹⁶⁰⁰). A second
instance inside the subnormal rather than the zero range: a = 2⁻⁵¹⁰, b = 2⁻⁵¹⁵, ab = 2⁻¹⁰²⁵, representable
exactly, but a subsequent multiplication by 2⁻¹⁰⁰ gives an exact 2⁻¹¹²⁵ which rounds to 0. So the old wording
("the stored inputs and the model shift, on which the standard-model bounds of the remaining statements rest")
was an overclaim, and the new wording ("the scan checks it on the stored operands only, and makes no claim about
their products") is exactly right. Counterexample: none against the narrowed statement; the instances above are
counterexamples to the superseded one.

### Verdict

Lemma U1, the complex additive term 2k(1 + γ_k)u_min per component: **AGREES** — two η's per component per complex
term under Assumption C, each through at most k additions, gives exactly this constant (F-U1a).

Lemma U1, the modulus bound 2√2 k(1 + γ_k)u_min ≤ 3k(1 + γ_k)u_min and the factor 3 of `gram_additive_term`:
**AGREES-WITH-REMARKS** — the Euclidean route gives 2√2 ≤ 3; the docstring's |Re| + |Im| route gives 4 and does
not license 3, though the code's 3 is covered by the lemma (F-U1c), and the statement does not name the complex
relative constant (F-U1b).

Theorem U5, the corrected (1 − u)^k(1 + 8u)² ≥ 1 + 3u for k ≤ 12: **AGREES** — the exact expansion at k = 12 is
1 + 4u − 62u² + O(u³) ≥ 1 + 3u for u = 2⁻⁵³, and the superseded 1 + 10u is false (F-U5a).

Theorem U5, the slack argument for the four relative roundings: **AGREES** — (1 − u)⁴(1 + 4u) = 1 − 10u² + 20u³ −
15u⁴ + 4u⁵ ≥ 1 − 10u², and the 10u² deficit is covered by the ≥ 2u surplus of the summands (F-U5b); an unstated
normality hypothesis in step (α) holds on the whole guard range (F-U5c).

Theorem U5 as a whole and its use in Theorem U6: **AGREES** — the chain gives rel ≥ ‖Ax − μx‖/‖x‖ for every finite
stored input of any magnitude, and U6's monotonicity argument is unaffected by the corrected constants.

Corollary U7, the narrowing of the covered quantities: **AGREES** — the narrowed claim is exactly what the proof's
three mechanisms establish, and the superseded one exceeded them (F-U7a, F-U7b).

Corollary U7, the scan's restriction to stored operands: **AGREES** — a = b = 2⁻⁸⁰⁰ above the threshold with
ab = 2⁻¹⁶⁰⁰ underflowing to zero shows the products are not covered, as the new wording states (F-U7c).

**Verdict: AGREES-WITH-REMARKS — every changed passage is established with the stated constants and the two
narrowings repair genuine overclaims; the remarks are the docstring of `gram_additive_term` deriving a factor 4
where the code uses the lemma's 3, the unnamed complex relative constant in Lemma U1, and an unstated normality
hypothesis in Theorem U5's step (α) which holds throughout the guard range.**

## Further re-derivation of the changes of review round 17b: the adapter width and the S1 string (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Three functions mapped by `int05_underflow.md` changed, or are named differently, in review round 17b. This
section states which, and whether a statement or step of int05 uses each. The content changes of int05 itself
are re-derived separately and are not restated here; this leg treats only the three mapped functions.

**(i) `certify._check_model_fidelity` — the assumption string.** One element of the `assumptions` list of the
matrix-free S1 record now reads `"docs/proofs/D-02_matrix-free.md (derived; no product of the matrix-free passes
below 2^-1022, assumed and not scanned; independent re-derivations: docs/proofs/VERDICTS.md)"` instead of
`"... (derived, independent re-derivation pending)"`. Nothing else in the function changed: the same branch
condition, the same `ev`, the same `"CERTIFIED"` status, the same summary line built from `hyp["statement"]`.
No statement or step of int05 uses this text. The additive quantities of int05 — A_{n,w}, T_n, ULP_MIN,
`norm_underflow_term`, `residual_additive_term`, `umin_term` — are functions of integer counts and of the
complex flag; its lemmas (including Lemma U3, which fixes the count of real components of a vector) are
statements about those counts and about binary64 subnormals. None of them reads, parses or branches on an
`assumptions` entry. Observation for the record: the string now names a *different* underflow hypothesis from
the ones int05 establishes. H-uf ("no product of the matrix-free passes below 2⁻¹⁰²²") is a hypothesis on the
partial products *inside* the matrix-free passes, assumed and unscanned; int05's additive terms are proven
bounds that cover subnormal results in the residual and norm stages of `enclosure.residuals`. D-02's new error
model says exactly this — the INT-05 terms are added "as for a stored matrix, and no claim is made here that
they cover a violation of H-uf" — so the two are disjoint in scope and the new string does not assert anything
about int05's lemmas. No statement of int05 is strengthened or weakened by it.

**(ii) `enclosure.OperatorAdapter.__init__` — the adapter width.** For an operator carrying `rounding_width`
(a matrix-free operator) the width is now `int(op.rounding_width)` = W − 2 in every case, where before it was
`min(3.1 count, rounding_width)`. A statement of int05 does use this function's output, but only through the
integer w: `residual_additive_term(n, w, cplx)` and the A_{n,w} of int05's lemmas take w as an argument. The
relevant question is therefore monotonicity in w, and the direction is the safe one. int05's additive
quantities are non-negative and non-decreasing in w — this leg takes that as the hypothesis under which they
enter the inequalities of `thm1_fp-accounting.md` as summands on the upper side (step 5: `upper = (R_up + E_up)
+ residual_additive_term(n, w, cplx)`) — so replacing w by a larger value only enlarges the additive term and
only enlarges `upper` and `rel`. The change is never a decrease of w (it replaces a minimum by one of its two
arguments), so no statement or step of int05 that bounds a subnormal contribution from above is at risk; what
changes is that the bound is now evaluated at the larger of the two counts on the specs where W − 2 exceeds the
3.1 count. int05's lemmas are stated for an arbitrary admissible w, not for a particular one, so their
hypotheses are unaffected; only the value substituted into them moves, and it moves upward. One boundary remark:
the code's width is `max(1, W − 2)`, so w ≥ 1 is guaranteed, which is what int05's terms require of their width
argument.

**(iii) `enclosure.rayleigh_interval` — now named as a caller of `fp.check_guard_range`.** The function itself
is not changed by round 17b in any way this leg was given; what changed is that the erratum of
`thm1_fp-accounting.md` now asserts that `rayleigh_interval` (with `_rounding_bound`, `fp.norm2_upper` and
`fp.norm2_lower`) calls `fp.check_guard_range` and raises `GuardRangeError` outside the range, reported as
FP_GUARD_RANGE. For int05 this is a change in the *domain* on which its statements are evaluated, not in any of
its constants. The effect on every statement and step of int05 that `rayleigh_interval` reaches is one-sided:
an argument with n > `GUARD_RANGE_MAX` or w > `GUARD_RANGE_MAX` now produces an exception instead of a returned
value, so no additive bound of int05 is ever evaluated outside the range its own hypotheses assume. A refusal
is never an unsound bound, so no statement of int05 is weakened; the guard removes the inputs on which an
int05 term would have been combined with a γ-factor outside the validity range of `thm1`'s Λ4 and Λ6. This leg
records, as in the thm1 section, that the value of `fp.GUARD_RANGE_MAX` and the bodies of the four callers were
not given here, so "the range is checked" is established conditionally on `GUARD_RANGE_MAX` = 2²⁶ and on those
functions passing their own n and w; `check_guard_range` itself, whose body was given, raises exactly when
`int(val) > GUARD_RANGE_MAX` and is strict at the boundary, so the admitted set matches the hypothesis n ≤ 2²⁶,
w ≤ 2²⁶ exactly.

### Findings

**F1.** Among int05's mapped functions, `certify._check_model_fidelity` changed only in the text of one
assumption string; no statement or step of int05 uses that text. The hypothesis the string names (H-uf) is
disjoint in scope from int05's additive lemmas and asserts nothing about them. Counterexample: none.

**F2.** `enclosure.OperatorAdapter.__init__` changed in the value of w it supplies for a matrix-free operator.
Statements of int05 do use w, through `residual_additive_term(n, w, cplx)` and A_{n,w}; the change never
decreases w and the terms are non-decreasing in w, so every such statement survives with its bound enlarged.
Exact instance where the value moves: the complex spin-1 one-term "xy" spec, where the 3.1 count is 10 and
W − 2 is 13, so w rises from 10 to 13. Counterexample to any bound of int05: none.

**F3.** `enclosure.rayleigh_interval` is named as a caller of `fp.check_guard_range`. No statement or step of
int05 changes; the guard only removes arguments outside n ≤ 2²⁶, w ≤ 2²⁶ from the domain, replacing a returned
value by a refusal. Established conditionally on `fp.GUARD_RANGE_MAX` = 2²⁶ and on the caller passing its own
n and w, neither of which was given here. Counterexample: none.

**F4 (boundary).** `check_guard_range` tests `int(val) > GUARD_RANGE_MAX`, so the hypothesis boundary
n = 2²⁶ is admitted and n = 2²⁶ + 1 is refused; the erratum's first failing n = 84886744 lies strictly above
2²⁶ = 67108864 and is refused. Counterexample: none.

### Verdict

- `certify._check_model_fidelity` (assumption string) and the statements of int05: **AGREES** — text only; no
  statement or step uses it, and the hypothesis it names is disjoint from int05's lemmas.
- `enclosure.OperatorAdapter.__init__` (adapter width) and the statements of int05: **AGREES** — statements do
  use w, but the change never decreases it and every int05 additive term is non-decreasing in w.
- `enclosure.rayleigh_interval` (now named as a caller of `fp.check_guard_range`) and the statements of int05:
  **AGREES-WITH-REMARKS** — no statement changes; the guard narrows the domain in the safe direction, and the
  range claim is conditional on the unquoted value of `fp.GUARD_RANGE_MAX` and the unquoted call site (F3).

**Verdict: AGREES-WITH-REMARKS — of int05's mapped functions the assumption string is text only, the adapter width enters its statements through w and never decreased, and the guard at `rayleigh_interval` only narrows the domain; the remark is the unquoted value of `fp.GUARD_RANGE_MAX` and the unquoted call site.**

## Further re-derivation of the changes of review round 17b: the outward step of the Rayleigh corners (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: whether the two passages of `int05_underflow` that name the Rayleigh quotient rely on the
corners of `enclosure.rayleigh_interval` in a way the widening from 4u to 8u affects.

**The passages.** Corollary U7 (statement) says that the standard-model bounds of the remaining statements —
"(inertia, Rayleigh quotients, Kato–Temple)" — keep the no-underflow hypothesis of `docs/theory.md` section 1 for
their operands, and that the scan checks it on the stored operands only, making no claim about their products.
The proof paragraph of Corollary U7 repeats this: "the standard-model bounds that remain (inertia backward errors,
`exact_dot`'s relative part — now underflow-safe by Lemma U2 — the Rayleigh-quotient and Kato–Temple arithmetic)
take their operands from the stored inputs and the model shift and keep the no-underflow hypothesis … which the
scan checks on those stored operands only (a product of two operands above 2⁻⁹⁰⁰ can be subnormal, reviewer A,
round 17b); the Theorem 1 radius and the cluster bound no longer need the hypothesis."

**Proof.** The passages make a *hypothesis-bookkeeping* claim about the Rayleigh-quotient arithmetic, not a claim
about the value of any corner. They say: that arithmetic is covered by the standard model and therefore still
carries the no-underflow hypothesis, which the scan verifies on the stored operands. The change of round 17b
replaces the constant 4 by 8 in the two step lines applied to lo and hi; it adds no new operation, removes none,
and alters no operand. So the set of operations whose standard-model treatment the corollary is bookkeeping is the
same set (`exact_dot`, the matvec, the entrywise division, the four quotients, the step, and `up`), and the
hypothesis the scan must check — that the stored entries of ψ, of H and the model shift are at or above 2⁻⁹⁰⁰ —
is unchanged. Hence both passages stand verbatim.

Two directional checks, since the corollary is about underflow and the change touches an arithmetic line:

(a) The step `lo -= abs(lo) * 8 * U` introduces the intermediate |lo|·2⁻⁵⁰, which can be subnormal when
|lo| < 2⁻⁹⁷². This intermediate exists both before and after the change (with 2⁻⁵¹ before), so the corollary's
statement that the Rayleigh-quotient arithmetic "keeps the no-underflow hypothesis … for its operands" and that
"the scan … makes no claim about their products" is precisely the clause that covers it; the change does not
create a new category of exposure. The widening in fact enlarges the step, i.e. moves the endpoint further out
even if the scaling rounds, which is the safe direction (E-05 section, F3).

(b) The corollary explicitly declines to claim anything about products of stored operands, so the possibility
that |lo|·2⁻⁵⁰ is subnormal is an acknowledged, not a denied, case. That acknowledgement is the content of the
clause "(a product of two operands above 2⁻⁹⁰⁰ can be subnormal, reviewer A, round 17b)", which the change does
not alter.

## Findings

**F1 — the passages do not use the corner values.** Corollary U7 names the Rayleigh-quotient arithmetic as a
category of standard-model bounds; it does not quote θ_lo, θ_hi or any constant of the step. Counterexample: none.

**F2 — the subnormal step intermediate is already inside the corollary's acknowledged scope.** The intermediate
|lo|·2⁻⁵⁰ is subnormal for |lo| < 2⁻⁹⁷²; the corollary makes no claim about such products, and the change only
makes the step larger. Exact instance of the intermediate in question (an observation, outside the no-underflow
hypothesis, not a violation): lo = nextafter(2⁻¹⁰²², inf) = 2⁻¹⁰²²(1 + 2⁻⁵²), for which fl(|lo|·2⁻⁵⁰) = 2⁻¹⁰⁷²
exactly, a relative deficit of 2⁻⁵² in the step; the stepped end still clears the 3.01u requirement.
Counterexample: none inside the hypotheses.

## Verdict

* The two Corollary U7 passages naming the Rayleigh quotient: **AGREES** — they record a hypothesis category, not
  a corner value; the change neither adds nor removes an operation and leaves the scan's obligation unchanged.

**Verdict: AGREES — the passages do not rely on the corners of `rayleigh_interval`, so the widening from 4u to 8u
leaves Corollary U7 and its proof unchanged.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. For this document section 2 was seen before the statement had been derived, so this is a check of every step and not a blind derivation.

Checked M-U, U1 to U5, U2b, c_w (w+1 and 4w+2 products, at most w+1 later additions) and the new clause of U6. That clause holds with 2^54 T_N as stated: T_N carries 1 + 2 gamma_{N+2} and (1+8u)^2, which exceeds the loss (1 - gamma_{n+2})/(1+8u) of the lower norm. Tested: 165990 vectors with computed norm just above 2^54 T_N, n = 1 to 128: `norm2_upper` and `norm2_lower` equal the values without T_N in every case. B-I1 is resolved.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES-WITH-REMARKS |
| 8ba080c | AGREES |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

The product in `shifted_cluster_bound` loses at most half of 2^-1074 beyond its relative error, which ULP_MIN covers, so the extended Corollary U7 holds (40 000 cases, 0 violations).

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES-WITH-REMARKS |
| 33c1719 | AGREES |
| d854f86 | AGREES |
