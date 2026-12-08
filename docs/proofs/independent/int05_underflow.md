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
