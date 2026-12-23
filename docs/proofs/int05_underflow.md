# INT-05: the Theorem 1 radius under the underflow-tolerant model

Derivation document in the D-59 format. Notation as in `docs/proofs/thm1_fp-accounting.md` (A, x, μ, r = Ax − μx,
a_i = (|A||x|)_i, q_i = |μx_i|, w, g, γ_k, u = 2⁻⁵³, Rc the computed residual, E the computed entrywise bound).
New symbols: u_min := 2⁻¹⁰⁷⁵; ULP_MIN := 2⁻¹⁰⁷⁴ (the smallest positive binary64 number, = 2u_min); F the set of
binary64 numbers.

## 1 Statement

**The problem (CHANGELOG 3.2.0.dev0, INT-05).** The standard model fl(z) = z(1 + δ) fails when the exact result z
is below 2⁻¹⁰²² in magnitude: the rounding error is then absolute (≤ 2⁻¹⁰⁷⁵), not relative. Routine LAPACK
eigenvectors have entries of order 10⁻²⁶⁵ (numerical zeros of a symmetry sector), their squares and products
with matrix entries fall into that range, and the intermediate quantities of the Theorem 1 evaluation (the
residual entries, the entrywise bound E, the squares inside the norms) do not satisfy the no-underflow
hypothesis as it was stated for the inputs (magnitudes ≥ 2⁻⁹⁰⁰). The question was whether to flag such inputs
(INCONCLUSIVE for almost every LAPACK input) or to carry the absolute term through the bound. This document
does the second.

**Model (M-U), derived from IEEE 754 binary64 semantics.** For x, y ∈ F and op ∈ {+, −, ×, ÷, √} (√ unary) whose
exact result z is finite and below the overflow threshold,

    fl(z) = z(1 + δ) + η,   |δ| ≤ u,   |η| ≤ u_min,   δη = 0,
    and η = 0 for op ∈ {+, −}.

(A fused multiply-add fl(xy + z) satisfies the same bound with one (δ, η) pair.) Higham 2002 §2.5 gives a model of
this form (eq. (2.6) there, with the constant written as u times the underflow threshold); the statement above
is proved below from the binary64 format and does not rely on that text.

**Lemma U1 (dot products).** For a sum of k products Σ_j a_j b_j evaluated in any order, with or without FMA, |fl(Σ) −
Σ| ≤ γ_k Σ_j |a_j b_j| + k(1 + γ_{k−1}) u_min. For complex data (each complex product four real products, two of which
enter each component) the additive term is at most 2k(1 + γ_k) u_min in each component, hence at most 2√2 k(1 + γ_k)
u_min ≤ 3k(1 + γ_k) u_min in modulus, the bound that `gram_additive_term` uses (factor 3); for non-negative real terms
(|A||x|) the relative part has no cancellation.

**Lemma U2 (a tiny product).** If |a||b| ≥ 2⁻⁹⁶⁸ and a, b are normal binary64 numbers, Dekker's TwoProduct
(`fp._two_product`) returns p, e with p + e = ab exactly. If |fl(ab)| < 2⁻⁹⁶⁷ then |ab| < 2⁻⁹⁶⁶. If |fl(ab)| ≥ 2⁻⁹⁶⁷ and
one factor is subnormal, the other has magnitude ≥ 2⁵⁴, and (2⁶⁰a, 2⁻⁶⁰b) (or the mirror pair) are normal
numbers with the same exact product. Consequently `fp.exact_dot(x, y)` returns (s, err) with |s − xᴴy| ≤ err for
all inputs whose intermediates stay below the overflow threshold; Lemma U2b extends this to every input whose products
round to finite values and whose retained sum (the products with |fl(a_j b_j)| ≥ 2⁻⁹⁶⁷, each real component) rounds
into the range. (Corrected
2026-11-21: the statement read "for all inputs"; at the top of the range `exact_dot` returned nan or inf, see Lemma U2b.)

**Lemma U2b (the top of the range; added 2026-11-21, UNVERIFIED, D-12).** Let H_F := 2⁹⁹⁵ (`HUGE_FACTOR`) and
H_P := 2⁹⁹⁶ (`HUGE_PRODUCT`), and let a, b be normal binary64 numbers with fl(ab) finite and |fl(ab)| ≥ 2⁻⁹⁶⁷.
(i) If |a|, |b| < H_F and |fl(ab)| < H_P, every intermediate of TwoProduct is below 2¹⁰²⁴ in magnitude, and p + e = ab.
(ii) Otherwise order the pair so that |a| ≥ |b|. If |fl(ab)| < H_P, then (2⁻⁶⁴a, 2⁶⁴b) are normal numbers with the
same product that satisfy (i). If |fl(ab)| ≥ H_P, then (2⁻⁶⁴a, b) satisfy (i); for its split (p′, e′),
2⁶⁴p′ = fl(ab) and 2⁶⁴p′ + 2⁶⁴e′ = ab, both products by 2⁶⁴ exact.
(iii) For finite terms t_j, `fp.exact_sum` returns the binary64 number nearest to Σ t_j (ties to even) when that
number is finite, and nan otherwise: `math.fsum` where its partial sums do not overflow, else the integer sum of the
t_j·2¹⁰⁷⁴ divided once by 2¹⁰⁷⁴ (`fp._wide_sum`); the cascade accepts its float result h only when the remainder lies
strictly inside the rounding interval of h, whose boundary on the overflow side at h = ±BIG is ±(BIG + 2⁹⁷⁰).
(iv) The complex error term is fl(2u·fl(|Re s| + |Im s|)) as before, and fl(fl(2u|Re s|) + fl(2u|Im s|)) where
|Re s| + |Im s| overflows (no intermediate then exceeds 2u·BIG).
Implementation hypotheses of (iii), properties of CPython rather than of IEEE 754: (H1) the true division of two Python
integers is correctly rounded (to nearest, ties to even) and raises OverflowError when the rounded quotient is not
finite; (H2) `math.fsum` of finite floats, when it returns a finite value, returns the correctly rounded exact sum (it raises
OverflowError when a partial sum overflows; a value that is not finite takes the integer route as well, corrected
2026-11-22). The verify script checks the result of (iii) against both neighbours in exact
rational arithmetic, which does not use (H1).
Consequently the pair (s, err) of `fp.exact_dot(x, y)` is finite exactly when every product rounds to a finite value
and each real component of the retained sum Σ' a_j b_j (the pairs with |fl(a_j b_j)| ≥ 2⁻⁹⁶⁷, Lemma U2) rounds into
the range, and then |s − xᴴy| ≤ err (real) or |Re s − Re xᴴy| + |Im s − Im xᴴy| ≤ err (complex). The exact inner
product differs from the retained sum by less than n_tiny·2⁻⁹⁶⁶, so at the midpoint BIG + 2⁹⁷⁰ one can round into the
range and the other not (corrected 2026-11-22: the statement named the exact components; x = (BIG, 2⁹⁷⁰, 2⁻⁵⁰⁰),
y = (1, 1, −2⁻⁵⁰⁰) gives nan although xᴴy rounds to BIG, and the mirror case a finite pair whose bound holds).

**Lemma U3 (norms).** For a stored vector v with N real components (N = n real entries or 2n for n complex
entries), s := `np.linalg.norm(v)` satisfies

    s ≥ (‖v‖ √(1 − γ_N) − √(N u_min (1 + γ_N)))(1 − u),   s ≤ (‖v‖ √(1 + γ_N) + √(N u_min (1 + γ_N)))(1 + u),

and with T_N := `norm_underflow_term(N)` ≥ √(N u_min)·√((1 + γ_N)/(1 − γ_N)):
`norm2_upper(v)` ≥ ‖v‖ and `norm2_lower(v)` ≤ ‖v‖ for every finite stored v (any magnitude). When the computed sum
of squares fl(Σ v_j²) overflows, `norm2_upper(v)` = +∞ and `norm2_lower(v)` = 0 (the two inequalities above hold
trivially, and the two bounds above for s do not apply, since s = +∞).

**Lemma U4 (the residual entry).** With c_w := `residual_entry_count(w, cplx)` (section 3), the computed quantities
of `enclosure.residuals` satisfy |Rc_i − r_i| ≤ E_i + c_w u_min for every entry i, for inputs of any magnitude.

**Theorem U5 (Theorem 1-fl under (M-U)).** For every finite stored A, x ≠ 0, μ (no magnitude hypothesis),
`rel_bound` ≥ ‖Ax − μx‖/‖x‖, where `rel_bound` is +∞ when `xl` = 0 (in particular when the squared norm of x
overflows) or when `upper` is not finite, and otherwise `rel` is formed as

    upper = fl(fl(R_up + E_up) + A_{n,w}),  A_{n,w} := `residual_additive_term(n, w, cplx)` ≥ √n c_w u_min,
    rel = fl(fl(upper / xl)(1 + 4u)) + 2 ULP_MIN.

**Theorem U6 (radii never shrink).** Let rel_old be the value of the same evaluation without T_N, A_{n,w} and ULP_MIN, which is the 3.2.0.dev0 code (its text is frozen in
`tests/_enclosure_reference.py`) returns for the same input and rel_new the value of this branch. Then
rel_new ≥ rel_old, and rel_new − rel_old ≤ D with

    D := 2(1 + 8u)[(2T_N + A_{n,w})/xl_new + (R_up + E_up) T_N/(xl_new · xl_old)] + 4 ULP_MIN

(T_N the norm term of Lemma U3; R_up, E_up, xl the old intermediates). If fl(a + t) = a holds in each of the
additions of the new terms (a = the norm of the residual and of E before T_N is added, R_up + E_up before A_{n,w}, the
quotient before 2 ULP_MIN) and fl(xl_old − t) = xl_old in `norm2_lower`, the two values are bit-identical; this is the
case when each of ‖Rc‖, ‖E‖ and ‖x‖ as computed exceeds 2⁵⁴ T_N and the radius exceeds 2⁻¹⁰¹⁸.

**Corollary U7 (the other additive terms).** With `gram_additive_term`, the `+ k ULP_MIN` of `_cluster_bound`,
`compose.certify_low_energy`, `sectors.decomposition_shift` and `certify._subspace_shift`, and `norm2_upper` in place
of `up(sqrt(sum of squares))`, the quantities η, ρ and ε* of Theorems 2 and 2′ and the parts of D of Theorem 8 that the
named lines form are upper bounds for inputs of any magnitude (the η of `compose.certify_low_energy` and the audit
defects of `sectors.audit_sector` that enter D are formed without additive terms and keep the standard-model
hypothesis; harmless where η < 1, not treated here, reviewer C, round 17b); the UNDERFLOW_RISK scan is reduced to the
stored inputs and the model shift. The standard-model bounds of the remaining statements (inertia, Rayleigh quotients,
Kato–Temple) keep the no-underflow hypothesis as `docs/theory.md` section 1 states it, for their operands; the scan
checks it on the stored operands only, and makes no claim about their products.

## 2 Proof

**(M-U).** F consists of 0, ±m·2^e with 2⁵² ≤ m < 2⁵³ and −1074 ≤ e ≤ 971 (normal numbers, |z| ≥ 2⁻¹⁰²²), and
±m·2⁻¹⁰⁷⁴ with 1 ≤ m < 2⁵² (subnormal numbers, |z| < 2⁻¹⁰²²). Round-to-nearest returns the element of F nearest
to z (ties to even). If 2^e ≤ |z| < 2^{e+1} with e ≥ −1022, the elements of F in that binade are spaced 2^{e−52}
apart and |z| itself lies between two of them (or on one), so |fl(z) − z| ≤ 2^{e−53} ≤ 2⁻⁵³|z| = u|z|: δ = (fl(z) − z)/z,
η = 0. If |z| < 2⁻¹⁰²², the elements of F below 2⁻¹⁰²² (including 0 and ±2⁻¹⁰²² itself) are spaced 2⁻¹⁰⁷⁴ apart, so
|fl(z) − z| ≤ 2⁻¹⁰⁷⁵ = u_min: δ = 0, η = fl(z) − z. This is the binary64 definition of round-to-nearest (IEEE
754-2008 §4.3.1, §3.4); nothing else is used. For + and −: every element of F is an integer multiple of 2⁻¹⁰⁷⁴
(normal numbers m·2^e with e ≥ −1074 included), so x ± y is an integer multiple of 2⁻¹⁰⁷⁴; if |x ± y| < 2⁻¹⁰²² it is
one of the subnormal numbers or 0, hence in F, and fl(x ± y) = x ± y: η = 0 and δ = 0; if |x ± y| ≥ 2⁻¹⁰²² the
relative case applies with η = 0. For an FMA the exact xy + z is rounded once, so the same case analysis
applies to it. ∎

**Lemma U1.** Write p̂_j = a_j b_j(1 + δ_j) + η_j for the computed products (or, with FMA, attach (δ_j, η_j) to the
operation that consumes the product). The partial sums involve only additions, whose errors are relative (η = 0 by
(M-U)); each p̂_j passes through at most k − 1 of them, acquiring a factor (1 + θ^{(j)}), |θ^{(j)}| ≤ γ_{k−1} (Higham
Lemma 3.1). Hence fl(Σ) = Σ_j a_j b_j(1 + δ_j)(1 + θ^{(j)}) + Σ_j η_j(1 + θ^{(j)}), and |(1 + δ_j)(1 + θ^{(j)}) − 1| ≤
γ_k (Lemma 3.3), |Σ_j η_j(1 + θ^{(j)})| ≤ k u_min(1 + γ_{k−1}). For complex products each component is a sum of two
real products with one addition, so two η's enter each component per complex term, and each passes through at most k
additions (the one inside the complex product and the k − 1 between the terms): per component the additive part is at
most 2k(1 + γ_k)u_min, in modulus at most 2√2 k(1 + γ_k)u_min ≤ 3k(1 + γ_k)u_min, which `gram_additive_term` uses
(factor 3, section 3; the statement before review round 17b gave the cruder 4k(1 + γ_{k−1})u_min per component, and
this proof reconciled the two in an editorial remark). ∎

**Lemma U2.** *Grid argument.* Let a, b be normal with ulp(a) = 2^{e_a−52}, ulp(b) = 2^{e_b−52} (2^{e_a} ≤ |a| < 2^{e_a+1}).
Veltkamp's split of a normal a (c = fl(Sa), a_h = fl(c − fl(c − a)), a_l = fl(a − a_h), S = 2²⁷ + 1): c and c − a have
magnitude ≈ 2²⁷|a| ≥ 2⁻⁹⁹⁵, so their roundings are relative and the classical argument (Dekker 1971; Higham 2002
§27.1 / Muller et al., *Handbook of Floating-Point Arithmetic*, Algorithm 4.9) applies unchanged: a_h has at most
26 significant bits, a_l at most 27, a = a_h + a_l exactly, and a_h, a_l are multiples of ulp(a) (a_l = a − a_h is
such a multiple with ≤ 27 bits, hence representable whatever its magnitude, since ulp(a) ≥ 2⁻¹⁰⁷⁴). Every
quantity of the product part (p = fl(ab), a_h b_h, p − a_h b_h, a_l b_h, …, a_l b_l and the differences) is an
integer multiple of G := ulp(a)·ulp(b) with fewer than 2⁵³ multiples in magnitude (this is the content of the
classical proof: each intermediate is exactly representable *as a 53-bit number on the grid G*). A multiple
k·G with |k| < 2⁵³ is in F if G ≥ 2⁻¹⁰⁷⁴ (then it is a subnormal or a normal number: its lowest set bit is at
least 2⁻¹⁰⁷⁴) and |kG| < 2¹⁰²⁴. Now G = 2^{e_a+e_b−104} ≥ 2⁻¹⁰⁷⁴ iff e_a + e_b ≥ −970, and |ab| ≥ 2⁻⁹⁶⁸ gives
e_a + e_b ≥ log₂|ab| − 2 ≥ −970. So every intermediate of TwoProduct is computed exactly and p + e = ab. *Tiny
products.* |fl(ab)| < 2⁻⁹⁶⁷ gives |ab| ≤ |fl(ab)|(1 + u) + u_min < 2⁻⁹⁶⁶ by (M-U) (either case). *Rescaling.* If
|fl(ab)| ≥ 2⁻⁹⁶⁷ then |ab| ≥ 2⁻⁹⁶⁷(1 − u) − u_min ≥ 2⁻⁹⁶⁸; if |a| < 2⁻¹⁰²² then |b| ≥ 2⁻⁹⁶⁸/2⁻¹⁰²² = 2⁵⁴; a·2⁶⁰ is exact
(a subnormal has ≤ 52 significant bits and the result ≥ 2⁻¹⁰¹⁴ is normal) and b·2⁻⁶⁰ is exact (b ≥ 2⁵⁴ normal,
the result ≥ 2⁻⁶ normal); both factors are then normal and the product is unchanged, so the grid argument
applies. Two subnormal factors give |ab| < 2⁻²⁰⁴⁴, a tiny product. *exact_dot.* The pairs with |fl(a_j b_j)| ≥
2⁻⁹⁶⁷ are rescaled where needed and split exactly into (p_j, e_j); `exact_sum` returns the correctly rounded sum
of all p_j, e_j (its TwoSum steps are exact in every range by (M-U) for additions; `math.fsum` is exact-then-
rounded), so |s − Σ_big a_j b_j| ≤ u|Σ_big| ≤ u|s|(1 + u) ≤ 2u|s| for a real result (and for a complex one the
code's 2u(|Re s| + |Im s|), whose rounding costs at most a factor 1 − u; wording corrected 2026-11-21, it read
2u|Re s| + 2u|Im s|); the left-out pairs contribute at most n_tiny·2⁻⁹⁶⁶ = n_tiny·`TINY_BOUND` in modulus,
which is added to err. ∎

**Lemma U2b.** *(i)* With S = 2²⁷ + 1 and |a| < 2⁹⁹⁵, |Sa| < 2¹⁰²³, so c = fl(Sa) and c − a are finite and the
roundings are relative, as in the proof of Lemma U2. The split gives |a_h| ≤ |a|(1 + 2⁻²⁶) and |a_l| ≤ 2⁻²⁶|a|
(likewise for b), hence every product of the parts is at most |ab|(1 + 2⁻²⁶)² < 2⁹⁹⁶(1 + 2⁻²⁴) < 2¹⁰²⁴ in magnitude,
and the differences formed from them are bounded by the same quantity plus |p| ≤ |fl(ab)| < 2⁹⁹⁶ (Dekker's proof
bounds each by the larger of its operands). Together with the lower end of Lemma U2 (|ab| ≥ 2⁻⁹⁶⁸), every intermediate
is an integer multiple k·G of G = ulp(a)ulp(b) ≥ 2⁻¹⁰⁷⁴ with |k| < 2⁵³ and |kG| < 2¹⁰²⁴, hence in F, and p + e = ab.
*(ii)* The swap changes neither the product nor p + e. A pair with a subnormal factor is rescaled first (Lemma U2);
afterwards both factors are normal and the larger is at most 2⁹⁶⁴ in magnitude, so such a pair reaches (ii) only
through |fl(ab)| ≥ H_P, which a subnormal factor excludes (|ab| < 2⁻¹⁰²²·2¹⁰²⁴ = 4); hence both factors are normal in
(ii). *Large factor, product below H_P:* |a| ≥ H_F gives |b| ≤ |ab|/|a| < 2⁹⁹⁶(1 + u)/2⁹⁹⁵ < 4, so 2⁶⁴|b| < 2⁶⁶;
2⁻⁶⁴a ≥ 2⁹³¹ is normal, so both multiplications by powers of two are exact (no result leaves the normal range or
exceeds 2¹⁰²⁴), the product is unchanged, and both new factors are below H_F: (i) applies. *Product at least H_P:*
|ab| ≥ 2⁹⁹⁶(1 − u) and |ab| < 2¹⁰²⁴ (fl(ab) is finite), so |a| ≥ √|ab| > 2⁴⁹⁷ and |b| ≤ √|ab| < 2⁵¹². Then 2⁻⁶⁴a is normal
(≥ 2⁴³³) and exact, below 2⁹⁶⁰ < H_F; the scaled product 2⁻⁶⁴ab lies in [2⁹³¹, 2⁹⁶⁰), so fl(2⁻⁶⁴ab) < H_P and (i) gives
p′ + e′ = 2⁻⁶⁴ab. Rounding commutes with multiplication by 2⁶⁴ on the normal range as long as the result is finite
(the binades map onto each other with their grids), so fl(ab) = 2⁶⁴ fl(2⁻⁶⁴ab) = 2⁶⁴p′, exactly, and finite by
hypothesis. e′ is a multiple of G′ = ulp(2⁻⁶⁴a)ulp(b) with fewer than 2⁵³ multiples and |e′| ≤ ulp(p′)/2, so 2⁶⁴e′ is a
multiple of 2⁶⁴G′ with the same count and |2⁶⁴e′| ≤ ulp(fl(ab))/2 ≤ 2⁹⁷⁰: it is in F, and 2⁶⁴p′ + 2⁶⁴e′ = 2⁶⁴(p′ + e′) = ab.
*(iii)* Every nonzero finite x ∈ F is m·2^{k−1074} with integers 0 < |m| < 2⁵³ and 0 ≤ k ≤ 2045: `np.frexp` gives
x = μ·2^ε exactly with ½ ≤ |μ| < 1, then m = μ·2⁵³ (exact, an integer) and k = ε + 1021; for a subnormal x, where
k < 0, m is a multiple of 2^{−k} and is replaced by m·2^k with k = 0, exactly. So x·2¹⁰⁷⁴ = m·2^k is an integer.
`fp._wide_sum` adds the m of equal k in int64 runs of at most 1024 terms, whose sums are below 1024·(2⁵³ − 1) < 2⁶³ in
magnitude and therefore exact, and adds the run sums times 2^k as Python integers, so the integer sum
N = Σ t_j·2¹⁰⁷⁴ is exact (corrected 2026-11-22: the terms were summed one at a time through `float.as_integer_ratio`,
and the text gave every x as num/2^k with "an odd or zero num", which an even integer x is not). Python's division of
two integers is correctly rounded (round to nearest, ties to even) and raises OverflowError when the rounded quotient
is not finite, so N/2¹⁰⁷⁴ is the nearest binary64 number to Σ t_j, or nan is returned. `math.fsum` is
exact-then-rounded where it returns a finite value (H2); where a partial sum or the result overflows it raises
OverflowError or returns a value that is not finite, and both take the integer route (corrected 2026-11-22: it read
that `math.fsum` raises whenever a partial sum or the result overflows).
In the cascade, the TwoSum steps are exact wherever none of their operations overflows (M-U for additions; the
robustness of TwoSum under overflow is not used); an operation that overflows, the sum or an intermediate of a
step whose sum is finite (terms −3·2⁹⁷⁰ and BIG: s = BIG − 2⁹⁷¹, but s + 3·2⁹⁷⁰ = BIG + 2⁹⁷⁰ rounds to infinity),
makes the sum or the error term of that step inf or nan, so h is not finite, and then the value is `_fsum`'s
(corrected 2026-11-22: it read "exact wherever their float sums are finite"). With finite h, Σ t_j = h + e + r with
|r| ≤ slack, and h is returned only if e ± slack lies strictly between −dn_gap and up_gap, the half-distances to the
neighbours of h. At h = BIG the neighbour above is the overflow: values at or above BIG + 2⁹⁷⁰ round to infinity
(the midpoint ties away from the odd significand of BIG), so up_gap = 2⁹⁷⁰ there (np.nextafter would give an infinite
gap); symmetrically at −BIG. *(iv)* Where |Re s| + |Im s| is finite the term is that of Lemma U2. Otherwise
fl(2u|z|) is exact for normal results and in error by at most u_min otherwise,
covered by the factor 2 of 2u (u|Re s| suffices for a correctly rounded component); 2u|Re s| ≤ 2u·BIG < 2⁹⁷², so the sum of
the two terms is finite, and rounding it costs at most a factor (1 − u), again within the factor 2. *Consequence.* The
pairs left out are those of Lemma U2. A product that does not round to a finite value makes `_two_product_split`
return the products themselves, so the sum is not finite; a component of the retained sum beyond the range makes
`exact_sum` return nan by (iii); in both cases err is not finite. Otherwise every split is exact by (i)–(ii), and the bound follows
as in Lemma U2. ∎

**Lemma U3.** S = fl(Σ v_j²) is a dot product of N non-negative terms: by Lemma U1 (real components; a complex
vector's norm is the real norm of its 2n components), S ∈ [‖v‖²(1 − γ_N) − N u_min(1 + γ_N), ‖v‖²(1 + γ_N) + N u_min(1 + γ_N)].
If S = +∞ (the sum overflows; its terms are non-negative, so a partial sum overflows only if S does) then s = +∞,
`norm2_upper` returns +∞ ≥ ‖v‖ and `norm2_lower` returns 0 ≤ ‖v‖ by its first test (`math.isfinite(s)`; before the
correction of 2026-10-30 it returned +∞, which is not a lower bound: the ERROR of the independent re-derivation).
The square root of a finite S ≤ Ω is at most 2⁵¹² and the products of the bounds below stay finite. If S ≤ 0 then
s = 0 and the lower bound holds trivially (the right-hand side is ≤ 0 since ‖v‖²(1 − γ_N) ≤
N u_min(1 + γ_N)). Otherwise √S ≥ 2⁻⁵³⁷ is normal, so s = √S(1 + δ) with |δ| ≤ u and, with √(α − β) ≥ √α − √β for
α ≥ β ≥ 0 and √(α + β) ≤ √α + √β,

    s ≥ (‖v‖√(1 − γ_N) − √(N u_min(1 + γ_N)))(1 − u),   s ≤ (‖v‖√(1 + γ_N) + √(N u_min(1 + γ_N)))(1 + u).

Hence ‖v‖ ≤ [s/(1 − u) + √(N u_min(1 + γ_N))]/√(1 − γ_N). The multiplicative part of `norm2_upper`, s·fl(1 + γ̂)·(1 + 8u) with
its roundings, is ≥ s(1 + 3u)/((1 − u)√(1 − γ_N))·… ≥ s/((1 − u)√(1 − γ_N)) (Λ4 of the accounting document, whose
slack 3u also pays the rounding of the final addition), and T_N ≥ √(N u_min)√((1 + γ_N)/(1 − γ_N)) because
`norm_underflow_term(N)` = fl(√(N/2))·2⁻⁵³⁷·fl(1 + 2γ̂_{N+2})·(1 + 8u)²: √(N/2)·2⁻⁵³⁷ = √(N·2⁻¹⁰⁷⁵) = √(N u_min) (2⁻⁵³⁷ is a
normal number, the product is exact), (1 + 2γ_{N+2}) ≥ √((1 + γ_N)/(1 − γ_N)) (square both sides: 1 + 4γ_{N+2} ≥
1 + 2γ_N/(1 − γ_N) for Nu ≤ 1/3), and the five roundings of the line (√, 1 + 2γ̂, two products, γ̂ itself) are
covered by (1 + 8u)² ≥ (1 − u)⁻⁷. The sum fl(a + T_N) ≥ (a + T_N)(1 − u) with a ≥ s(1 + 3u)/(…) gives
`norm2_upper(v)` ≥ ‖v‖. For `norm2_lower`: ‖v‖ ≥ [s/(1 + u) − √(N u_min(1 + γ_N))]/√(1 + γ_N) ≥ s(1 − 3u)·(Λ4 part)/… − T_N
and max(0, ·) keeps the bound valid. ∎

**Lemma U4.** Step 1 of the accounting document under (M-U): fl(Ax)_i has, by Lemma U1, an additive part ≤
w(1 + γ_{w−1})u_min (real; 4w(1 + γ_{w−1})u_min counted per real product for complex data); fl(μx_i) adds ≤ u_min
(2u_min complex); the subtraction is exact-or-relative and multiplies the accumulated additive part by at most
(1 + u). Total additive part of |Rc_i − r_i|: ≤ (p_w(1 + γ_{w−1}) + p_μ)(1 + u)u_min ≤ P(1 + γ_{w+1})u_min with
P = w + 1 (real) or 4w + 2 (complex), using (1 + γ_{w−1})(1 + u) ≤ 1 + γ_w ≤ 1 + γ_{w+1}. Step 2–3 (the computation of
E_i, all operations on non-negative numbers): the moduli of complex components are upper moduli (`fp.modulus_up`,
m ≥ |z| also for subnormal components, Lemma M (i) of `fp_modulus-up.md`), so they add no shortfall (the remark of
the independent re-derivation on `hypot` moduli, settled since 2026-11-18); the w products of absHX_i leave an
additive shortfall ≤ w(1 + γ_{w−1})u_min, propagated to E_i by the factors 1/(1 − gw) ≤ 1 + 2γ_{w+1}, (1 + 4u), g, (1 +
4u): ≤ 2gw(1 + γ_w)(1 + 4u)u_min
(using (1 + 2γ_{w+1})(1 + 4u) ≤ 2); the division and the first product each add ≤ u_min, propagated by g(1 + 4u)²
at most; the product |x_i||μ| adds ≤ u_min, propagated by g(1 + 4u); the product with g adds ≤ u_min, propagated by
(1 + 4u); the last product adds ≤ u_min. Total shortfall of E_i against its exact-arithmetic value: ≤
[2gw(1 + γ_w)(1 + 4u) + 3g(1 + 4u)² + 2(1 + 4u)]u_min. The relative part of the accounting (Λ6) gives E_i(exact
arithmetic on the stored inputs) ≥ e_i ≥ |Rc_i − r_i| − (additive part of Rc), hence

    |Rc_i − r_i| ≤ E_i + [P(1 + γ_{w+1}) + 2gw(1 + γ_w)(1 + 4u) + 3g(1 + 4u)² + 2(1 + 4u)] u_min = E_i + c_w u_min,

which is the formula of `residual_entry_count`. ∎

**Theorem U5.** The cases with an infinite radius first. If fl(Σ|x_j|²) overflows, `xl` = 0 by Lemma U3; if `xl` = 0
for another reason (x too small to resolve), likewise; then `rel_bound` = +∞ (`np.where(xl > 0, …, inf)`), which bounds
every radius. If Rc or E has an infinite or nan entry (A x or the bound overflows; ∞ − ∞ or ∞·0 gives nan), or their
sums of squares overflow, then R_up or E_up is +∞ or nan by Lemma U3, `upper` is +∞ or nan, and `residuals` stores +∞
for a nan `upper` or `rel` (the two `np.where(np.isnan(…), inf, …)` lines), so again `rel_bound` = +∞. Otherwise every
quantity below is finite and nonnegative. By Lemma U4 and the triangle inequality, ‖Rc − r‖ ≤ ‖E‖ + ‖(c_w
u_min)_{i=1..n}‖ = ‖E‖ + √n c_w u_min, so ‖r‖ ≤ ‖Rc‖ + ‖E‖ + √n c_w u_min. By Lemma U3, R_up ≥ ‖Rc‖(1 + 3u) and E_up ≥
‖E‖(1 + 3u) (the slack is the one of Λ4; T_N only adds). A_{n,w} = fl(ldexp(t, −1075)) + ULP_MIN with t = fl(√n · c_w ·
(1 + 8u)²) ≥ √n c_w(1 − u)^{k}(1 + 8u)² ≥ √n c_w(1 + 3u) for the k ≤ 12 roundings of `residual_entry_count` and the
product ((1 − u)¹²(1 + 8u)² is about 1 + 4u; until review round 17b this line claimed 1 + 10u, see the erratum), and
ldexp(t, −1075) is t·2⁻¹⁰⁷⁵ rounded to the grid (error ≤ u_min if subnormal, relative ≤ u if normal) so that ldexp(t,
−1075) + ULP_MIN ≥ t·u_min ≥ √n c_w u_min(1 + 3u) (the addition of ULP_MIN is exact in the subnormal range and only
rounds up otherwise). Step 5 of the accounting document with the extra non-negative summand: upper ≥ (R_up + E_up +
A_{n,w})(1 − u)² and rel ≥ upper(1 − u)²(1 + 4u)/xl + 2ULP_MIN; the four relative roundings are covered as there: (1 −
u)⁴(1 + 4u) ≥ 1 − 10u², which the slacks of the summands cover (3u for R_up and E_up, at least 3u for A_{n,w}), and the
two absolute errors (if upper/xl or the product is subnormal, each ≤ u_min) by 2ULP_MIN = 4u_min. With xl ≤ ‖x‖ (Lemma
U3): rel ≥ (‖Rc‖ + ‖E‖ + √n c_w u_min)/‖x‖ ≥ ‖r‖/‖x‖. ∎

  *Erratum (10 Nov 2026, found by the Lean formalization `CertifyMathlib.Enclosure.FP.residual_enclosure_int05`, docs/lean/ENCLOSURE.md; since review round 17b the proof above carries the corrected inequality).* The inequality (1 − u)^k (1 + 8u)² ≥ 1 + 10u for k ≤ 12 that the proof used until then is false: (1 − u)¹² (1 + 8u)² is about 1 + 4u. The conclusion is unaffected, because the proof needs only A_{n,w} ≥ √n c_w (1 + u) u_min, which holds (Lean `addTerm_ge`); the slack of A_{n,w} is about 4u, not 10u. Theorem U5 itself is kernel-checked for real data in that formalization; complex data are not formalized.

**Theorem U6.** Monotonicity: fl is monotone (z ≤ z′ ⇒ fl(z) ≤ fl(z′)), T_N, A_{n,w}, ULP_MIN ≥ 0, and `norm2_lower`
decreased or stayed (xl_new ≤ xl_old); so R_up_new ≥ R_up_old, E_up_new ≥ E_up_old, upper_new ≥ upper_old,
upper_new/xl_new ≥ upper_old/xl_old, and rel_new ≥ rel_old term by term. Difference: write Δ_R := R_up_new − R_up_old
≤ T_N(1 + u) (one rounding of the addition), Δ_E ≤ T_N(1 + u), Δ_xl := xl_old − xl_new ≤ T_N(1 + u); then
upper_new − upper_old ≤ (Δ_R + Δ_E)(1 + u) + A_{n,w}(1 + u) + u·upper_old·2 (the two roundings of the new sum may
each move the result by u relative), and rel_new − rel_old ≤ (1 + 4u)(1 + u)²[(upper_new − upper_old)/xl_new +
upper_old·Δ_xl/(xl_new xl_old)] + 2ULP_MIN + (rounding of the old chain, ≤ 2u·rel_old). Collecting, and using
upper_old ≤ (R_up + E_up)(1 + u), gives rel_new − rel_old ≤ D as stated (the factor 2 absorbs all (1 + O(u))
factors and the 2u·rel_old term since rel_old ≤ (R_up + E_up)(1 + 6u)/xl_old ≤ … ; the script checks D on every
case). Bit identity: the two chains differ only in the listed additions, so they coincide bit for bit
when each of these returns its first operand. A binary64 a > 0 satisfies fl(a ± t) = a when 0 ≤ t < ulp(a)/4, and
ulp(a) ≥ 2⁻⁵²·a/2; for t = T_N this holds when a ≥ 2⁵⁴ · 2 T_N, up to the factor 2 that the guards of `norm2_upper` leave,
and A_{n,w} < T_N for n ≤ 2²⁶; for the last addition 2 ULP_MIN = 2⁻¹⁰⁷³ < ulp(a)/4 when a > 2⁻¹⁰¹⁸. The condition is on
the three norms separately, not on the radius: for A = diag(1, 2), x = (10⁻¹⁴⁸, 0), μ = 1.001 the radius is 10⁻³ and the
two values differ in the fourteenth digit, because ‖x‖ is comparable with 10¹² T_N only. ∎

**Corollary U7.** Each named line replaces a `sqrt(sum of squares)` by `norm2_upper` (Lemma U3) or adds k·ULP_MIN after
`up(...)` for a chain with k products whose results may be subnormal ((M-U): each such product has an absolute error ≤
u_min = ULP_MIN/2, and the additions of the chain are exact-or-relative with the relative part covered by `up`), or
adds `gram_additive_term` for the additive part of a BLAS product (Lemma U1, g n (1 + γ_n) u_min per matrix, times 3
for complex data, as the Frobenius norm of the g × g matrix of entrywise bounds). The scan: the standard-model bounds
that remain (inertia backward errors, `exact_dot`'s relative part — now underflow-safe by Lemma U2 — the
Rayleigh-quotient and Kato–Temple arithmetic) take their operands from the stored inputs and the model shift and keep
the no-underflow hypothesis of `docs/theory.md` section 1, which the scan checks on those stored operands only (a
product of two operands above 2⁻⁹⁰⁰ can be subnormal, reviewer A, round 17b); the Theorem 1 radius and the cluster
bound no longer need the hypothesis. ∎

## 3 Where the code implements it

`certify_ed/fp.py` and `certify_ed/enclosure.py`, branch `track/backlog-proofs`.

| quantity | code | lemma |
|---|---|---|
| ULP_MIN, √u_min | `ULP_MIN = 2.0 ** -1074`; `norm_underflow_term`: `math.sqrt(0.5 * N) * 2.0 ** -537` | (M-U); u_min itself is not a binary64 number |
| T_N | `norm_underflow_term(N) = sqrt(0.5 N) 2^-537 (1 + 2 gamma(N + 2)) _GUARD^2`; `_real_components(v)` = n or 2n | U3 |
| norms | `norm2_upper(v) = s (1 + gamma(n + 2)) _GUARD + norm_underflow_term(N)`; `norm2_lower(v) = max(0, s (1 - gamma(n + 2)) / _GUARD - norm_underflow_term(N))` | U3 |
| c_w | `residual_entry_count(w, cplx) = P (1 + gamma(w + 1)) + 2 g w (1 + gamma(w)) (1 + 4u) + 3 g (1 + 4u)^2 + 2 (1 + 4u)`, P = w + 1 or 4w + 2 | U4 |
| A_{n,w} | `residual_additive_term(n, w, cplx) = ldexp(sqrt(n) c_w _GUARD^2, -1075) + ULP_MIN` | U5 |
| upper, rel | `enclosure.residuals`: `upper = (R_up + E_up) + residual_additive_term(...)`; `rel = ... * (1 + 4 * U) + 2 * ULP_MIN` | U5 |
| exact_dot | `TINY_PRODUCT = 2^-967`, `TINY_BOUND = 2^-966`, `_MIN_NORMAL = 2^-1022`; `_two_product_split`: mask `abs(a b) >= TINY_PRODUCT`, rescaling by 2^±60 of a subnormal factor; `err = 2u|s| + n_tiny TINY_BOUND` (complex: `2u(|Re s| + |Im s|) + ...`) | U2 |
| exact_dot, top of the range | `HUGE_FACTOR = 2^995`, `HUGE_PRODUCT = 2^996`, `_HUGE_SCALE = 2^64`; `_two_product_split`: mask `hi`, swap so the larger factor comes first, `a /= 2^64`, `b *= 2^64` for products below `HUGE_PRODUCT`, else `p, e *= 2^64` after the split; complex `err`: `2u(|re| + |im|)`, or `2u|re| + 2u|im|` where the sum overflows | U2b (i), (ii), (iv) |
| exact_sum | `_fsum`: `math.fsum`, on OverflowError or a non-finite value `_wide_sum` (integers on the 2^-1074 grid from `np.frexp`, int64 run sums of at most 1024 terms of one exponent, one correctly rounded division, nan beyond the range); `_inside_rounding_interval(h, e, slack)` with the half-gap 2^970 at ±BIG | U2b (iii) |
| Gram, BLAS products | `gram_additive_term(g, n, cplx) = ldexp(g (3 if cplx else 1) n (1 + gamma(n)) _GUARD^2, -1075) + ULP_MIN`, used in `_cluster_bound` for the BLAS Gram path and `XR_bound` | U1, U7 |
| products that may be subnormal | `_cluster_bound`: `rho ... + ULP_MIN`, `XR_bound ... + 3 ULP_MIN`, `eps_star ... + 4 ULP_MIN`, BLAS-Gram `eta ... + 2 ULP_MIN`; `compose.py`: `rho = up(...) + ULP_MIN`; `sectors.decomposition_shift`, `certify._subspace_shift`: `+ ULP_MIN`; `enclosure.kato_temple`: `r2 = nextafter(r r, inf) + ULP_MIN` | U7 |
| sums of squares | `_cluster_bound`: `Rg_fro = norm2_upper(res.upper[idx])`, `Rerr = norm2_upper(res.E_norm[idx])`; `compose`: `D = norm2_upper([inv_s])`; `decomposition_shift`: `eta`, `D` via `norm2_upper` | U3 |
| scan | `certify.py`: the post-enclosure scan of `enclosure.radius`, `existence_radius`, `residual_bound`, `residual_norm` is removed; `_underflow_operands` unchanged (claimed values, vectors, operator entries or probe, model shift) | U7 |

Rounding direction: every additive term is rounded towards +∞ (the `ldexp` grid rounding is covered by the
following `+ ULP_MIN`; `norm_underflow_term` by two guards); every new term is non-negative.

**Correction (2026-11-18), moduli of subnormal complex components; UNVERIFIED (D-12).** The remark of VERDICTS.md on
Lemma U4 for complex data concerns the absolute errors of the `hypot` moduli |a_ij|, |x_j| of subnormal components.
Since 3.3.0.dev0 these moduli come from `fp.modulus_up`, which returns m ≥ |z| for subnormal components too (Lemma M
of `docs/proofs/fp_modulus-up.md`: an upward step after the rescaling), so the moduli add no shortfall to absHX_i. The additive terms of the
products remain as counted by c_w. No constant changes.

The module-level constants of `certify_ed/fp.py` count as named with the file, whether a bound of this document uses
them or not: `fp.EXACT_SUM_MIN_TERMS`, `fp.GUARD_RANGE_MAX`, `fp.HUGE_FACTOR`, `fp.HUGE_PRODUCT`, `fp.TINY_BOUND`,
`fp.TINY_PRODUCT`, `fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._CHUNK`, `fp._GUARD`, `fp._HUGE_SCALE`,
`fp._MIN_NORMAL`, `fp._SAFE_HI`, `fp._SAFE_LO`, `fp._SCAN_CHUNK_BYTES`, `fp._SMALLEST_NORMAL`, `fp._SPLITTER`,
`fp._SQRT_HALF_2M537`, `fp._WIDE_CHUNK`, `fp._WIDE_RUN`.

## 4 Computational verification

`docs/proofs/verify_int05_underflow.py` (exact rationals: `fractions.Fraction` represents every binary64 number,
subnormals included, exactly; square roots bracketed with `decimal` at 120 digits):

- M: (M-U) itself on random operands across the whole exponent range, including results in the subnormal
  range and sums that underflow (fl(x + y) = x + y exactly), for +, −, ×, ÷, √;
- U1: dot products of vectors with entries 10⁻¹⁶⁰ … 10⁻³²⁰ (products subnormal or flushed) against the exact sum;
- U2: `exact_dot` on vectors with tiny, subnormal and mixed-scale entries against the exact rational inner
  product (|s − exact| ≤ err), including pairs that trigger the rescaling (a subnormal factor, the other ≥ 2⁵⁴);
- U2b: `exact_dot` on vectors whose products have exponents 990 … 1023, with one factor at or above 2⁹⁹⁵, and on
  mixed vectors over the whole range (real and complex): |s − exact| ≤ err when every product and the exact components
  round into the range (for a single real pair also s = the nearest value, checked against both neighbours in exact
  arithmetic), a pair that is not finite otherwise; `exact_sum` with ±BIG and ±2¹⁰²³ among random terms, on the
  `math.fsum` path and padded beyond `EXACT_SUM_MIN_TERMS` (the cascade): the nearest value, or nan when the exact sum
  is at least BIG + 2⁹⁷⁰ in magnitude; adversarial: the split threshold 2¹⁰²⁴/(2²⁷ + 1), `HUGE_FACTOR` and `HUGE_PRODUCT`
  from both sides, √BIG squared, products at the overflow threshold, factors at the top with subnormal partners, a
  complex case with both parts near BIG, and sums at the midpoint BIG + 2⁹⁷⁰ from both sides;
- U3: `norm2_upper` ≥ exact ‖v‖ ≥ `norm2_lower` for vectors whose squares underflow (entries ≈ 10⁻¹⁶⁵ … 10⁻³²⁰, real and
  complex), and the scalar inequality (1 + 2γ_{N+2})² ≥ (1 + γ_N)/(1 − γ_N) on the grid N ≤ 10⁵ ∪ {2^j, j ≤ 27};
- U5: `residuals` on operators scaled to 10⁻¹⁵⁰ … 10⁻³⁰⁰ and on LAPACK-like vectors with entries 10⁻²⁶⁵ (the INT-05
  observation): `rel_bound` ≥ exact ‖Ax − μx‖/‖x‖ and `upper` ≥ exact ‖Ax − μx‖ (Fractions), E_i + c_w u_min ≥ |Rc_i − r_i|
  entrywise;
- U6: on random normal-sized cases, the pre-branch formula (recomputed from the frozen constants) against the new
  one: rel_new ≥ rel_old and rel_new − rel_old ≤ D, and bit identity for data of ordinary size;
- adversarial: a zero residual with tiny x (rel = ‖E‖/xl), x with one subnormal entry among normal ones, A with
  subnormal entries, μ subnormal, the 2⁻⁹⁶⁷ threshold of Lemma U2 approached from both sides, a vector of 10⁴
  entries of 2⁻⁵⁴⁰ (every square flushes to 0; the norm bound must still exceed 10²·2⁻⁵⁴⁰).

Counts (run of 2026-10-30, `--cases 20000 --seed 7`, output in `docs/proofs/runs/int05_underflow.txt`): M 18 992
operations; U1 5 000 dot products; U2 5 000 random + 200 adversarial `exact_dot` cases (threshold pairs at 2^{−968},
2^{−967}, 2^{−966} and the rescaling branch); U3 5 000 random vectors + the scalar inequality and the computed T_N on
200 000 grid points, + 23 adversarial; U5 2 500 random + 150 adversarial residual cases (zero residual with tiny x,
one subnormal entry, subnormal A and μ); U6 2 500 monotonicity cases; 0 violations.

Run of 2026-11-21 with Lemma U2b (same options; output in `docs/proofs/runs/int05_underflow_2026-11-21.txt`; the
added checks draw from the same generator, so the other counts differ slightly from the first run): M 19 040
operations; U1 5 000; U2 5 000 random + 200 adversarial; U2b 7 500 random (2 500 `exact_dot` cases at the top of the
range; 2 500 sums with ±BIG or ±2¹⁰²³ among random terms, each on both summation paths: 5 000 checks) + 95 adversarial; U3 205 000 +
23 adversarial; U5 2 500 + 150 adversarial; U6 2 500; 0 violations.

Run of 2026-11-22, after the correction of the consequence of Lemma U2b (same options; output in
`docs/proofs/runs/int05_underflow_2026-11-22.txt`): the oracle of the U2b counter decides finiteness on the retained
sum, and three adversarial inputs are added (the two retained-sum cases at the midpoint above BIG, which the oracle of
the first run counts as violations, and the sum −3·2⁹⁷⁰ + BIG with an overflowing TwoSum intermediate, on both
summation paths): U2b 7 500 random + 99 adversarial, the other counts as in the run of 2026-11-21; 0 violations.

Run of 2026-11-22 after `fp._wide_sum` was vectorized (same options; output in
`docs/proofs/runs/int05_underflow_2026-11-22_vectorized.txt`; step (iii) of the proof restated for it): the same counts
as the run before; 0 violations. `tests/test_exact_dot_range.py` compares the vectorized sum with the term-by-term
integer sum on 600 random term sets and 12 special ones (runs of one exponent across the 1024-term boundary, a
sum beyond the range, an exact zero).

Run of 2026-11-22 after `fp._wide_sum` takes its terms in chunks of 2²⁰ (bounded temporaries; the integer sum
does not depend on the chunks) and gives nan for a term that is not finite (same options; output in
`docs/proofs/runs/int05_underflow_2026-11-22_chunked.txt`, with the head and the command at its top): the same counts;
0 violations.

Run of 2026-12-03 with the overflow case of Lemma U3 and Theorem U5 (U5o: vectors whose sum of squares overflows,
entries up to 10³⁰⁰, real and complex, operators scaled up to 10³⁰⁰, and the counterexample of the independent
re-derivation, real and complex; `--cases 3000 --seed 20261203`, output in
`docs/proofs/runs/int05_underflow_2026-12-03.txt`): U5o 120 random + 5 adversarial checks, the other parts M 2 846,
U1 750, U2 750 + 200, U2b 1 125 + 99, U3 200 750 + 23, U5 375 + 150, U6 375; 0 violations. Negative control: the
`norm2_lower` of 3.2.0 (+∞ for an overflowing sum) makes the radius finite and below the exact one in 6 of the 6
cases where it is defined.

Run after review round 17 (same options; record named in section 6): two negative controls on the term T_N of Lemma U3
are added. `norm2_lower` without T_N on vectors whose squares round up in the subnormal range (v_j = c_j·2⁻⁵³⁷ with
c_j² ∈ (1/2, 1), so that fl(v_j²) = 2⁻¹⁰⁷⁴ > v_j²; for instance c_j = √0.75) exceeds the exact norm in 50 of 50 cases,
and `norm2_upper` without T_N on vectors whose squares all flush to 0 (such as three entries 2⁻¹⁰⁷⁴ and seven entries
2⁻⁶⁰⁰, where the computed norm is 0) falls below it in 50 of 50; `norm2_lower` and `norm2_upper` with T_N hold on the
same vectors. The other counts are those of the run of 2026-12-03 (U3 200 750 + 125 adversarial checks, 102 of them
new: the 100 vectors and the two controls); 0 violations. Before this round the only control of the verify script
concerned the overflow branch; the control of the independent re-derivation that removes T_N (u3_no_T_N) removes it
from the lower bound only where the computed norm is below the exact one, where the bound without T_N is at most the
computed norm: that control cannot fire (vacuous by construction, not short), and the two controls above cover T_N.

## 5 Analytic cross-check

(i) *Theorem U5 at normal magnitudes.* When every intermediate is normal, (M-U) is the standard model and the
additive terms are ≤ 10⁻¹⁶⁰√n·c_w, far below the ulp of the norms they are added to: Theorem U5 reduces to Theorem 1-fl
of the accounting document, and the code paths produce identical bits (Theorem U6, verified on the whole-spectrum
fixtures by `tests/test_whole_spectrum.py`).

(ii) *A vector of equal subnormal squares.* v with n entries each 2⁻⁵⁴⁰: ‖v‖ = √n·2⁻⁵⁴⁰ exactly, but every square
2⁻¹⁰⁸⁰ flushes to 0, s = 0, and `norm2_upper(v)` = T_N = √(N/2)·2⁻⁵³⁷(1 + …) ≥ √n·2⁻⁵³⁷·⁵ > √n·2⁻⁵⁴⁰: the bound holds
through T_N alone, with a factor 2^{2.5} ≈ 5.7 to spare — the additive term is tight up to that constant for
this extreme input.

(iii) *The LAPACK observation.* Entries of x of order 10⁻²⁶⁵ have squares ≈ 10⁻⁵³⁰ (flushed) and products with
matrix entries ≈ 10⁻²⁶⁵ (normal); E_i ≈ γ·10⁻²⁶⁵; ‖E‖ is dominated by the normal entries, and the additive term
10⁻¹⁶⁰ exceeds the lost mass (≤ √n·10⁻²⁶⁵) by 10⁵ orders of magnitude while remaining 10¹⁴⁵ below the radius: the
statuses of all recorded fixtures are unchanged (`test_lapack_eigenvectors_with_numerically_zero_entries_are_not_flagged`).

(iv) *The pre-branch scaled test.* `test_radius_forced_tiny_by_exact_eigenpair_of_scaled_operator` (operator
scaled to 10⁻²⁵⁸, eigenvectors of norm 10¹²⁵, radius ≈ 10⁻²⁷⁴): under (M-U) the radius is a valid bound for every
magnitude (Theorem U5), so the claim is now CERTIFIED where 3.2.0.dev0 reported UNDERFLOW_RISK; the exact
eigenvalues lie inside the tiny intervals.

(v) *The overflow case.* A = diag(1, 2), μ = 1 + 10⁻⁸, x = (10¹⁶⁰, 0): ‖x‖² = 10³²⁰ > Ω, so s = +∞, `xl` = 0 and the
radius is +∞; the exact radius is 10⁻⁸, and the eigenvalue 1 lies within it. The 3.2.0 code returned `xl` = +∞ and
the radius 2·ULP_MIN = 2⁻¹⁰⁷³, which no eigenvalue satisfies (the ERROR of the independent re-derivation). The scale
of x matters, not of the residual: x = (10¹⁵⁴, 0) has ‖x‖² = 10³⁰⁸ < Ω and a finite radius about 10⁻⁸.

## 6 Status

Status: Verified under D-62 on 2026-12-12; content and mapped functions identical to 24b72fa (machine check:
docs/proofs/runs/verify_int05_underflow_24b72fa.txt; independent re-derivation: VERDICTS.md row int05_underflow, ERROR
at 90730ad; further re-derivation: docs/proofs/independent/int05_underflow.md, AGREES-WITH-REMARKS at 036e388; further
re-derivation: docs/proofs/independent/int05_underflow.md, AGREES-WITH-REMARKS at 33a1226; further re-derivation:
docs/proofs/independent/int05_underflow.md, GAP at 83b6907; further re-derivation:
docs/proofs/independent/int05_underflow.md, AGREES at 06d6731; further re-derivation:
docs/proofs/independent/int05_underflow.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/int05_underflow.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/int05_underflow.md, AGREES-WITH-REMARKS at 24b72fa; machine-check exceptions: (M-U), Lemmas U1,
U2, U2b and U4, Theorem U6 and the corrected slack of Theorem U5 have no negative control in this script, whose controls
cover U3 and U5; Corollary U7 is not exercised by the script; review: round 17c; rests on: the rounding counts of
Theorem 2 of thm2_polar-factor.md at 24b72fa, Theorem 2′ of thm2prime_eps-star.md at 24b72fa and Theorem 8 of
thm8_rho.md at 24b72fa, which Corollary U7 uses; remarks: all resolved except the open conditions; open conditions:
(M-U) for the kernels; the hypotheses (H1) and (H2) of Lemma U2b (CPython division and math.fsum); for Corollary U7, the
standard-model hypothesis of the η of `compose.certify_low_energy` and of the audit defects of `sectors.audit_sector`,
and the no-underflow hypothesis of the remaining standard-model bounds, which the scan checks on the stored operands
only). Not a human check. None of these is a re-derivation by an author. The record below keeps the status labels of
D-12 that held when each entry was written.

Derived on 2026-10-30; machine-checked (2 500 residual + 2 500 monotonicity + 5 000 dot + 5 000 exact_dot + 5 000 norm + 18 992 model operations random + 373 adversarial cases, 0 violations); independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict ERROR, docs/proofs/VERDICTS.md); Sarang's check (D-12): pending.
Correction for complex moduli on 2026-11-18 (end of section 3; UNVERIFIED, D-12).
Overflow case of Lemma U3 and Theorem U5 stated and proved on 2026-12-03 (`norm2_lower` = 0 and `rel_bound` = +∞ when
the squared norm of x overflows; the ERROR of the independent re-derivation, corrected in the code on 2026-10-30);
machine-checked by U5o (`docs/proofs/runs/int05_underflow_2026-12-03.txt`, negative control detected); re-derivation of
the completion: done 2026-12-08 (written before the completed proof was read, not a human check; Lemma U3 AGREES,
Theorem U5 AGREES-WITH-REMARKS, the ERROR resolved; docs/proofs/independent/int05_underflow.md, last section; run
docs/proofs/runs/adversarial_completions_upward.txt) (UNVERIFIED, D-12).
Lemma U2b (the top of the range) and the narrowed statement of Lemma U2 added on 2026-11-21 (UNVERIFIED, D-12):
machine-checked by U2b of the verify script (counts in section 4); no independent re-derivation at that time
(re-derived on 2026-12-08, entry below); Sarang's check (D-12): pending.
Independent re-derivation of Lemma U2b on 2026-12-08 (written before the original proof was read, not a human check;
docs/proofs/independent/int05_underflow.md, section 'Re-derivation of Lemma U2b'; adversarial script
docs/proofs/independent/adversarial_int05_U2b.py, run docs/proofs/runs/adversarial_int05_U2b.txt, 154 545 checks,
0 violations, 5 of 5 counted controls detected): AGREES-WITH-REMARKS (implicit hypotheses of (ii) in the wording,
slack in (i) and (iv), the complex tiny counts charged to both components). The correction of 2026-11-18 for the
moduli of Lemma U4 and its paragraph rest on Lemma M (i) of `fp_modulus-up.md` (m ≥ |z|, also for subnormal
components), whose own status covers them; the re-derivation of the completion takes U4 as given.
Review round 17: two negative controls on T_N added to the verify script (section 4); item (v) of section 5 moved
after item (iv).

Review round 17, further re-derivation (2026-12-08): the Code paragraph says that the constants of fp.py count as named
with the file whether a bound uses them or not (6d86436; the GAP of the re-derivation at 83b6907 on `_SAFE_LO` and
`_SAFE_HI`), re-derived at 06d6731 (AGREES, the GAP resolved).
