# The bounds of M1 and M5 for intermediate quantities of any magnitude

Derivation document in the D-59 format (the six sections of `docs/proofs/`; `docs/theory.md`, section 10). Implements
`certify_ed/moments.py` (`_apply_error_bounds`, `_sum_up`, the M1 part of `certified_moments`) and
`certify_ed/spectral_bounds.py` (the M5 part of `_chebyshev_moments`, used by `certified_chebyshev_moments` and
`spectral_bounds_from_certificate`).
**UNVERIFIED (D-12):** new mathematics of 2026-12-03; it is not checked by Sarang, and nothing below says it is.

**Context.** The certified moments M1 (`docs/proofs/C-07_moments.md`, Lemma 3) and the Chebyshev moments M5
(`docs/proofs/C-07b_spectral_bounds.md`, Lemma 7) were accounted under the standard model fl(z) = z(1 + δ) with the
no-underflow hypothesis INT-01 for their intermediate quantities: the vectors fl(Ox) and the iterates, the error bounds
of each application, the products of two bounds and the norm powers. The hypothesis was scanned for the stored inputs
and, in M1 since 3.3.0, for the bounds h_k on ‖H‖ᵏ, and assumed for the rest. Round 10 of the review found inputs
that pass every scan and make such quantities subnormal; `tests/test_underflow_observations.py` (3.3.1.dev0) recorded
three regimes in which every exact moment stayed in its interval, carried by the additive terms of `exact_dot` and
`norm2_upper`, and named the gap (`docs/project/failures/05_open_items.md`, the last paragraph of the follow-ups of
round 9): the products ‖O‖²h_k and the projector term of M1 round to zero for a tiny ‖O‖. Since 3.4.0.dev0 every
bound of M1 and M5 is evaluated one step up per operation (Lemma N of `docs/proofs/s4_quantum-numbers.md`), the error
of each matrix application carries an additive term for the products that underflow, as INT-05 does for the Theorem 1
radius, and the norm power keeps the form up(h·‖H‖) + ULP_MIN, which this document proves. The scan of the bounds h_k
is removed; the scan of the stored inputs stays as a gate of the code (M2 and M3 rest on it in part; the proofs of
M1 and M5 below do not use it).

References: `docs/proofs/s4_quantum-numbers.md` (model M-RN, Lemmas N, G and C), `docs/proofs/int05_underflow.md` (model
M-U, Lemmas U1, U2, U2b and U3), `docs/proofs/labels_underflow.md` (Assumption C, Lemmas A and I),
`docs/proofs/fp_modulus-up.md` (Lemma M), `docs/proofs/C-07_moments.md` (Lemmas 1, 2 and 3),
`docs/proofs/C-07b_spectral_bounds.md` (Lemmas 5, 6 and 7), and N. J. Higham, *Accuracy and Stability of Numerical
Algorithms*, 2nd ed., SIAM, 2002 (Lemmas 3.1 and 3.3 for γ_n).

## 1 Statement

**Model.** M-RN with the model M-U of `int05_underflow.md`: an operation with exact result z returns fl(z) = z(1 + δ) +
η with |δ| ≤ u = 2⁻⁵³, |η| ≤ u_min = 2⁻¹⁰⁷⁵, δη = 0, and η = 0 for + and −. ULP_MIN = 2⁻¹⁰⁷⁴ = 2u_min, λ = 2⁻¹⁰²² (the
least normal number), Ω the largest finite binary64 number, γ_k = ku/(1 − ku). Used as stated there: Lemma N (`add_up`,
`sub_up`, `mul_up`, `div_up` upper and `add_down`, `sub_down`, `mul_down` lower bounds on the exact results of finite
binary64 operands, subnormal and overflowing results included), Lemma G (`gamma_dot_up`), Lemma C (`upper_float`), Lemma
U1 (an inner product of k terms has an error of at most γ̇_k Σ|a_j||b_j| + κk(1 + γ_{k−1})u_min, with γ̇_k = γ_k and κ =
1 for real arithmetic and κ = 6, in modulus, for complex arithmetic, where the relative constant γ̇_k = 2γ_{k+4} holds
under Assumption C of `labels_underflow.md`, which bounds it by √2γ_{k+1}), Lemmas U2 and U2b (`exact_dot(x, y)` returns
(v, d) with |v − x^H y| ≤ d whenever v and d are finite) and U3 (`norm2_upper(v)` ≥ ‖v‖₂ for every finite v), the
correct rounding of `fp.exact_sum` (Lemma U2b (iii)), Lemma M (`abs_up`, `modulus_up` ≥ the exact moduli), and Lemmas A
(`umin_term(c)` ≥ c·u_min) and I (`inf_norm_upper(W)` ≥ ‖W‖_∞ in any range) of `labels_underflow.md`. The relative parts
of Lemma 3 of C-07 and Lemma 7 of C-07b are not cited: they are proved under INT-01, so they are derived again below
together with the additive parts (their constants are the same).

**Implementation facts used** (properties of the code and of NumPy and SciPy, not stated by the cited lemmas):
(F1) `fp._GUARD` = G = 1 + 2⁻⁵⁰ = 1 + 8u, and `up(x)` = fl(x·G) + 0.0; (F2) `abs_up(B)` has the stored pattern of B,
and in each row `B @ Z` and `abs_up(B) @ m` sum at most w products, w = `max_nnz_per_row(B)` (a product with a stored
zero is 0 and adding it is exact); (F3) a complex product in `B @ Z` uses four real products, with or without FMA, and
`c * Z`, `(·) * s` with real c and s one real product per real component; (F4) a non-finite component of an argument
makes the result of `exact_dot`, `modulus_up` and `norm2_upper` non-finite, and IEEE 754 operations propagate ±∞ and
nan (∞·0 = nan), also inside `B @ Z`.

**Lemma P (the norm power).** For finite non-negative binary64 x and y, r = `float(up(x * y)) + ULP_MIN` ≥ xy; r = +∞
when fl(xy)·G overflows, in particular when xy does. The same holds when one of x, y is +∞ and the other positive (r =
+∞). Hence h_0 = 1, h_k = up(h_{k−1}·H̄) + ULP_MIN gives h_k ≥ H̄ᵏ for every H̄ ∈ [0, +∞]. The proof needs G ≥ (1 + u)².

**Lemma V (one application).** Let B be a stored n × n matrix with finite entries (after `precision.summed`), w the
largest number of stored entries in a row (w ≥ 1; for w = 0 the claim is trivial), Z a stored n × p binary64 matrix
with finite entries, n ≤ 2²⁶, with Assumption C for complex data. For every column z of Z with fl(Bz) finite (fl(Bz)
the product as `B @ Z` forms it, any order of summation, with or without fused multiply-add), the value
`_apply_error_bounds(abs_up(B), Z, w, complex)` for z, where complex is set when B or Z is complex (or a superset of
those cases), is +∞ or at least ‖fl(Bz) − Bz‖₂, with no hypothesis on the magnitude of the entries of B, z or the
products. It is formed as `add_up`(`norm2_upper`(v), `umin_term`(`mul_up`(√n̄, a))) with v_k = `div_up`(`mul_up`(t_k,
ḡ), d), t = fl(|B|↑ m), m = `modulus_up`(z), ḡ = `gamma_dot_up`(w, complex), d = `sub_down`(1, `gamma_dot_up`(w, real)),
a ≥ ḡw/d + κw(1 + γ_w) evaluated upward, √n̄ = succ(fl(√n)) ≥ √n, and a value that is not finite (+∞ or nan) is
returned as +∞.

**Lemma W (one step of the Chebyshev recurrence).** With H as B in Lemma V (Hermitian not needed), binary64 numbers c
and s > 0, and â(z) = fl(fl(fl(Hz) − fl(cz))·s) componentwise (`apply_A` in `_chebyshev_moments`), for every column z
of Z with â(z) finite, `_apply_error_bounds(abs_up(H), Z, w, complex, scale=s, shift_abs=|c|)` is +∞ or at least
‖â(z) − s(H − cI)z‖₂, with no hypothesis on magnitudes and for every s > 0 (`chebyshev_interval` gives s ≤ 2⁴¹; s can be
subnormal for an interval near 2¹⁰²⁴). It is formed as in Lemma V with t = fl(fl(|H|↑ m) + fl(|c| m)), ḡ = `mul_up`(s,
`gamma_dot_up`(w + 2, complex)), d = `sub_down`(1, `gamma_dot_up`(w + 1, real)) and a ≥ ḡ(w + 1)/d + s(1 + 4u)κ(w +
1)(1 + γ_w) + κ evaluated upward. The relative constant sγ̇_{w+2} is that of Lemma 7 of C-07b; the denominator is
1 − γ_{w+1}, since t has at most w + 1 terms.

**Lemma M1 (the M1 interval).** Let H, O be stored Hermitian matrices with finite entries and X the stored n × g
binary64 vectors of a cluster with the bounds s ≥ ‖Q̂Q̂^H − P‖₂ and η ≥ ‖X^H X − I‖₂ (η < 1) of C-07 (when the given η
is below the lower bound from the vectors, the code uses the upper bound of `_gram_defect_bounds`, which rests on
section 3 of `thm2_polar-factor.md`), n ≤ 2²⁶, with Assumption C for complex data. Then for every k ≤ K such that the
intervals of m_0, …, m_k that `certified_moments` records for M1 have finite ends, the interval [`sub_down`(m̂_k, b_k),
`add_up`(m̂_k, b_k)] contains m_k = tr(P O Hᵏ O)/g, with no hypothesis on the magnitude of the intermediate quantities
(ŷ_i = fl(Ox_i), the iterates ẑ_i^{(k)}, the error bounds, the products of bounds, the norm powers h_k and the sums).
The code certifies M1 only when every interval is finite. The bound is b_k = (((P_k + F_k) + R_k)/g + 2u|m̂_k|) +
ULP_MIN, each operation one step up, with the projector term P_k = ((p·Ō)·Ō)·h_k, p = 2g·s + g·η (upward; Ō =
`inf_norm_upper`(O) ≥ ‖O‖₂, H̄ = `inf_norm_upper`(H) ≥ ‖H‖₂, h_k of Lemma P), the floating-point term F_k = Σ_i
(((h_k·(2ȳ_i + e_i))·e_i + ȳ_i·D_k,i) + d_i) (each product and sum upward, the sum over i by one `add_up` per member),
e_i = the bound of Lemma V for O and x_i, ȳ_i = `norm2_upper`(ŷ_i), D_0,i = 0, D_k,i = `add_up`(`mul_up`(H̄, D_{k−1,i}),
ε_k,i) with ε_k,i from Lemma V for H and ẑ_i^{(k−1)}, (v_i, d_i) = `exact_dot`(ŷ_i, ẑ_i^{(k)}), m̂_k = fl(fl(Σ_i Re
v_i)/g) (`exact_sum`, then one division), and the summation term R_k = γ̄_{g+1}·Σ_i|Re v_i| + u·|fl(Σ_i Re v_i)|
(upward, γ̄_{g+1} = `gamma_dot_up`(g + 1, real), the sum of the moduli by one `add_up` per member). The record field
M_norm_upper is `mul_up`(`mul_up`(Ō, Ō), h_k) ≥ ‖O‖²‖H‖ᵏ. (Here s is the sin θ bound of C-07; the scale of Lemma W is
written s_c below.)

**Lemma M5 (the M5 interval).** With the hypotheses of Lemma M1, let lo, hi, c and s_c be the interval, centre and scale
of `chebyshev_interval`, where the declared `lower` and `upper`, if given, are proved bounds on the extreme eigenvalues
of H (the caller's responsibility, Lemma 5 (b) of C-07b; `spectral_bounds_from_certificate` takes them from a
certificate). Then for every j ≤ K the interval that `certified_chebyshev_moments` records for M5 contains τ_j = tr(P O
T_j(A) O)/g, A = (H − cI)s_c, when its ends are finite, with no hypothesis on the magnitude of the intermediate
quantities or of the Gershgorin row sums. The bound is b_j = (((P + F_j) + R_j)/g + 2u|τ̂_j|) + ULP_MIN as in Lemma M1,
with P = (p·Ō)·Ō (‖T_j(A)‖₂ ≤ 1), F_j = Σ_i (((2ȳ_i + e_i)·e_i + ȳ_i·E_j,i) + d_i), δ_1,i = ε_1,i, δ_j,i =
`add_up`(2ε_j,i, `mul_up`(ū, ζ_j,i)) for j ≥ 2 with ε_j,i from Lemma W for ẑ_i^{(j−1)}, ū = `div_up`(u, `sub_down`(1,
u)) ≥ u (u would suffice) and ζ_j,i = `norm2_upper`(ẑ_i^{(j)}), and S_j = `add_up`(S_{j−1}, δ_j), E_j =
`add_up`(E_{j−1}, S_j) (S_0 = E_0 = 0); the ends are fl(τ̂_j ∓ b_j) stepped towards ∓∞.

**Remark (what stays).** The scan of the stored inputs X, H and O (nonzero components at least 2⁻⁹⁰⁰) remains in the
code for all moment statements. The proofs of M1 and M5 do not use it (it makes them INCONCLUSIVE where they would hold;
this is conservative), and the spectral interval of M5 is valid in any range (section 2, Lemma M5). M2 and M3 (Theorem 6
on the formed matrices O², [O, [H, O]]) keep the no-underflow hypothesis INT-01 for their intermediate quantities, which
their records state as an assumption; the scan is only a partial check of it (section 5 (iv)). The scan of the bounds
h_k of 3.3.0 is removed: it guarded M1's norm power only, which Lemma P bounds in any range.

## 2 Proof

**Facts of M-RN.** (E1) a ≤ b implies fl(a) ≤ fl(b), and fl(f) = f for binary64 f. (E2) If fl(z) is finite and |z| ≥ λ,
then |fl(z) − z| ≤ u|z| and |fl(z) − z| ≤ u|fl(z)|; if |z| < λ, |fl(z) − z| ≤ u_min. (E3) For binary64 x, y with |x ± y|
< 2λ, fl(x ± y) = x ± y (a multiple of 2⁻¹⁰⁷⁴ below 2λ is a binary64 number); so + and − have η = 0. (E4) 2x is exact
unless it overflows. (E5) as (F4).

**Lemma P.** Let z = xy, p = fl(z), q = fl(pG) (the body of `up`; + 0.0 leaves q ≥ 0 unchanged) and r = fl(q + ULP_MIN).
If p or q is +∞, r = +∞. If z ≥ λ and q is finite: p ≥ λ by (E1), so z ≤ (1 + u)p by (E2), and pG ≥ λ gives pG ≤ (1 +
u)q; hence z ≤ (1 + u)²q/G ≤ q, as (1 + u)² = 1 + 2⁻⁵² + 2⁻¹⁰⁶ < G, and r ≥ q by (E1). If z < λ: p ≥ z − u_min (E2) and
p ≤ λ (E1); q ≥ p (pG ≥ p, E1), and q ≤ fl(λG) = λ + 2⁻¹⁰⁷², so q + ULP_MIN is a multiple of 2⁻¹⁰⁷⁴ below 2λ, a binary64
number, and r = q + 2u_min ≥ z + u_min. This case covers z = 0, products that round to 0 and subnormal products. With
one factor +∞ and the other positive, p = q = r = +∞. For the powers, by induction: h_{k−1} ≥ H̄^{k−1} and h_{k−1} > 0
(h_{k−1} ≥ ULP_MIN for k ≥ 2); if H̄ = 0, h_k = ULP_MIN ≥ 0; otherwise h_k ≥ h_{k−1}H̄ ≥ H̄ᵏ, or h_k = +∞. No 0·∞
arises. ∎

**Lemma V.** Fix z and a row k with stored positions J_k (|J_k| ≤ w, F2). Let c_k = (Bz)_k, ĉ_k the component of
fl(Bz), S_k = Σ_{J_k}|b_kj||z_j|. fl(Bz) is finite, so no operation in it overflowed (F4) and M-U applies.

(V1) By Lemma U1 for the additive part and γ_w (real) or Assumption C with √2γ_{w+1} ≤ 2γ_{w+4} (complex, F3) for the
relative part, |ĉ_k − c_k| ≤ γ̇_w S_k + κw(1 + γ_{w−1})u_min, in modulus for complex data.

(V2) With β = `abs_up(B)` ≥ |B| and μ = `modulus_up(z)` ≥ |z| (Lemma M), T_k := Σ_{J_k} β_kj μ_j ≥ S_k. If t_k is not
finite, the result is +∞ (a nan is returned as +∞). Otherwise t_k is a sum of at most w non-negative real products, and
Lemma U1 (real) gives T_k − t_k ≤ γ_w T_k + w(1 + γ_{w−1})u_min, so S_k ≤ T_k ≤ (t_k + w(1 + γ_{w−1})u_min)/(1 − γ_w).
The additive part covers the products of t that underflow or round to 0.

(V3) ḡ ≥ γ̇_w (Lemma G), d ≤ 1 − γ_w (Lemmas G and N) and d ≥ 1 − 2⁻²⁵ > 0 for w ≤ 2²⁶, and v_k = `div_up`(`mul_up`(t_k,
ḡ), d) ≥ ḡt_k/d by Lemma N twice, whatever the magnitude (a product that rounds to 0 is stepped to ULP_MIN).

(V4) From (V1) to (V3), |ĉ_k − c_k| ≤ ḡt_k/d + A u_min ≤ v_k + A u_min with A := w(1 + γ_{w−1})(ḡ/d + κ). The code's a
is at least ḡw/d + κw(1 + γ_w) (κw is an exact integer, every later step upward), and A − ḡw/d − κw(1 + γ_w) =
w(ḡγ_{w−1}/d − κ(γ_w − γ_{w−1})) ≤ w(ḡγ_{w−1}/d − κu) ≤ 0: for w ≤ 2²⁶, ḡγ_{w−1}/d ≤ (1 + 2⁻²³)w(w − 1)u² < u in real
arithmetic and ≤ 2(1 + 2⁻²³)(w + 4)(w − 1)u² < 1.01u ≤ 6u in complex arithmetic. So A ≤ a (the factor 1 + γ_{w−1} of the
shortfall is absorbed by this margin, as the code comment says).

(V5) Hence ‖fl(Bz) − Bz‖₂ ≤ ‖v‖₂ + √n·a·u_min. `norm2_upper(v)` ≥ ‖v‖₂ (U3; a non-finite v gives +∞, F4),
`mul_up`(√n̄, a) ≥ √n·a (n ≤ 2²⁶ is exact and √ correctly rounded, so succ(fl(√n)) ≥ √n), `umin_term` of it is at least
√n·a·u_min (Lemma A) and the final `add_up` bounds the sum (Lemma N). ∎

**Lemma W.** Fix z and k; X_k := (|H||z|)_k + |c||z_k|, (Az)_k = s((Hz)_k − cz_k). â(z) is finite, so fl(Hz), fl(cz) and
their difference are finite (F4) and no operation overflowed. Let p_k = fl(Hz)_k with α_k = p_k − (Hz)_k, |α_k| ≤
γ̇_w(|H||z|)_k + κw(1 + γ_{w−1})u_min (as V1); q_k = fl(cz_k) with |q_k − cz_k| ≤ u|c||z_k| + κ₁u_min, κ₁ = 1 (real) or
√2 (complex, F3); r_k = fl(p_k − q_k) with |r_k − (p_k − q_k)| ≤ u|p_k − q_k| (E2, E3), |r_k| ≤ (1 + u)|p_k − q_k| and
|p_k − q_k| ≤ X_k + |α_k| + |q_k − cz_k|; â_k = fl(s r_k) with |â_k − s r_k| ≤ us|r_k| + κ₁u_min. Since â_k − (Az)_k =
s(α_k − (q_k − cz_k)) + s(r_k − (p_k − q_k)) + (â_k − s r_k),

    |â_k − (Az)_k| ≤ s(1 + u)²(|α_k| + |q_k − cz_k|) + s((1 + u)² − 1)X_k + κ₁u_min.

The coefficient of (|H||z|)_k is s((1 + u)²(1 + γ̇_w) − 1) and that of |c||z_k| is s((1 + u)³ − 1), both at most
sγ̇_{w+2}: in real arithmetic (1 + u)² ≤ 1 + γ₂ and (1 + γ₂)(1 + γ_w) ≤ 1 + γ_{w+2} (Higham, Lemma 3.3), and (1 + u)³ ≤
1 + γ₃; in complex arithmetic (1 + γ₂)(1 + 2γ_{w+4}) − 1 ≤ 2γ_{w+4} + 2.01u ≤ 2γ_{w+6}. The additive part is B_W := s(1
+ u)²(κw(1 + γ_{w−1}) + κ₁) + κ₁. The computed t falls short: with T_k := Σ_{J_k} β_kj μ_j + |c|μ_k ≥ X_k, t1_k =
fl(Σ_{J_k} β_kj μ_j) ≥ (1 − γ_w)(T_k − |c|μ_k) − w(1 + γ_{w−1})u_min (U1), fl(|c|μ_k) ≥ (1 − u)|c|μ_k − u_min (M-U) and
t_k ≥ (1 − u)(t1_k + fl(|c|μ_k)) (E2, E3), so, with (1 − u)(1 − γ_w) ≥ 1 − γ_{w+1}, (1 − u)² ≥ 1 − γ_{w+1} and (1 −
u)(w(1 + γ_{w−1}) + 1) ≤ (w + 1)(1 + γ_w),

    X_k ≤ T_k ≤ (t_k + (w + 1)(1 + γ_w)u_min)/(1 − γ_{w+1}).

With ḡ ≥ sγ̇_{w+2}, d ≤ 1 − γ_{w+1} (d ≥ 1 − 2⁻²⁵) and v_k ≥ ḡt_k/d as in (V3), |â_k − (Az)_k| ≤ v_k + A_W u_min with
A_W := ḡ(w + 1)(1 + γ_w)/d + B_W. The code's a ≥ ḡ(w + 1)/d + s(1 + 4u)κ(w + 1)(1 + γ_w) + κ, and with Δ := s(1 + 4u)κ(w
+ 1)(1 + γ_w) + κ − B_W ≥ s(1 + u)²(κ(1 + γ_w) + κw(γ_w − γ_{w−1}) − κ₁) + (κ − κ₁) ≥ sκ(γ_w + wu) ≥ 2sκwu (using 1 + 4u
≥ (1 + u)² and κ ≥ κ₁), a − A_W ≥ Δ − ḡ(w + 1)γ_w/d ≥ 2sκwu − 1.02 s(w + 6)(w + 1)w u²·(2 if complex) ≥ 0 for w ≤ 2²⁶.
The margin is proportional to s, so it holds for every s > 0. Assembly as in (V5); a nan (for c = 0 and μ_k = +∞, 0·∞ in
t) is returned as +∞. ∎

**Lemma M1.** *Finite ends.* Let the intervals of m_0, …, m_k have finite ends. Then each b_l and m̂_l (l ≤ k) is
finite, and so is every summand of them: a non-finite operand of `add_up`, `mul_up` or `_sum_up` gives a non-finite
result (F4), and no summand is multiplied by 0 (e_i ≥ ULP_MIN, ȳ_i ≥ T_N > 0, h_l ≥ ULP_MIN). So for every l ≤ k the
sums Σ̂_l, each Re v_i and d_i, e_i, ȳ_i, D_l,i, h_l are finite; a finite `exact_dot` pair (v_i, d_i) needs finite
arguments (F4), so ŷ_i and every ẑ_i^{(l)} are finite, and Lemma V applies to fl(Ox_i) and to every fl(Hẑ_i^{(l−1)}).

*The projector part.* By Lemmas 1 and 2 of C-07, |m_k − σ_k/g| ≤ (2s + η)‖O‖₂²‖H‖₂ᵏ with σ_k := Σ_i⟨y_i, Hᵏy_i⟩, y_i =
Ox_i. For Hermitian O and H, ‖O‖₂ ≤ ‖O‖_∞ ≤ Ō and ‖H‖₂ ≤ H̄ (Lemma I), and h_k ≥ H̄ᵏ (Lemma P). p ≥ g(2s + η) (2g and g
are exact, s and η binary64 after `upper_float`) and P_k ≥ pŌ²h_k (Lemma N three times, in any range; the 3.3.1 form
up(p·Ō·Ō·h_k) is 0 for a tiny Ō). So |m_k − σ_k/g| ≤ P_k/g; likewise M_norm_upper ≥ ‖O‖₂²‖H‖₂ᵏ.

*One member.* Let f_i := ŷ_i − y_i, so ‖f_i‖ ≤ e_i (Lemma V; the complex flag of the code is set when any of H, O, X is
complex, a superset). Let r_i := ẑ_i^{(k)} − Hᵏŷ_i = (ẑ_i^{(k)} − Hẑ_i^{(k−1)}) + H r_i^{(k−1)}; Lemma V and ‖H‖₂ ≤ H̄
give ‖r_i‖ ≤ ε_k,i + H̄ D_{k−1,i} ≤ D_k,i, by induction from D_0,i = 0 and Lemma N. Since Hᵏ is Hermitian,
⟨y_i, Hᵏy_i⟩ = ⟨ŷ_i, Hᵏŷ_i⟩ − 2Re⟨f_i, Hᵏŷ_i⟩ + ⟨f_i, Hᵏf_i⟩, so |⟨ŷ_i, Hᵏŷ_i⟩ − ⟨y_i, Hᵏy_i⟩| ≤ h_k(2ȳ_i + e_i)e_i
(ȳ_i ≥ ‖ŷ_i‖ by U3); ⟨ŷ_i, ẑ_i^{(k)}⟩ = ⟨ŷ_i, Hᵏŷ_i⟩ + ⟨ŷ_i, r_i⟩; and |Re v_i − Re⟨ŷ_i, ẑ_i^{(k)}⟩| ≤ d_i (U2, U2b).
As ⟨y_i, Hᵏy_i⟩ is real, |Re v_i − ⟨y_i, Hᵏy_i⟩| ≤ φ_i := h_k(2ȳ_i + e_i)e_i + ȳ_iD_k,i + d_i. The code's member term
is at least φ_i (2ȳ_i is exact, E4; every step upward), and `_sum_up` of these non-negative terms gives F_k ≥ Σ_i φ_i.
So |V_k − σ_k| ≤ F_k for V_k := Σ_i Re v_i.

*The sum and the division.* Σ̂_k = `exact_sum` is the correctly rounded V_k (U2b (iii)): V_k is a sum of binary64
numbers, a multiple of 2⁻¹⁰⁷⁴, so it is exact when |V_k| < 2λ, and |Σ̂_k − V_k| ≤ u|Σ̂_k| otherwise (E2). R_k ≥ u|Σ̂_k|
(its γ̄_{g+1} part is spare). m̂_k = fl(Σ̂_k/g) satisfies |m̂_k − Σ̂_k/g| ≤ u|m̂_k| when the quotient is at least λ in
modulus and ≤ u_min otherwise (E2).

*Assembly.* |m_k − m̂_k| ≤ |m_k − σ_k/g| + |σ_k − V_k|/g + |V_k − Σ̂_k|/g + |Σ̂_k/g − m̂_k| ≤ (P_k + F_k + R_k)/g +
u|m̂_k| + u_min ≤ b_k, since the code's b_k adds 2u|m̂_k| and ULP_MIN = 2u_min upward after `div_up` by the exact g. The
ends `sub_down`(m̂_k, b_k) ≤ m̂_k − b_k and `add_up`(m̂_k, b_k) ≥ m̂_k + b_k (Lemma N). ∎

**Lemma M5.** *The spectral interval in any range.* `_gershgorin` forms the off-diagonal part exactly, the upper moduli
m_ik ≥ |h_ik| (Lemma M), the row sums ρ_i = fl(Σ_k m_ik) of at most w non-negative terms by additions only (SciPy's row
sum, as in Lemma I of `labels_underflow.md`), and R̄_i = up(fl(ρ_i/d̃)) with d̃ = fl(1 − `gamma`(w)) ≤ 1. Additions have
η = 0, so ρ_i ≥ (1 − γ_{w−1})Σ_k m_ik in any range (Higham, Lemma 3.1). If ρ_i < λ, every partial sum is below λ and
exact (E3), so ρ_i = Σ_k m_ik, fl(ρ_i/d̃) ≥ ρ_i (E1) and up does not decrease it (G ≥ 1, E1). If ρ_i ≥ λ, the quotient
and the product with G are normal and the proof of Lemma 5 (a) of C-07b applies to these two operations. So R̄_i ≥ Σ_k
|h_ik| in every range, and `sub_down`(d_i, R̄_i), `add_up`(d_i, R̄_i) enclose the Gershgorin discs (Lemma N). With
proved declared bounds, σ(H) ⊂ [lo, hi]; fl(lo − pad) ≤ lo and fl(hi + pad) ≥ hi (E1); c and s_c are checked in
rationals, so A = (H − cI)s_c is Hermitian with σ(A) ⊂ [−1, 1] (Lemma 5 (c)); ‖T_j(A)‖₂ ≤ 1 and ‖U_m(A)‖₂ ≤ m + 1 (U_m
the Chebyshev polynomials of the second kind, |U_m(cos θ)| = |sin((m + 1)θ)/sin θ| ≤ m + 1). The hypothesis on the row
sums of the statement as first written (0 or at least 2⁻⁹⁰⁰) is not needed.

*The projector part.* By Lemma 6 of C-07b, |τ_j − σ_j/g| ≤ (2s + η)‖O‖₂² with σ_j := Σ_i⟨y_i, T_j(A)y_i⟩, and P ≥
g(2s + η)Ō² as in Lemma M1.

*Finite ends.* As in Lemma M1, a finite interval for τ_j gives finite ŷ_i, ẑ_i^{(j)}, e_i, ȳ_i, E_j,i and d_i. Every
non-finite component reaches ẑ_j: ẑ_l = fl(2â(ẑ_{l−1}) − ẑ_{l−2}) reads every component of ẑ_{l−2}, and â(ẑ_{l−1}) reads
every component of ẑ_{l−1} through fl(cẑ_{l−1}) (c·∞ is ±∞ or nan, also for c = 0). So ẑ_l and â(ẑ_{l−1}) are finite for
every l ≤ j, and Lemma W applies at every step.

*Local errors.* f_1 := ẑ_1 − Aẑ_0 has ‖f_1‖ ≤ ε_1 = δ_1 (Lemma W). For j ≥ 2, with W := â(ẑ_{j−1}) and f_j := ẑ_j −
(2Aẑ_{j−1} − ẑ_{j−2}): 2W is exact (E4), the subtraction has no absolute error and a relative error at most u per real
component with respect to the computed value (E2, E3), so ‖ẑ_j − (2W − ẑ_{j−2})‖ ≤ u‖ẑ_j‖ ≤ ūζ_j (U3), and ‖2W −
2Aẑ_{j−1}‖ ≤ 2ε_j. Hence ‖f_j‖ ≤ 2ε_j + ūζ_j ≤ δ_j (2ε_j exact or +∞).

*Propagation.* e_j := ẑ_j − T_j(A)ŷ_i satisfies e_0 = 0, e_1 = f_1, e_j = 2Ae_{j−1} − e_{j−2} + f_j, so e_j =
Σ_{l=1}^{j} U_{j−l}(A)f_l (U_{−1} = 0, U_0 = I, U_m = 2AU_{m−1} − U_{m−2}) and ‖e_j‖ ≤ Σ_{l≤j}(j − l + 1)δ_l. The upward
S and E give S_j ≥ Σ_{l≤j} δ_l and E_j ≥ Σ_{m≤j} S_m = Σ_{l≤j}(j − l + 1)δ_l ≥ ‖e_j‖.

*Members and assembly.* As in Lemma M1 with Hᵏ replaced by T_j(A) (Hermitian, norm at most 1, so no factor h_k), D_k
by E_j and m̂_k by τ̂_j: the member term `add_up`(`add_up`(`mul_up`(`add_up`(2ȳ, e), e), `mul_up`(ȳ, E_j)), d) ≥ (2ȳ +
e)e + ȳE_j + d, then the sum, the division and b_j as in M1; the ends fl(τ̂_j − b_j) stepped towards −∞ and fl(τ̂_j +
b_j) stepped towards +∞ are lower and upper bounds on τ̂_j ∓ b_j (E1). For j = 0, E_0 = 0 and ẑ_0 = ŷ. ∎

