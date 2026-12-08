# Independent re-derivation: C-07b_spectral_bounds (certified Chebyshev moments and bounds on the spectral
distribution function, statements M5 and M6)

Not a human check. Written from the header, section 1 and section 3 of `docs/proofs/C-07b_spectral_bounds.md`, the
statement section of `docs/proofs/C-07_moments.md`, and the code of `certify_ed/spectral_bounds.py`,
`certify_ed/moments.py` and `certify_ed/fp.py` at commit 8a60887 only; the author's proof (section 2) not read; the
comparison with it follows below once written. UNVERIFIED (D-12).

Throughout: binary64, round to nearest ties to even, u = 2⁻⁵³, standard model fl(a ∘ b) = (a ∘ b)(1 + δ), |δ| ≤ u for
operations whose result and operands do not underflow, γ_m = mu/(1 − mu), γ̇_m = γ_m in real arithmetic and 2γ_{m+4}
in complex arithmetic (`fp.gamma_dot`), `up`(x) = x(1 + 8u) with one rounding, `sub_down`/`add_up` one `nextafter`
step from the rounded result, `norm2_upper`(v) ≥ ‖v‖₂ and `exact_dot` as specified in `fp.py`.

## Proofs

**Lemma 7 (floating-point accounting of the three-term recurrence; the constant γ̇_{w+2}).** Fix a row i of H with
w_i ≤ w nonzero entries. The code forms `(H @ Z) - c * Z) * sc` (line 244), i.e. componentwise
â(z)_i = fl( s · fl( fl(Σ_k h_ik z_k) − fl(c z_i) ) ). Write the inner dot product first. In real arithmetic the
standard model for a sum of w_i products gives |fl(Σ_k h_ik z_k) − Σ_k h_ik z_k| ≤ γ_{w_i} Σ_k |h_ik||z_k| (Higham,
Eq. 3.5: one rounding per product plus w_i − 1 roundings of the additions, hence at most w_i relative errors). The
product fl(c z_i) = c z_i (1 + δ), |δ| ≤ u, so |fl(c z_i) − c z_i| ≤ u |c||z_i| ≤ γ₁ |c||z_i|. The subtraction adds
one more rounding, and the multiplication by s one more, each a relative error on the *whole* accumulated value.
Collecting with the standard product-of-(1+δ) bound (Higham, Lemma 3.3: Π(1 + δ_j)^{±1} = 1 + θ_m, |θ_m| ≤ γ_m):
the term Σ_k h_ik z_k carries at most w_i + 2 relative errors (w_i from the dot product, the subtraction, the
scaling) and the term c z_i at most 3 (its own product, the subtraction, the scaling). Hence

    |â(z)_i − s(Σ_k h_ik z_k − c z_i)| ≤ s ( γ_{w_i+2} Σ_k |h_ik||z_k| + γ₃ |c||z_i| )
                                       ≤ s γ_{w+2} ( Σ_k |h_ik||z_k| + |c||z_i| ),

since w ≥ 1 gives w + 2 ≥ 3 and γ is increasing. Because (Az)_i = s(Σ_k h_ik z_k − c z_i) exactly (c and s are
binary64 numbers, A = (H − cI)s the *exact* matrix), this is the statement's bound. **Hypotheses needed, named:**
(i) real arithmetic; (ii) no underflow of any intermediate (products h_ik z_k, partial sums, c z_i, the difference,
the scaled result) — the standard model as stated fails for subnormal results, where the error is additive
(≤ u_min = 2⁻¹⁰⁷⁵) rather than relative; (iii) no overflow (otherwise fl(·) = ±∞ and no relative bound holds);
(iv) a single diagonal entry h_ii is part of the w_i terms, so the count w_i already includes it — the code never
cancels h_ii against c before rounding, so no extra term is needed.

*Complex arithmetic.* `gamma_dot(n, True) = 2γ_{n+4}`, and the code passes n = w_H + 2 (line 237), so the constant is
2γ_{w+6}. The complex dot product of length w_i obeys |fl − exact| ≤ √2 γ_{2w_i} Σ|h_ik||z_k| (Higham §3.6), which is
below 2γ_{w_i+4} Σ|·| for w_i ≥ 1 and w_i u ≤ 1/4; the extra complex multiplication by the real c and by the real s
and the complex subtraction add at most two further relative errors each of modulus ≤ u (real scalar times complex
vector is componentwise one rounding per real component). 2γ_{w+6} dominates √2γ_{2w} + 3u for all w ≥ 1 in the
admissible range (2(w+6)u < 1/2), so the complex case is covered with the stated constant and in fact with slack.
**Remark (slack).** The statement writes γ̇_{w+2} where the real case needs γ_{w+2} only for the H-term and γ₃ for the
c-term; using the larger of the two on both terms is sound, as proved above.

*The vector bound ε(z).* With m = `modulus_up`(z) ≥ |z| entrywise, the exact quantity s γ̇_{w+2}(|H| |z| + |c||z|) is
dominated entrywise by s γ̇_{w+2}(|H| m + |c| m). The code computes `gA * sc * (absH @ m + absc * m) / (1 - gwA)`
(line 254) with gwA = γ_{w_H+4} (line 237). The vector `absH @ m` is a floating-point matrix–vector product of
*nonnegative* numbers: at most w_H roundings per component, each downward by at most a factor (1 − u), so the exact
value is at most fl(·)/(1 − γ_{w_H}); adding `absc * m` and dividing adds two more; the division by (1 − γ_{w_H+4})
with w_H + 4 ≥ w_H + 2 covers the w_H roundings of the product, the addition, the product by absc, and the two
multiplications by `gA` and `sc`, i.e. at most w_H + 4 relative errors. So the computed vector is ≥ the exact
s γ̇_{w+2}(|H|m + |c|m) up to the remaining roundings of the gammas themselves; `up` on the 2-norm multiplies by
(1 + 8u), which covers the at most four further relative errors (the two `gamma` calls, the division, the final
rounding), since (1 + 8u)(1 − u)⁴ > 1. `norm2_upper` is an upper bound on the exact 2-norm of the stored vector.
Since |â(z) − Az| ≤ (that exact vector) entrywise and the 2-norm is monotone for entrywise-dominated nonnegative
vectors, ε(z) ≥ ‖â(z) − Az‖₂. **Verdict for this part: AGREES-WITH-REMARKS** (the divisor uses w_H + 4 where
w_H + 2 would do; slack, safe direction).

*The recurrence.* ẑ₁ = â(ẑ₀), so f₁ = ẑ₁ − Aẑ₀ = â(ẑ₀) − Aẑ₀ and ‖f₁‖ ≤ ε(ẑ₀) = ε₁ = δ₁ (line 271, 281). For j ≥ 2
the code computes W = â(ẑ_{j−1}) (line 274) and ẑ_j = fl(2W − ẑ_{j−2}) (line 276). Multiplication by 2 is exact
(no overflow assumed). The subtraction is one rounding per component: ẑ_j = (2W − ẑ_{j−2})(1 + δ) componentwise with
|δ| ≤ u, so ‖ẑ_j − (2W − ẑ_{j−2})‖ ≤ u‖2W − ẑ_{j−2}‖ ≤ (u/(1 − u))‖ẑ_j‖ (because ‖2W − ẑ_{j−2}‖ ≤ ‖ẑ_j‖/(1 − u)
componentwise). Hence

    ‖f_j‖ = ‖ẑ_j − 2Aẑ_{j−1} + ẑ_{j−2}‖ ≤ 2‖W − Aẑ_{j−1}‖ + u/(1−u)·‖ẑ_j‖ ≤ 2ε_j + (u/(1−u))‖ẑ_j‖,

which is δ_j after rounding the computed value up (line 278: `up(2.0 * eps[i] + (U/(1-U)) * zn[i])`; `norm2_upper`
gives ‖ẑ_j‖ from above, `U/(1-U)` is one rounding, the sum one more, and `up`'s factor 1 + 8u covers both). **Note:**
the statement writes δ_j = up(2ε_j + u/(1−u)·`norm2_upper`(ẑ_j)) for j ≥ 2 and δ₁ = ε₁ — this matches the code.

*Propagation.* Put e_j = ẑ_j − T_j(A)ŷ, e₀ = 0. For j = 1: e₁ = ẑ₁ − Aŷ = f₁. For j ≥ 2:
e_j = ẑ_j − T_j(A)ŷ = (2Aẑ_{j−1} − ẑ_{j−2} + f_j) − (2A T_{j−1}(A)ŷ − T_{j−2}(A)ŷ) = 2A e_{j−1} − e_{j−2} + f_j.
The homogeneous recurrence x_j = 2A x_{j−1} − x_{j−2} has fundamental solutions T_j(A), U_{j−1}(A); solving with
variation of constants and the initial data e₀ = 0, e₁ = f₁ gives e_j = Σ_{l=1}^{j} U_{j−l}(A) f_l. One verifies this
by induction: it holds for j = 1 (U₀ = I) and for j = 2 (e₂ = 2A f₁ + f₂ = U₁(A) f₁ + U₀(A) f₂ since U₁ = 2x); and
assuming it for j − 1, j − 2, the recurrence U_m = 2x U_{m−1} − U_{m−2} with U_{−1} = 0 gives the claim. Since
σ(A) ⊂ [−1, 1] and A is Hermitian, ‖U_m(A)‖₂ = max_{t∈σ(A)}|U_m(t)| ≤ m + 1 (the maximum of |U_m| on [−1, 1] is
m + 1, attained at ±1). Hence ‖e_j‖ ≤ Σ_{l=1}^{j} (j − l + 1)‖f_l‖ ≤ Σ_l (j − l + 1)δ_l = E_j. **Hypothesis needed:**
σ(A) ⊂ [−1, 1], i.e. Lemma 5 (c) must hold; without it ‖U_m(A)‖ is unbounded. The code's running form
S_j = up(S_{j−1} + δ_j), E_j = up(E_{j−1} + S_j) (lines 281–282) gives E_j ≥ Σ_{l≤j}(j − l + 1)δ_l exactly as the
telescoping E_j − E_{j−1} = S_j = Σ_{l≤j} δ_l requires, each addition rounded upward by `up`.

*The moment bound.* Writing ⟨ŷ, ẑ_j⟩ = ⟨ŷ, T_j(A)ŷ⟩ + ⟨ŷ, e_j⟩ and ⟨ŷ, T_j(A)ŷ⟩ − ⟨Ox, T_j(A)Ox⟩ decomposed as
⟨ŷ − Ox, T_j(A)ŷ⟩ + ⟨Ox, T_j(A)(ŷ − Ox)⟩, with ‖T_j(A)‖ ≤ 1 and ‖Ox‖ ≤ ‖ŷ‖ + e_y:

    |⟨ŷ, ẑ_j⟩ − ⟨Ox, T_j(A)Ox⟩| ≤ ‖ŷ‖E_j + e_y‖ŷ‖ + (‖ŷ‖ + e_y)e_y = ‖ŷ‖E_j + (2‖ŷ‖ + e_y)e_y.

Adding |Re v_i − ⟨ŷ_i, ẑ_j,i⟩| ≤ d_i (`exact_dot`, line 285; Re of a bound bounds the real part), summing over i,
and accounting for the floating-point sum fl(Σ_i Re v_i) (error ≤ γ_{g+1}Σ_i|Re v_i| — here `exact_sum` is correctly
rounded, so u·|Σ| suffices and γ_{g+1} is slack) and the division by g (one rounding, ≤ u|τ̂_j|), gives the stated
bound. **AGREES-WITH-REMARKS**: the γ_{g+1} term is slack (the code uses `exact_sum`, line 292); the statement does
not say that T_j(A) is Hermitian, which it is (A Hermitian, T_j real), and this is used implicitly in ‖T_j(A)‖₂ ≤ 1.

**Lemma 5 (b) (the lowest eigenvalue read from a certificate with S2 and S3 CERTIFIED).** Hypotheses as stated:
a claim of kind `'lowest'`, S2 (eigenpairs) and S3 (completeness) both CERTIFIED, and the subject is the operator
itself (`subject['sector'] is None`, line 913 — needed: a sector block's lowest eigenvalue bounds only that block).
S2 gives, for each claimed index i, an eigenvalue of H in [μ_i − r_i, μ_i + r_i] with r_i the stored radius; S3
states that the claimed intervals hold the *lowest* eigenvalues of H, i.e. there is no eigenvalue of H below the
union of the intervals and in particular λ_min(H) ≥ min_i (μ_i − r_i). `sub_down` rounds one `nextafter` step down
from fl(μ_i − r_i), hence `sub_down`(μ_i, r_i) ≤ μ_i − r_i exactly (the exact difference is within one ulp of the
rounded one and the extra step covers the tie). Taking the minimum over i (line 925) gives ℓ ≤ λ_min(H). The code
takes r_i = max(radius_i, existence_radius_i) (lines 921–924), the *larger* of the two stored radii, which only
lowers ℓ — safe. A non-finite ℓ is rejected (line 926). **AGREES.** *Remarks:* (1) the correctness rests entirely on
the semantics of S3 as stated ("the claimed intervals hold the lowest eigenvalues"), which is taken as given; if S3
only asserted that *some* eigenvalues lie in the intervals, ℓ would not be a lower bound on λ_min. (2) The code does
not check that the certificate's operator is the H passed to `certified_chebyshev_moments`; that check is done by
the caller `spectral_bounds_from_certificate` through `matrix_sha256` (lines 883–884) — necessary, and present.
(3) If `cert.arrays['eigenvalues']` is empty the function returns (None, '') (line 919), correct.

**Lemma 8 (c) (de Casteljau with rounding down).** Claim: with b⁽⁰⁾ = b and b⁽ᵏ⁾_i ≤ (1 − t*)b⁽ᵏ⁻¹⁾_i + t*b⁽ᵏ⁻¹⁾_{i+1}
for k = 1..m, i = 0..m − k, and b_i ≤ β_i for all i, the numbers l_k = b⁽ᵏ⁾₀ and r_k = b⁽ᵐ⁻ᵏ⁾_k satisfy
Σ_k l_k B_{k,m}(σ) ≤ Q(t*σ) and Σ_k r_k B_{k,m}(σ) ≤ Q(t* + (1 − t*)σ) for σ ∈ [0, 1].

*Proof.* Define the *exact* de Casteljau array β⁽ᵏ⁾ by β⁽⁰⁾ = β, β⁽ᵏ⁾_i = (1 − t*)β⁽ᵏ⁻¹⁾_i + t*β⁽ᵏ⁻¹⁾_{i+1}. The
classical subdivision identity (which I re-derive: write Q(t) = Σ β_i B_{i,m}(t); substituting t = t*σ and expanding
(1 − t*σ) = (1 − t*) + t*(1 − σ) and t*σ = t*σ, a binomial regrouping gives Q(t*σ) = Σ_k β⁽ᵏ⁾₀ B_{k,m}(σ), and
symmetrically Q(t* + (1 − t*)σ) = Σ_k β⁽ᵐ⁻ᵏ⁾_k B_{k,m}(σ); the induction is on m, using
B_{i,m}(t) = (1 − t)B_{i,m−1}(t) + t B_{i−1,m−1}(t)) holds for the exact array. It remains to show b⁽ᵏ⁾_i ≤ β⁽ᵏ⁾_i
for all k, i, by induction on k: true for k = 0 by hypothesis; and since the weights 1 − t* and t* are *nonnegative*
(this is where t* ∈ [0, 1] is needed, and it is the only place), b⁽ᵏ⁾_i ≤ (1 − t*)b⁽ᵏ⁻¹⁾_i + t*b⁽ᵏ⁻¹⁾_{i+1}
≤ (1 − t*)β⁽ᵏ⁻¹⁾_i + t*β⁽ᵏ⁻¹⁾_{i+1} = β⁽ᵏ⁾_i. Then Σ_k l_k B_{k,m}(σ) ≤ Σ_k β⁽ᵏ⁾₀ B_{k,m}(σ) = Q(t*σ) because
B_{k,m} ≥ 0 on [0, 1]. Same for the right part. **AGREES.**

*Code.* `_split(b, p, q)` (lines 371–383) with t* = p/2^q, w = 2^q − p computes `(w*cur[i] + p*cur[i+1]) >> q`. The
shift `>>` on Python integers is a *floor* division by 2^q, also for negative values, so each entry is ≤ the exact
convex combination — the hypothesis of (c) with the right direction. `left` collects cur[0] after each round
(= b⁽ᵏ⁾₀ = l_k) and `right` collects cur[-1] of round k, which is b⁽ᵏ⁾_{m−k} = r_{m−k}, then reversed (line 382),
giving r_0..r_m in order. Both p ≥ 0 and w ≥ 0 require 0 ≤ p ≤ 2^q, which the callers guarantee (`_prove_majorant`
line 418 checks the dyadic form and −1 ≤ ξ < 1; `_nonneg_pieces` line 440 clamps 0 < pk < 2^bits; `_nonneg_bernstein`
line 396 uses p = q = 1). **AGREES-WITH-REMARKS:** the statement does not say that the floor is applied to the
*intermediate* values of the array (and so compounds across rounds); the proof above covers exactly that, since the
induction only needs b⁽ᵏ⁾ ≤ exact-combination-of-b⁽ᵏ⁻¹⁾.

**Lemma 8 (a).** Q(t) = A(2t − 1) = Σ_k q_k t^k with q_k ∈ ℤ, and β_i = Σ_{k≤i} C(i,k)/C(m,k) q_k. *Proof:*
t^k = Σ_{i≥k} [C(i,k)/C(m,k)] B_{i,m}(t) is the standard monomial-to-Bernstein conversion; it follows from
B_{i,m}(t) = C(m,i) tⁱ(1−t)^{m−i} and the binomial expansion of t^k = t^k(t + (1−t))^{m−k}. Summing over k gives the
displayed β_i. The identity N_i = Σ_{k≤i} C(m−k, i−k) q_k with β_i = N_i/C(m,i) follows from
C(i,k)C(m,i) / C(m,k) = C(m−k, i−k) (both equal m!/(k!(i−k)!(m−i)!)). N_i ∈ ℤ. The code computes Q by Horner in
integers (lines 354–363, `R[k] -= q; R[k+1] += 2*q`, i.e. Q ← Q·(2t − 1) + coef) and then
`(N << _PREC)//math.comb(m, i)` (line 367), the floor, so b_i ≤ 2⁶⁴β_i with equality only when C(m,i) | 2⁶⁴N_i.
**AGREES.** *Remark:* the code's `_bernstein_int` takes m = len(A) − 1, the *array* length minus one, not the true
degree; this is correct (a degree-elevated representation is still exact) and makes the split well defined.

**Lemma 8 (b).** Σ_i b_i B_{i,m}(t) ≥ (min_i b_i)·Σ_i B_{i,m}(t) = min_i b_i, because B_{i,m} ≥ 0 on [0, 1] and
Σ_i B_{i,m} ≡ 1 (binomial theorem). **AGREES.** In the code `_nonneg_bernstein` (lines 386–399) uses the special
case min_i b_i ≥ 0 ⇒ polynomial ≥ 0 on the piece; the early return `False` when c[0] < 0 or c[-1] < 0 is sound
because b⁽⁰⁾₀ = β₀ ≤ 2⁶⁴Q(0) is an endpoint value lowered — a negative *endpoint* coefficient after lowering does not
prove Q < 0 there, so returning False is only a failure to prove, never a false claim. The depth cap (line 394)
likewise only fails to prove. **AGREES-WITH-REMARKS:** the statement says "an end coefficient is negative" is a stop,
which matches, but it should be said explicitly that this is a *heuristic* stop (the polynomial may still be ≥ 0).

**Lemma 5 (a) (Gershgorin).** Every eigenvalue λ of H satisfies |λ − h_ii| ≤ R_i = Σ_{k≠i}|h_ik| for some i
(take i the index of the largest component of an eigenvector), and h_ii is real for Hermitian H, so
λ ∈ [min_i(d_i − R_i), max_i(d_i + R_i)]. The code: `off = H - diag(H)` (line 72) is exact in binary64 (a stored
value minus itself is 0, other entries untouched); `abs_up` gives m_ik ≥ |h_ik| entrywise; `.sum(axis=1)` is a
floating-point sum of nonnegative numbers in an unspecified order, at most w − 1 additions, so the exact row sum is
at most fl(ρ_i)/(1 − γ_{w−1}) ≤ fl(ρ_i)/(1 − γ_w); line 76 divides by (1 − γ(w)) and applies `up` (one more
rounding, covered). Lines 77: `sub_down(d, R)` and `add_up(d, R)` round outward. **AGREES-WITH-REMARKS.**
*Remarks:* (i) the divisor uses w = max nnz per row of the *off-diagonal* part (line 74), the right count; (ii) when
`off.nnz == 0` the code sets R = zeros without the division (line 75–76) — correct and exact; (iii) the statement
says "the row sums … in any order", which the proof above supports since all terms are nonnegative.

**Lemma 5 (c) (the map onto [−1, 1]).** For binary64 c and s > 0 with (lo − c)s ≥ −1 and (hi − c)s ≤ 1 checked in
exact rationals, A = (H − cI)s is Hermitian and, since σ(H) ⊂ [lo, hi] and t ↦ (t − c)s is increasing (s > 0),
σ(A) = {(λ − c)s : λ ∈ σ(H)} ⊂ [(lo − c)s, (hi − c)s] ⊂ [−1, 1]. **AGREES.** *Code* (lines 95–107): the widening at
line 95–97 when hi − lo is tiny only enlarges [lo, hi] (safe: still contains σ(H), since `lo - pad < lo` and
`hi + pad > hi` in binary64 for pad > 0 unless they are equal, which they are not for pad ≥ |lo|2⁻⁴⁰ with finite
nonzero lo; for lo = hi = 0 pad = 2⁻⁴⁰ and the widening is strict). c = 0.5·lo + 0.5·hi: both halvings are exact and
the sum carries one rounding, so c ∈ [lo, hi] (the rounded midpoint of two binary64 numbers lies between them), hence
R = max(c − lo, hi − c) > 0 in exact rationals; S = 1/R exactly, sc = fl(S) stepped down if it exceeds S (lines
103–104), and line 106 *re-checks* the two conditions in exact rationals and raises otherwise. The exact check is the
load-bearing step; the construction before it is a heuristic. **AGREES.**

**Lemma 6 (Chebyshev moments through the stored vectors).** ‖T_j(A)‖₂ ≤ 1 since A is Hermitian with σ(A) ⊂ [−1, 1]
and |T_j| ≤ 1 on [−1, 1]. M := O T_j(A) O is Hermitian (O Hermitian, T_j(A) Hermitian), with
‖M‖₂ ≤ ‖O‖₂²‖T_j(A)‖₂ ≤ ‖O‖₂². Lemma 1 of C-07 gives |tr(PM) − tr(XXᴴM)| ≤ (2gs + gη)‖M‖₂. By Lemma 2 of C-07
(the same algebra with Hᵏ replaced by T_j(A)), tr(XXᴴ O T_j(A) O) = Σ_i ⟨Ox_i, T_j(A)Ox_i⟩. Dividing by g gives

    |τ_j − (1/g)Σ_i ⟨Ox_i, T_j(A)Ox_i⟩| ≤ (2s + η)‖O‖₂².

**AGREES.** *Code:* line 262, `proj = up(up(2*g*s + g*eta) * On * On)` with On = `inf_norm_upper`(O) ≥ ‖O‖₂ for
Hermitian O; the bound is divided by g at line 295. The `up` on the inner sum covers the three roundings of
2·g·s + g·η; the outer `up` covers the two products by On. **AGREES-WITH-REMARKS:** the statement does not name the
hypothesis ‖O‖₂ ≤ `inf_norm_upper`(O), which needs O Hermitian — guaranteed by `_as_matrix` (moments.py line 78).

**Proposition 3 (M6).** μ(S) = tr(P O E_A(S) O)/g. Positivity: for a Borel set S, E_A(S) is an orthogonal projector,
so O E_A(S) O = (E_A(S)O)ᴴ(E_A(S)O) ⪰ 0, and tr(P·M) ≥ 0 for M ⪰ 0 and P an orthogonal projector (trace of
P M P ⪰ 0). Countable additivity follows from that of E_A and continuity of the trace on the finite-dimensional
space. μ is carried by σ(A) ⊂ [−1, 1] because E_A(ℝ∖σ(A)) = 0. ∫T_j dμ = tr(P O T_j(A) O)/g = τ_j by the spectral
theorem. For p = Σ d_j T_j with p ≥ 1_{[−1,ξ]} pointwise on [−1, 1]: F(ξ) = ∫1_{[−1,ξ]} dμ ≤ ∫p dμ = Σ_j d_j τ_j
(μ positive). The outward evaluation Σ_j max(d_j τ_j^lo, d_j τ_j^hi) ≥ Σ_j d_j τ_j holds because τ_j ∈ [τ_j^lo,
τ_j^hi] and d_j τ_j ≤ max(d_j τ_j^lo, d_j τ_j^hi) termwise. Symmetrically below. 0 ≤ F(ξ) ≤ μ([−1,1]) = τ₀ ≤ τ₀^hi.
F(ξ) = 0 for ξ < −1 and = τ₀ for ξ ≥ 1 by the carrier. In energy units F_H(E) = F((E − c)s) because
E_A((−∞, (E−c)s]) = E_H((−∞, E]) when s > 0. **AGREES.** *Code:* `_bound_from` (lines 535–549) picks `hi if
(dj > 0) == upper else lo`, i.e. for `upper` the end maximising d_jτ_j, computes the sum in `Fraction` exactly,
divides by 2⁴⁰ exactly and steps outward with `nextafter` when the float does not already bound the rational
(lines 545–548). **AGREES.** *Remark:* `_bound_from` is called with `Dm`, the margin-shifted coefficients (line 677),
which is the polynomial actually proved — consistent. The ξ map is exact (`Fraction(E) - c) * sc`, line 815).

**Corollary (monotone envelope).** F(ξ) = μ([−1, ξ]) is nondecreasing in ξ since μ ≥ 0, hence F_H nondecreasing in
E. If L_l ≤ F(E_l) for l ≤ k then L_l ≤ F(E_l) ≤ F(E_k), so max_{l≤k} L_l ≤ F(E_k); symmetrically for the upper
bounds. **AGREES.** *Code* lines 829–838: running max over energies sorted ascending for `lower_monotone`, running
min from the right for `upper_monotone`, with the seeds 0.0 and t0_hi, which are valid bounds themselves
(Proposition 3). Correct even for repeated energies (equal F). The *reported* fields are `lower_monotone` and
`upper_monotone` (format_spectral line 939, the summary line 845).

## Code

| Statement | Code (certify_ed/spectral_bounds.py unless noted) |
| --- | --- |
| L5(a) Gershgorin | `_gershgorin` 62–77: exact off-diagonal 72–73, `abs_up` 75, `/(1-gamma(w))` + `up` 76, `sub_down`/`add_up` 77 |
| L5(b) lowest bound | `_lowest_lower_bound` 906–928: kind/sector 913, S2∧S3 915, max(radius, existence_radius) 921–924, `sub_down` + min 925, finiteness 926; used at 886, 893–895, 899 |
| L5(c) map | `chebyshev_interval` 80–108: widening 95–97, c 98, R, S 100–101, step down 103–104, **exact check 106**, raise 107 |
| L6 projector term | line 262 `proj`; `inf_norm_upper(O)` 192; divided by g at 295 |
| L7 â(z) | `apply_A` 242–244; ε(z) `matvec_error` 246–255 (`gA`, `gwA` 237, `modulus_up` 253, `up(norm2_upper(...))` 254) |
| L7 δ_j, E_j | δ₁ = ε₁ 271; δ_j 276–278; S, E 280–282; `exact_dot` 285; `_sum_bounds` 291; `exact_sum` 292–293; bound 295; outward ends 296 |
| L3 of C-07 (e_y) | line 260 |
| P3 measure/bounds | `distribution_bounds` 747–861; ξ exact 815; below/above the spectrum 816–822; `_one_side` 823–824; `_bound_from` 535–549 |
| Corollary | lines 829–838 |
| L8(a) | `_bernstein_int` 345–368 (Horner 354–363, floor 367) |
| L8(b) | `_nonneg_bernstein` 386–399 (min ≥ 0 at 392) |
| L8(c) | `_split` 371–383 (floor shift 379); cuts `_nonneg_pieces` 430–446; split at ξ `_prove_majorant` 416–427 |
| Sign conditions | `_prove_majorant` 402–427: A from T 406–410, ∓2⁴⁰ at 414, left/right 426–427 |
| Margin | `_prove_and_bound` 663–679: `_float_violation` 666, shift up 674, doubling 678 |

## Comparison with section 2 (read after the above)

**Lemma 5 (a).** The author's proof is the same as mine, step for step: the exactness of H − diag(H), the
nonnegative-terms sum with at most w − 1 roundings, the divisor 1 − γ_w, the `up`, and the outward ends. The author
writes fl(Σ m_k) = Σ m_k(1 + θ_k) with |θ_k| ≤ γ_{w−1}; this is the per-term form of what I wrote as
Σ m_k ≤ fl(ρ)/(1 − γ_{w−1}), and both give the stated divisor with slack of one index. No difference.

**Lemma 5 (b).** The author's one-sentence argument ("S3 CERTIFIED states that the claimed intervals hold exactly the
lowest eigenvalues, so the lowest eigenvalue is at least the smallest left end") is exactly my reading, and it
confirms that the correctness rests on the *semantics* of S3, which neither proof establishes here. The author does
not mention `sub_down`, the max(radius, existence_radius), the sector condition or the matrix-hash check; my
treatment of those four code-level points is additional and none of them contradicts the author. The author's
sentence for (b) also covers the intersection of the Gershgorin and certificate intervals, which my text treats
under Lemma 5 (c); the run's observation about padding (below) bears on the wording "the intersection", not on
the enclosure.

**Lemma 5 (c).** Identical: σ(A) = {(λ − c)s} ⊂ [(lo − c)s, (hi − c)s] ⊂ [−1, 1] from s > 0. The author does not
discuss the construction of c and sc, the widening, or the exact rational re-check at line 106; those are mine and
they are what makes the hypothesis "(lo − c)s ≥ −1 and (hi − c)s ≤ 1" true in the code rather than assumed. No
disagreement.

**Lemma 6.** The same proof with the same constants. The author adds the explicit |T_j(λ)| = |cos(j arccos λ)| ≤ 1
and notes T_j has real coefficients, hence M Hermitian; I had the same via "A Hermitian, T_j real". Neither statement
nor proof names ‖O‖₂ ≤ `inf_norm_upper`(O); my remark stands.

**Lemma 7.** Here the two derivations differ in *bookkeeping*, not in outcome, and the author's is the sharper one.

- *The matvec.* The author treats row i as a single inner product of length w + 1 by appending the term (−c, z_i) to
  the row, getting γ̇_{w+1} on the sum of the moduli of *all* w + 1 terms, then adds the multiplication by s with
  γ̇_{w+1} + u(1 + γ̇_{w+1}) ≤ γ̇_{w+2}. I split the dot product (γ_{w_i+2}) from the c-term (γ₃) and then took the
  larger. The author's route is cleaner and gives the same constant; the inequality γ̇_{w+1} + u(1 + γ̇_{w+1}) ≤
  γ̇_{w+2} is the standard γ_m + u(1 + γ_m) = γ_{m+1} in the real case, and in the complex case 2γ_{w+5} + u(1 + …)
  ≤ 2γ_{w+6} holds with room. One point my derivation names and the author's does not: the appended term is only an
  inner product of length w + 1 if the subtraction fl(Hz) − fl(cz) is counted as one of the w additions, which it is
  (the code performs it as a separate array subtraction, so the count is w products + (w − 1) additions + 1 product
  + 1 subtraction = w + 1 relative errors on each term); the two accountings agree.
- *The complex case.* The author cites `gamma_dot`'s conservative 2γ_{w+5} for the length-(w+1) product where I
  computed 2γ_{w+6} from the code's argument w_H + 2 at line 237. The difference is an index shift between "the
  argument given to `gamma_dot`" and "the length of the inner product"; both are above the Higham √2γ_{2w} and the
  code's actual constant is the larger, so both derivations are safe and mine matches the code's line 237.
- *The ε(z) vector.* The author counts "at most w + 4 roundings per component (the products and sums of fl(|H|m),
  the product |c|m_i, the addition, the products by s and by γ̇)", which is my count, and then — a step I did not
  make fully explicit — observes that the *quotient itself* is evaluated in floating point (the two gammas, the
  subtraction 1 − γ, the division: at most four further u), covered by `up`'s 1 + 8u, which after `up`'s own
  rounding is at least 1 + 6u. I had asserted "(1 + 8u)(1 − u)⁴ > 1" with the same four errors but had not accounted
  for the rounding of `up`'s own factor; the author's 1 + 6u margin is the correct and tighter statement, and it
  still covers four errors. The author additionally treats e_y,i, where the divisor 1 − γ_{w_O} does not cover the
  product by γ̇, so *five* errors must be covered — a case I did not separate and which the same factor covers
  (1 + 6u ≥ (1 − u)⁻⁵ for u = 2⁻⁵³). This is a gap in my text that the author's proof fills, not a defect in either.
- *The subtraction and f_j.* The author's "‖fl(a − b) − (a − b)‖ ≤ u‖a − b‖ ≤ u/(1 − u)‖fl(a − b)‖, with a = 2â(ẑ)
  the product error enters twice" is exactly my δ_j = 2ε_j + (u/(1 − u))‖ẑ_j‖, with the remark (which I made and the
  author states as "enters twice") that the factor 2 multiplies ε_j. The author notes the componentwise treatment of
  real and imaginary parts for complex data gives the same modulus bound; I had asserted the complex case without
  that sentence. Agreed.
- *Propagation.* Same recurrence, same U_m, same bound. The author gets ‖U_m‖ ≤ m + 1 from
  |sin((m+1)θ)/sin θ| ≤ m + 1 (a limit argument at θ ∈ {0, π}); I used max_{[−1,1]}|U_m| = m + 1 attained at ±1.
  Equivalent.
- *The moment bound.* The author's three-term split ⟨ŷ, e_j⟩ + ⟨ŷ − y, T_j(A)ŷ⟩ + ⟨y, T_j(A)(ŷ − y)⟩ is my split with
  the second and third terms in the other order; the three bounds ‖ŷ‖E_j, e_y‖ŷ‖, (‖ŷ‖ + e_y)e_y are identical. The
  author then does the rounding accounting I left as "covered by `up`": `math.fsum` is correctly rounded (one u),
  the additions of the projector/rounding/summation terms and the division by g make at most four errors inside the
  argument of `up`, and the spare γ_{g+1} Σ|Re v_i| term reaches it through up to six roundings, still inside
  1 + 8u because 1 + 7u − 8u² ≥ (1 − u)⁻⁶. My F4 called the γ_{g+1} term "pure slack"; the author calls it "spare
  while the sum is correctly rounded" — the same observation, and the author additionally verifies that the slack
  survives the six roundings, which my text did not check. I adopt it.

**Proposition 3.** The author's positivity argument is sharper than mine: tr(P O E(S) O) = ‖E(S) O P‖_F² ≥ 0 by
cyclicity and idempotence, where I argued via O E(S) O ⪰ 0 and tr(PM) ≥ 0. Both are correct; the author's identity
is an equality and needs no "trace of a product of PSD matrices" lemma. One point the author makes and I did not:
the *lower* side needs q ≤ 1_{[−1,ξ]} *at ξ itself*, and the condition "q ≤ 0 on [ξ, 1]" (closed) is stronger than
what is needed on (ξ, 1], so the value at ξ is covered — this is the half-open/closed subtlety I raised in my F1 and
then dismissed; the author's sentence settles it, and it settles it in the safe direction. My F1 is withdrawn as a
non-issue (and had in any case no counterexample).

**Corollary.** The author does not prove it separately; it follows from the monotonicity of μ as I wrote. No
difference.

**Lemma 8.** (a) The author's identity C(i,k)/C(m,k) = C(m−k, i−k)/C(m,i) is my
C(i,k)C(m,i)/C(m,k) = C(m−k,i−k) rearranged; same proof. (b) The author's "convex combination of the b_i" is my
Σ b_i B_{i,m} ≥ min b_i; same. (c) The author's induction is mine verbatim (nonnegative weights, b⁽ᵏ⁾ ≤ b̄⁽ᵏ⁾), and
the author adds the sentence I had to supply myself in the code paragraph: *for a chain of splits*, (c) is applied to
the polynomial R represented by the lowered coefficients of the piece being split, with R ≤ Q there, so the parts lie
below R and hence below Q. That is precisely the compounding point of my AGREES-WITH-REMARKS on 8 (c); the author
states it, so the remark about the statement's wording stands but the proof does not omit it.

**The Remark on the Hermite majorant.** Read for completeness; it is explicitly "not used by any bound", and I did
not derive it. Its Rolle/sign-change argument is self-consistent as written: 2n − 1 distinct zeros of p′ of degree
2n − 1, all simple, hence the alternation of minima at the nodes and maxima at the Rolle points, giving p ≥ 1 on
(−∞, ξ] and p ≥ 0 on [ξ, ∞). The closing sentence — the code only approximates these nodes in floating point, which
is why the margin exists — matches what I found at `_prove_and_bound` (lines 663–679) and explains the doubling
loop at line 678.

**Net effect.** No constant, direction or hypothesis of mine is contradicted by section 2. The author's proof is
more complete than mine in three places (the rounding of `up`'s own factor, hence 1 + 6u not 1 + 8u; the five-error
case of e_y,i; the six-roundings check of the spare γ_{g+1} term) and sharper in two (the single length-(w+1) inner
product; the Frobenius identity for positivity). My text is more complete than the author's in the code-level
checks of Lemma 5 (b) and (c) (sector, hash, `sub_down`, the exact re-check at line 106) and in naming the
underflow and summation-order hypotheses, which section 2 does not name either.

## Runs

The run of `docs/proofs/independent/adversarial_C-07b_spectral_bounds.py` at scale 1 (certify_ed 3.3.1.dev0, seed
20261124, 77.4 s) reports **violations: 0; expectations not met: 0**, with 257 observations and no script-internal
errors. Counts per statement: Lemma 5 (a) 260 cases; Lemma 5 (c) 300; Lemma 5 (b) 20 (all 20 certificates gave no
proved bound, because the generated S3 came out INCONCLUSIVE); Lemma 8 (a)(b)(c) 700; Proposition 3 `_bound_from`
900; `_prove_majorant` 220 (116 proved); Lemma 7 and M5 44; M6 `distribution_bounds` 14.

The observations are all outside the hypotheses or about wording, as classified in the Findings: the 228 "safe
widening" cases are the padding of lines 95–97 (the returned interval is wider than the intersection named in the
statement — enclosure unaffected, wording affected); the 7 "declared bound" cases pass a caller-declared interval
narrower than σ(H), which the docstring puts on the caller; the 20 Lemma 5 (b) cases exercise the correct
(None, '') return when S2 or S3 is not CERTIFIED; the 2 M5 subnormal cases return INCONCLUSIVE, i.e. the code
refuses rather than issues an unproved bound.

**Negative controls.** Of the ten controls, six detect everything or nearly everything:

- L8c (ceiling de Casteljau) 200/200, P3 (end of the interval flipped) 400/400, L5c (scale raised by one ulp)
  120/120, L8b (negative endpoint accepted) 200/200, M5 (projector term reduced) 30/30, L8a (ceiling instead of
  floor) 197/200. These pin the floor direction of Lemma 8 (a) and (c), the outward end selection of
  Proposition 3, the exactness of the Lemma 5 (c) check, the soundness of the endpoint stop, and the size of the
  projector term. The 3 undetected L8a cases are those where C(m,i) divides 2⁶⁴N_i, so floor and ceiling coincide
  and the control is a no-op there: **informational, the inequality is tight (an equality) on those inputs**, not
  ill-posed.
- L5a (divisor 1 − γ_w removed) 36/60: detected whenever the row sum actually loses a rounding. The 24 undetected
  cases have row sums that are exact in binary64 (few terms, or terms with a common exponent), so the divisor is
  pure slack there: **informational**.
- P3 (outward `nextafter` removed) 27/300: `float()` of the exact rational is correctly rounded, so on most inputs
  it already falls on the safe side and the step is redundant. The control is **informational on the 273
  undetected inputs (genuine slack: the rounding happens to go the right way) and well-posed on the 27 where it
  does not**; it does establish that the step is load-bearing somewhere.
- L7 (δ_j subtraction term removed) 0/60: on every reachable input 2ε_j already carries γ̇_{w+2}|H||z|, which
  dominates the u/(1 − u)‖ẑ_j‖ contribution by many orders. The inequality has **large slack there, so the control
  is informational, not ill-posed**: the term is needed for the proof (the subtraction of line 276 is a genuine
  rounding) but is numerically invisible against the matvec term unless ‖H‖ is far below the scale of ‖z‖, which
  the normalisation of Lemma 5 (c) prevents. A sharper control would have to make the matvec exact (H with
  power-of-two entries, w = 1) *and* force a rounding in the subtraction; the present generator does not reach
  that corner.
- L7 (γ̇_{w+2} lowered to γ₁ in ε) 4/90: detected only when w is large and the row sums are near-cancelling, which
  the generator produces rarely. **Informational on the other 86**: for small w, γ₁ and γ_{w+2} differ by a factor
  of order w and the margin of E_j and of the projector term absorbs it. The control is well-posed (it did fire),
  only weak.

No control is ill-posed. No control that fired contradicts a statement; the two near-zero controls (L7 subtraction
term, L7 γ̇ lowered) measure slack in the bound, which is consistent with the AGREES-WITH-REMARKS verdicts on
Lemma 7, and with the run finding no bound below the exact quantity.

## Findings

**F1 (withdrawn).** My earlier concern about the value at the split point ξ for the lower side is settled by
section 2: the code proves q ≤ 0 on the *closed* [ξ, 1], which is stronger than q ≤ 1_{[−1,ξ]} needs on (ξ, 1], so
the point ξ is covered on the safe side. No issue. none.

**F1' (observation — `cuts_r` is computed from the float `xf = float(xi)` while the split uses the exact dyadic).**
Line 421 `xf = float(xi)`; ξ = (E − c)s can need up to 106 significand bits, so `float(xi)` may round. The cuts are
*hints only* (Lemma 8 (c): any cut in [0, 1] is admissible, and the author's chain-of-splits sentence confirms that
each part is proved against the lowered coefficients of its parent), so no bound is affected. Exact instance:
c = 0, s = 1 + 2⁻⁵², E = 2⁻¹ + 2⁻⁵³ gives ξ = 2⁻¹ + 2⁻⁵² + 2⁻¹⁰⁵, while `float(ξ)` = 2⁻¹ + 2⁻⁵², losing 2⁻¹⁰⁵.
Harmless. **Observation, not a violation.**

**F2 (GAP — the summation-order hypothesis of `apply_A` is not named).** `apply_A` is `((H @ Z) - c * Z) * sc`
(line 244); for dense H the BLAS GEMM order and any extended-precision or FMA accumulation are unspecified. The
bound γ̇_{w+2} covers any order of w products and w − 1 additions, and blocked or FMA accumulation can only reduce
the error, so no counterexample exists; but neither the statement nor section 2 names "any summation order, no
kernel that changes the term count". The author's own phrasing "evaluated in a particular order with one rounding
per product and per addition" is the hypothesis, left implicit. **No counterexample; a missing hypothesis.** none.

**F3 (observation — the no-underflow hypothesis is scanned only on X, H.data and O.data).** Lines 211–215 scan the
inputs; `e_y`, `Y`, the iterates `Z`, `delta`, `S`, `E`, `step1` and the products of line 295 are not scanned, as
section 3 concedes and section 2 does not address. Inputs that pass the scan but make derived quantities subnormal
are outside the hypothesis. Example: O = diag(2⁻⁵⁰⁰), X = e₁·2⁻⁵⁰⁰ (both pass the scan), then Y = 2⁻¹⁰⁰⁰ is
subnormal. The run's two subnormal M5 cases returned INCONCLUSIVE rather than an unproved interval. **Observation.**

**F4 (resolved — the γ_{g+1} Σ|Re v_i| term is spare).** The code sums with `exact_sum`/`math.fsum` (line 292),
correctly rounded, so u|Σ| would suffice; section 2 agrees ("spare while the sum is correctly rounded") and in
addition checks that this spare term survives the up to six roundings on its way into the argument of `up`, since
1 + 7u − 8u² ≥ (1 − u)⁻⁶ — the step my text omitted. Safe direction. none.

**F5 (remark — `norm2_upper(ynorm)` is used for ‖ŷ_i‖ in both the step-1 term and the ‖ŷ‖E_j term).** Both need an
upper bound on ‖ŷ_i‖ and `norm2_upper` gives one; lines 261, 263, 291. Section 2 uses the same quantity. none.

**F6 (observation — `distribution_bounds` reads `m["value"]` and `m["interval"]` from the record).** The docstring
(lines 754–757) states that a record whose `record_sha256` was recomputed after an edit passes the integrity check;
`check_record=False` is marked in the output. M6 is conditional on the moment intervals, which is what both the
statement and section 2 assume. **Observation**, not a violation of any stated bound.

**F7 (remark — `_prove_majorant` line 414 subtracts `sign * one` from A[0] only).** For `upper` it proves
A − 2⁴⁰ ≥ 0 on [−1, ξ] and A ≥ 0 on [ξ, 1], i.e. p ≥ 1 and p ≥ 0; with the author's closed-interval remark this is
exactly the condition of Proposition 3, the dyadic rounding absorbed because the rounded D is both proved and summed
(`_bound_from(Dm, ...)`, line 677). none.

**F8 (remark — `_dyadic` uses `round`).** Sound because the rounded integer coefficients D are the ones proved and
the ones summed; the float `d` is a heuristic. Lines 665, 676–677. none.

**F9 (observation — `chebyshev_interval` widening when hi − lo is tiny).** Lines 95–97 replace [lo, hi] by
[lo − pad, hi + pad] with pad = max(|lo|, |hi|, 1)·2⁻⁴⁰; since pad ≥ |lo|2⁻⁴⁰ ≫ ulp(lo)/2, the widening is strict.
The run saw this 228 times, e.g. hi − lo = 2.8487002931886375e-200 widened to ±9.094947017729282e-13. Section 1
calls the result "the intersection" of the Gershgorin and certificate intervals, which the padding makes false as
*wording*; the enclosure still holds, so no bound is affected. **Observation on wording.** The run's 7 "declared
bound" cases are caller-declared intervals narrower than σ(H), outside the hypotheses by the docstring.

**F10 (remark — `_gershgorin` requires a real diagonal, raised at line 70).** `_as_matrix` enforces Hermiticity
exactly (moments.py 78), so the branch is defensive. none.

**F11 (resolved — the statement writes γ̇_{w+2} but the divisor is 1 − γ_{w+4}).** Both are deliberate and safe;
section 2 gives the w + 4 count explicitly ("the products and sums of fl(|H|m), the product |c|m_i, the addition,
the products by s and by γ̇") and the w + 2 from γ̇_{w+1} + u(1 + γ̇_{w+1}) ≤ γ̇_{w+2}. none.

**F12 (new, from section 2 — my ε(z) accounting omitted the rounding of `up`'s own factor).** I wrote
"(1 + 8u)(1 − u)⁴ > 1"; the factor 1 + 8u is itself rounded once, so only 1 + 6u is guaranteed, and the author
states this. 1 + 6u ≥ (1 − u)⁻⁵ for u = 2⁻⁵³, so the four errors of the quotient and the five of e_y,i are both
covered and no bound changes. This is a gap in my text, filled by the author's. none.

## Verdict

- **Lemma 5 (a):** AGREES-WITH-REMARKS (the divisor γ_w covers the w − 1 additions with slack; `off.nnz == 0` path
  exact).
- **Lemma 5 (b):** AGREES (rests on the stated semantics of S3, as the author's proof also does; the sector and hash
  checks are present and are mine to add).
- **Lemma 5 (c):** AGREES (the exact rational re-check at line 106 is the load-bearing step; the padding of lines
  95–97 makes "the intersection" a wording issue only).
- **Lemma 6:** AGREES-WITH-REMARKS (the unnamed hypothesis ‖O‖₂ ≤ `inf_norm_upper`(O) for Hermitian O).
- **Lemma 7:** AGREES-WITH-REMARKS (constants reproduced and confirmed by section 2, whose single length-(w+1)
  inner product is the cleaner route to γ̇_{w+2}; slack in w + 4 versus w + 2 in the divisor and in γ_{g+1} versus
  u for the correctly rounded sum; the summation-order hypothesis of F2 and the underflow scope of F3 remain
  unnamed by both; my own `up`-factor accounting is corrected by the author, see F12).
- **Proposition 3:** AGREES (the author's closed-interval remark at ξ settles the point raised in F1, which is
  withdrawn).
- **Corollary:** AGREES.
- **Lemma 8 (a):** AGREES.
- **Lemma 8 (b):** AGREES.
- **Lemma 8 (c):** AGREES (the floor at every intermediate value is exactly what the induction needs; the author's
  chain-of-splits sentence supplies the compounding step explicitly).
- **M5 as computed:** AGREES-WITH-REMARKS (every bound rounded in the safe direction; underflow of derived
  quantities outside scope; the run found no interval failing to contain the exact moment).
- **M6 as computed:** AGREES-WITH-REMARKS (conditional on the moment intervals; the sign conditions are proved
  exactly and the sums are rounded outward; 14 checked cases, no violation).

**Verdict: AGREES-WITH-REMARKS — no bound was found below the exact quantity, by proof, by the comparison with
section 2, or by the run (0 violations, 0 expectations not met, every negative control either detected or shown
to be informational through slack); the remarks concern slack, unnamed hypotheses (summation order, underflow of
derived quantities) and the integrity-check scope of M6.**

UNVERIFIED (D-12).
