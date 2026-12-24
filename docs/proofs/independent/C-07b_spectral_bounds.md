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

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**The change.** The only change of this document since 05fa75e is the 'Code:' paragraph, which now names thirteen
items: `fp.U`, `fp.UNDERFLOW_THRESHOLD`, `fp.abs_up`, `fp.add_up`, `fp.exact_dot`, `fp.gamma`, `fp.gamma_dot`,
`fp.max_nnz_per_row`, `fp.modulus_up`, `fp.norm2_upper`, `fp.sub_down`, `fp.up`, `moments._sum_bounds`. The changed
part is the claim that statements M5 (Lemmas 5–7) and M6 (Proposition 3, Lemma 8, Corollary) rely on them. Each is
checked below against what the statement assumes.

**`fp.U` (fp.py:34).** Used throughout M5: Lemma 7's δ_j = up(2ε_j + u/(1 − u)·norm2_upper(ẑ_j)), the term u|τ̂_j|
of Lemma 7's final bound, the 2u|τ̂_j| of b_j, and every γ through `gamma`. Assumption: U = u = 2⁻⁵³ exactly, the
binary64 unit roundoff. `2.0 ** -53` is an exact power of two in the normal range; round to nearest with a 53-bit
significand has relative error ≤ 2⁻⁵³. **Holds.** The appearance of u/(1 − u) in δ_j (rather than u) is the right
constant for undoing one rounding on a computed quantity: if ẑ = fl(z) then |ẑ − z| ≤ u|z| ≤ u|ẑ|/(1 − u).

**`fp.gamma` (fp.py:95–100).** Used by Lemma 5 (a) (R̄_i = up(ρ_i/(1 − γ_w))), Lemma 7 (the division by
1 − γ_{w+4} inside ε(z); γ_{g+1} in the summation term), and through `gamma_dot` and `norm2_upper`. Assumption:
gamma(n) ≥ γ_n = nu/(1 − nu), the Higham constant with |∏(1 + d_i)^{±1} − 1| ≤ γ_n for |d_i| ≤ u, nu < 1. The code
performs three roundings (line 97 `n * U`, line 100 numerator/denominator and the division), each of either sign,
so the returned value can be below γ_n by a relative (1 − u)³ ≥ 1 − 3u. **`gamma` is not an upward-rounded
helper.** Where M5 uses it the shortfall is absorbed: Lemma 5 (a)'s R̄_i is wrapped in `up` (≥ 6.99u of slack
against the ≤ 3u of `gamma` plus ≤ 2u of the quotient and its reciprocal); Lemma 7's ε(z) is wrapped in `up` and
its argument already carries `norm2_upper`'s own (1 + γ_{n+2})(1 + 8u). The direction of the *use* matters: in
R̄_i = up(ρ_i/(1 − γ_w)) a γ_w that is too small makes 1 − γ_w too large, hence the quotient too small — the wrong
direction — but by at most a relative 3u·γ_w/(1 − γ_w) ≪ 6.99u. **Holds only with the guard; flagged.**
The refusal at nu ≥ 0.5 (lines 98–99) is conservative: it refuses some n for which γ_n is finite, and refuses every
n for which it is not. In Lemma 5 (a) the index is w (the row width) and in Lemma 7 it is w + 4 and g + 1; for a
matrix with more than 2⁵²/1 ≈ 4.5·10¹⁵ nonzeros per row the refusal fires, which no stored matrix reaches.

**`fp.gamma_dot` (fp.py:103–111).** Used by Lemma 6/Lemma 7: γ̇_{w+2} in â(z)'s bound |â(z)_i − (Az)_i| ≤
s γ̇_{w+2}(Σ_k|h_ik||z_k| + |c||z_i|) and in ε(z). Assumption: γ̇_m bounds the relative error of an inner product
of at most m nonzero terms, in real or complex arithmetic. The index w + 2 is the right count for â: w products
h_ik z_k plus w − 1 additions is γ_w; the subtraction of fl(c z_i) adds the rounding of that product (1) and of the
subtraction (1), and the final multiplication by s adds one more — the statement's index w + 2 covers w + 1
of these three extra roundings with γ̇_{w+2} ≥ γ_{w+2}, and the leftover is covered by the division by
(1 − γ_{w+4}) in ε(z), whose index is two higher again. The real branch returns `gamma(n)` (Higham eq. 3.5); the
complex branch returns 2γ_{n+4}, which dominates the §3.6 complex inner-product constants with a wide margin
(2(n + 4)u against the ≈ √2(2n + 2)u of the standard complex analysis: 2n + 8 > 2.829n + 2.829 fails for large n —
check: 2(n+4) ≥ √2(2n+2) ⟺ 2n + 8 ≥ 2.8284n + 2.8284 ⟺ 5.1716 ≥ 0.8284n ⟺ n ≤ 6.24). **This is a genuine
concern for the complex branch at large n**, and it is recorded under Findings: the docstring's claim that
2γ_{n+4} "dominates the complex inner-product bounds of Higham 2002 Section 3.6" needs the right form of those
bounds. Higham §3.6 gives, for a complex inner product computed as above, |fl(xᴴy) − xᴴy| ≤ √2 γ_{n+2} Σ|x_k||y_k|
when the complex multiplication is the standard four-product form and γ is taken at the real-operation count; with
Σ|x_k||y_k| the *complex* moduli, the constant √2γ_{n+2} is what must be dominated, and 2γ_{n+4} ≥ 2γ_{n+2} >
√2γ_{n+2} holds for every n. The resolution is that the Higham constant is √2γ_{n+2}, not √2γ_{2n+2}: the four real
products of one complex product are *parallel*, not sequential, so the dependency chain length is n + 2, not 2n + 2.
With that reading 2γ_{n+4} dominates for every n ≥ 1 with a factor ≥ √2. **Holds, under the reading of Higham §3.6
in which the index counts the chain length and not the real-operation count; the document does not say which
reading it takes.** The clamp `max(int(n), 1)` is upward at 1; `int(n)` truncates toward zero — in M5 every index
(w + 2, g + 1) is an integer, so this is not exercised.

**`fp.add_up` (fp.py:135–137) and `fp.sub_down` (fp.py:130–132).** Used by Lemma 5 (a): the Gershgorin ends
`sub_down`(d_i, R̄_i) and `add_up`(d_i, R̄_i); by Lemma 5 (b) for ℓ = `sub_down`(μ_i, r_i); by Lemma 7 for the
recurrences S_j = up(S_{j−1} + δ_j), E_j = up(E_{j−1} + S_j) (there through `up`, but the mapping names `add_up`
for the outward ends of b_j). Assumption: add_up(a, b) ≥ a + b exactly and sub_down(a, b) ≤ a − b exactly.
Proof: fl(a + b) = (a + b)(1 + d), |d| ≤ u, so |fl(a + b) − (a + b)| ≤ u|a + b| < ulp(fl(a + b)) whenever
a + b ≠ 0 and no underflow — actually round to nearest gives |fl(a+b) − (a+b)| ≤ ½ulp(fl(a+b)), so the exact
a + b lies strictly within one ulp of fl(a + b) and `np.nextafter(fl(a+b), +∞)` ≥ a + b. In the subnormal range
addition is *exact* (Sterbenz and the subnormal grid: the sum of two binary64 numbers whose exact sum is subnormal
is representable), so nextafter still gives ≥. Edge cases: if a + b is exactly representable, fl(a+b) = a + b and
nextafter gives the strictly larger neighbour — still an upper bound, one ulp of slack. If fl(a + b) = +∞,
nextafter(+∞, +∞) = +∞ ≥ anything. If a + b = 0 exactly, nextafter(0, +∞) = 2⁻¹⁰⁷⁴ > 0 ≥ 0. Symmetrically for
sub_down. **Both hold with no hypothesis beyond round to nearest.** Note they are *strict* one-ulp moves, so they
are never tight but never wrong.

**`fp.up` (fp.py:232–234).** Used by Lemma 5 (a) (R̄_i), Lemma 7 (ε(z), δ_j, S_j, E_j, b_j), Proposition 3's
reported ends. Assumption: up(x) ≥ x for the nonnegative computed x it is applied to, with enough slack for the
roundings the formula does not count. up(x) = fl(x·_GUARD) with _GUARD = 1 + 8u exact, so for x ≥ 0 finite,
up(x) ≥ x(1 + 8u)(1 − u) > x(1 + 6.99u). **Holds for x ≥ 0**; for x < 0 it is a lower bound, and the statements do
not name the nonnegativity hypothesis. Every quantity it is applied to in M5 (a row-sum bound, a norm bound, a sum
of nonnegative δ's) is nonnegative by construction. Flagged as an unstated hypothesis.

**`fp.norm2_upper` (fp.py:451–461).** Used by Lemma 7 three times: inside ε(z) (the norm of the vector
γ̇_{w+2} s(fl(|H|m) + |c|m)/(1 − γ_{w+4})), in δ_j (norm2_upper(ẑ_j)), and in the ‖ŷ_i‖ of the final bound.
Assumption: norm2_upper(v) ≥ ‖v‖₂ exactly, for any magnitude including subnormal entries. The code computes
s = fl(‖v‖₂) by `np.linalg.norm` (line 460) and returns s·(1 + γ_{n+2})·_GUARD + norm_underflow_term(·) (line 461).
The standard-model account: each square v_k² carries one rounding, the sum of n of them carries n − 1, the square
root one — total relative error ≤ γ_{n+2} in the worst case after the square root halves the exponent, so
‖v‖₂ ≤ fl(‖v‖₂)(1 + γ_{n+2}) up to the guard, and the additive `norm_underflow_term` covers squares that underflow
(INT-05). Multiplying by _GUARD = 1 + 8u absorbs the roundings of forming (1 + γ_{n+2}) and the two multiplications
(line 461 performs fl(fl(s·(1 + γ(n+2)))·_GUARD): two roundings ≤ 2u, plus the ≤ 3u shortfall of `gamma(n+2)` and
the rounding of 1.0 + gamma(...) ≤ 1u — total ≤ 6u < 6.99u). **Holds.** Hypothesis: 1 ≤ n ≤ 2²⁶ (line 459,
`check_guard_range`, GuardRangeError above), which Lemma 7 does not state; above it the helper refuses rather than
under-bounds. Also `binary64` at line 457 refuses types wider than binary64 and converts narrower ones exactly.

**`fp.modulus_up` (fp.py:267–316).** Used by Lemma 7: m = `modulus_up`(z) in ε(z). Assumption: m ≥ |z| entrywise,
exactly. Real floating input (lines 296–298): `np.abs` is exact (a sign-bit clear), so m = |z| exactly. ✓.
Complex input (lines 305–316, via `_modulus_up_into`): the docstring's Lemma M gives
m = fl(fl(√(fl(x²) + fl(y²)))·(1 + 8u)) when max(|x|,|y|) ∈ {0} ∪ [2⁻⁵⁰⁰, 2⁵⁰⁰], with rescaling by a power of two
outside that window. The five roundings (x², y², the sum, the square root, the final product) give a relative error
at most (1 + u)⁴ − 1 < 4.01u downward in the worst case, and (1 + 8u) ≥ (1 + u)⁴·(1 + u) covers it with margin;
the scaled branch adds the rounding of a subnormal component to the grid, also covered. ✓. Integer/boolean input
(lines 299–304): `np.abs(z.astype(float64))` is exact below 2⁵³ and the step up at line 303 covers the conversion
rounding at and above 2⁵³. ✓. Refusals: sparse (293), object/other dtypes (306), wider than complex128 (308).
**Holds as assumed.** Hypothesis for M5: the vectors ẑ_j passed to it are binary64 (or narrower) dense arrays — the
entry points enforce this (precision.py).

**`fp.abs_up` (fp.py:370–397).** Used by Lemma 5 (a): the upper moduli m_ik ≥ |h_ik| of H's off-diagonal part, and
by Lemma 7 through fl(|H|m). Assumption: abs_up(A) ≥ |A| entrywise for the matrix A *as summed*. Real floating
sparse (line 385–386): `abs(A)` is exact. ✓. Complex/integer sparse (387–396): `modulus_up` on the data array,
indices copied, format preserved. ✓. Dense (397): `modulus_up`. ✓. The critical step is lines 383–384: a
non-canonical sparse matrix (unsorted or **repeated** indices) is summed first, so that the result refers to the
matrix A represents, not to its stored values. Without this, a matrix storing 1 and 1 at one position would give
moduli 1 and 1, whose row sum is 2 = |1 + 1| — here summing happens to agree — but storing 1 and −1 at one position
gives stored moduli summing to 2 while the represented entry is 0, so the row sum R_i would be *larger*, still an
upper bound. In the other direction, storing 3 and −1 gives represented entry 2, |2| = 2, stored moduli sum 4 ≥ 2:
**the stored-modulus row sum is always ≥ the represented-modulus row sum** by the triangle inequality, so for
Lemma 5 (a) the summing is not needed for safety, only for tightness. It *is* needed where a Frobenius norm is
taken (fro_upper's docstring makes the same point in the opposite direction). **Holds as assumed, with margin.**
Narrow dtypes are widened exactly at line 384 before summing.

**`fp.max_nnz_per_row` (fp.py:511–514).** Used by Lemma 5 (a) (the index w of γ_w in R̄_i) and Lemma 7 (the w of
γ̇_{w+2} and γ_{w+4}). Assumption: the returned integer is ≥ the actual number of nonzero terms summed in any row
of H. Sparse branch (512–514): `A.tocsr()` then `max(diff(A.indptr))`, the largest number of *stored* entries in a
row. If the matrix is non-canonical with repeated indices, the stored count ≥ the distinct count, so w is an upper
bound on the number of distinct terms — and the summation actually performed by a CSR matvec sums the stored
entries, so the stored count is exactly the right index. ✓. Empty matrix: returns 0 (line 514, `if A.shape[0]`),
and then γ_w = γ_0 = 0 — correct, since an empty matrix produces no roundings; but `gamma_dot` clamps the index to
1 (line 110), giving γ₁ > 0, which is upward. ✓. Dense branch (515): `shape[1]`, the full column count, which is
≥ the number of nonzeros in any row. ✓ (upper bound, possibly loose). **Holds as assumed**, with the remark that
for a dense H with many zeros the index is loose but never low.

**`fp.exact_dot` (fp.py:889–920).** Used by Lemma 7: (v_i, d_i) = `exact_dot`(ŷ_i, ẑ_j), and the d_i enter the
final bound additively. Assumption: |v_i − ŷ_iᴴẑ_j| ≤ d_i, with v_i and d_i finite exactly when the bound is
claimed. The code uses TwoProduct splitting (`_two_product_split`, returning the rounded products p, the exact
error terms e, and a count t of the products left out because they underflow below 2⁻⁹⁶⁷) and a correctly rounded
summation (`exact_sum`, math.fsum's value by construction). Real branch (918–920): s = exact_sum(p ∪ e), so s is
the correctly rounded value of the exact sum of the kept products, giving |s − Σ_kept| ≤ u|s|; the returned
err = 2u|s| + t·TINY_BOUND covers that (with a factor 2 of slack) plus the t left-out products, each below
2⁻⁹⁶⁷ ≤ TINY_BOUND = 2⁻⁹⁶⁶. ✓. Complex branch (904–917): four real TwoProduct splits, two correctly rounded sums,
err = 2u(|re| + |im|) + (t₁+t₂+t₃+t₄)TINY_BOUND, with the overflow fallback 2u|re| + 2u|im| at line 916 when
|re| + |im| overflows. The factor 2 covers the conversion of the correctly rounded real and imaginary parts into
the complex result: |s − exact| ≤ u|re| + u|im| ≤ 2u(|re| + |im|)/2 — in fact u(|re| + |im|) suffices and 2u is a
factor-2 margin. ✓. **Holds as assumed.** Hypothesis: the pair is finite (line 894–895 states the bound holds
exactly when every product rounds finite and the sum rounds into range; otherwise s and err are not finite and no
bound rests on them — Lemma U2b). M5 inherits this; the document's section 3 records the subnormal observations
(`tests/test_underflow_observations.py`) and states that the additive term of `exact_dot` is what keeps the
intervals valid near 1e-160. ✓ consistent.

**`fp.UNDERFLOW_THRESHOLD` (fp.py:52, 2⁻⁹⁰⁰).** Used by M5's scan: "The scan covers the stored vectors and the
entries of H and O and makes M5 INCONCLUSIVE when one of them is below the threshold". Assumption: an input
passing the scan (every nonzero magnitude ≥ 2⁻⁹⁰⁰) makes the no-underflow hypothesis of the standard model hold
for the operations the bounds account for. The constant is exact (a power of two, normal range). Whether 2⁻⁹⁰⁰ is
*sufficient* is not established by this document and the document says so explicitly: "for the products formed
later (ŷ = fl(Ox), the iterates ẑ_j and the products of b_j …) the hypothesis is assumed, not scanned". So the
constant's role is to screen the *stored* data, and the statement's own section 3 records that inputs passing the
scan can still make later products subnormal (‖O‖ near 1e-160 or 1e-170). **The constant does what the statement
assumes of it — it is the threshold of the scan — but the statement is explicit that passing the scan does not
establish the hypothesis for the derived products.** That is a known open item (UNVERIFIED, D-12), not a defect of
the constant.

**`moments._sum_bounds` (moments.py:127–133).** Used by Lemma 7's b_j: the sum of the nonnegative rounding terms
(the projector term, the (2‖ŷ‖ + e_y)e_y terms, the ‖ŷ‖E_j terms, the d_i, the γ_{g+1}Σ|Re v_i| term) before the
division by g. Assumption: the returned value is ≥ the exact sum of the nonnegative terms, or +∞. `math.fsum`
returns the **correctly rounded** value of the exact sum (line 131), so |fsum − Σ| ≤ u·Σ — the returned value can be
**below** the exact sum by a relative u. The docstring says exactly this ("one relative error u"). **So
`_sum_bounds` is not itself an upper bound.** The statement's b_j = up((projector term + rounding terms)/g) +
2u|τ̂_j| wraps the whole in `up`, whose ≥ 6.99u covers the ≤ 1u of fsum plus the ≤ 1u of the division by g plus the
roundings of the outward ends. ✓. The OverflowError branch (132–133) returns `math.inf`, which is a valid upper
bound (and the comment notes the plain sum would have given inf too). ✓. **Holds in the guarded use of M5;
flagged, since the helper alone is not an upper bound.**

**M6 (Proposition 3, Lemma 8, Corollary).** These are exact-arithmetic statements: the measure μ, the sign
conditions, the Bernstein/de Casteljau argument of Lemma 8, the integer arithmetic with floor shifts (b_i =
⌊2⁶⁴N_i/C(m,i)⌋, the dyadic t* = (ξ+1)/2, the cuts at multiples of 2⁻³⁰, bisection to depth 40). Of the newly named
items, M6 uses only those that reach it through M5's moment intervals τ_j^lo, τ_j^hi, i.e. all the floating-point
helpers above by way of b_j. Lemma 8 (c)'s hypothesis "b⁽ᵏ⁾_i ≤ (1 − t*)b⁽ᵏ⁻¹⁾_i + t*b⁽ᵏ⁻¹⁾_{i+1}" is satisfied by
integer floor arithmetic, which rounds *down*, the safe direction for a lower bound on Q. No newly named item
enters that chain. ✓. The energy map ξ = (E − c)s is stated to be exact rational arithmetic on dyadics, so no
floating-point helper is involved. ✓.

### Code

| newly named item | definition | statements that use it | role assumed |
|---|---|---|---|
| `fp.U` | fp.py:34 | Lemma 7 (δ_j, u\|τ̂_j\|), b_j (2u\|τ̂_j\|), all γ | u = 2⁻⁵³ exactly |
| `fp.UNDERFLOW_THRESHOLD` | fp.py:52 | M5's scan (section 3 of the document) | the scan threshold, 2⁻⁹⁰⁰ |
| `fp.abs_up` | fp.py:370–397 | Lemma 5 (a) (m_ik ≥ \|h_ik\|), Lemma 7 (fl(\|H\|m)) | entrywise ≥ \|·\| |
| `fp.add_up` | fp.py:135–137 | Lemma 5 (a) (upper Gershgorin end), b_j's outward ends | ≥ a + b |
| `fp.exact_dot` | fp.py:889–920 | Lemma 7 ((v_i, d_i)) | \|v − xᴴy\| ≤ d |
| `fp.gamma` | fp.py:95–100 | Lemma 5 (a) (γ_w), Lemma 7 (γ_{w+4}, γ_{g+1}) | ≥ γ_n |
| `fp.gamma_dot` | fp.py:103–111 | Lemma 7 (γ̇_{w+2}) | ≥ the inner-product constant |
| `fp.max_nnz_per_row` | fp.py:511–514 | Lemma 5 (a) (w), Lemma 7 (w) | ≥ the terms summed per row |
| `fp.modulus_up` | fp.py:267–316 | Lemma 7 (m = modulus_up(z)) | entrywise ≥ \|z\| |
| `fp.norm2_upper` | fp.py:451–461 | Lemma 7 (ε(z), δ_j, ‖ŷ_i‖) | ≥ ‖v‖₂ |
| `fp.sub_down` | fp.py:130–132 | Lemma 5 (a) (lower Gershgorin end), (b) (ℓ) | ≤ a − b |
| `fp.up` | fp.py:232–234 | Lemma 5 (a) (R̄_i), Lemma 7 (ε, δ_j, S_j, E_j, b_j) | ≥ x for x ≥ 0 |
| `moments._sum_bounds` | moments.py:127–133 | Lemma 7 (the sum of b_j's terms) | correctly rounded sum (±u) |

Rounding directions, line by line:

* fp.py:34 — exact power of two; U = u.
* fp.py:97–100 — three roundings, net direction **either**; a shortfall of ≤ 3u relative is possible (see Findings).
* fp.py:110 — `max(int(n), 1)` clamps up at 1 (safe); `int(n)` truncates toward zero (a hazard, not exercised:
  every index of M5 is an integer).
* fp.py:111 — the index shift n + 4 and the factor 2 are both upward; the factor 2 is exact.
* fp.py:132 — `np.nextafter(np.subtract(a, b), -inf)`: one step **down** from fl(a − b), hence ≤ a − b. ✓
* fp.py:137 — `np.nextafter(np.add(a, b), +inf)`: one step **up**, hence ≥ a + b. ✓
* fp.py:234 — `float(x) * _GUARD`: upward for x ≥ 0 only.
* fp.py:297 — `np.abs` on real floating data: exact.
* fp.py:303 — `np.nextafter(m, inf)` for integer magnitudes ≥ 2⁵³: upward, covers the conversion rounding.
* fp.py:386 — `abs(A)` for real floating sparse data: exact.
* fp.py:383–384 — `summed` before the moduli, so the result refers to the represented matrix.
* fp.py:459 — `check_guard_range`: refuses n > 2²⁶ (GuardRangeError) before computing.
* fp.py:461 — `s * (1.0 + gamma(n + 2)) * _GUARD + norm_underflow_term(...)`: the guard upward, the additive term
  upward.
* fp.py:513–514 — `max(diff(indptr))` is the stored count per row, ≥ the distinct count; 0 for an empty matrix.
* fp.py:515 — `shape[1]`, ≥ any row's nonzero count.
* fp.py:916, 920 — `err = 2U|·| + t·TINY_BOUND`: both terms upward; TINY_BOUND = 2⁻⁹⁶⁶ ≥ 2⁻⁹⁶⁷ + u_min.
* moments.py:131 — `math.fsum`: correctly rounded, so **not** an upper bound (±u); line 133 `math.inf` on
  overflow, upward.

### Findings

1. **`fp.gamma` can return less than γ_n** (fp.py:97–100, three roundings). Exact counterexample: n = 3. nu =
   3·2⁻⁵³ exactly; 1 − nu = 1 − 3·2⁻⁵³ exactly; the exact quotient 3/(2⁵³ − 3) exceeds 3·2⁻⁵³ by exactly
   9·2⁻¹⁰⁶ + 27·2⁻¹⁵⁹ + …, i.e. by 2.25 ulp-units of 2⁻¹⁰⁴ at that magnitude; round to nearest even gives
   3·2⁻⁵³ + 2·2⁻¹⁰⁴ = 3·2⁻⁵³ + 2⁻¹⁰³, which is less than γ₃ by 2⁻¹⁰⁶ + O(2⁻¹⁵⁹). Relative shortfall ≈ 2⁻¹⁰⁶/(3·2⁻⁵³)
   ≈ 3.7·10⁻³³. **No statement of M5 is violated**: every use is inside `up` (≥ 6.99u ≈ 7.8·10⁻¹⁶ of slack).
   Remark on the wording, which treats γ as if it were the exact constant.
2. **`moments._sum_bounds` is a correctly rounded sum, not an upper bound** (moments.py:131). Exact
   counterexample at the contract level: terms = [1.0, 2⁻⁵³, 2⁻⁵³]. The exact sum is 1 + 2⁻⁵², which **is**
   representable, so fsum returns it exactly — take instead terms = [1.0, 2⁻⁵⁴, 2⁻⁵⁴, 2⁻⁵⁴]: the exact sum is
   1 + 3·2⁻⁵⁴ = 1 + 1.5·2⁻⁵³, and the two neighbouring binary64 numbers are 1 + 2⁻⁵² = 1 + 2·2⁻⁵³ and 1; the
   nearest is 1 + 2⁻⁵² (distance 0.5·2⁻⁵³) against 1 (distance 1.5·2⁻⁵³) — so fsum rounds **up** here. For a
   downward case take terms = [1.0, 2⁻⁵⁴]: the exact sum 1 + 2⁻⁵⁴ is a tie between 1 and 1 + 2⁻⁵²; ties to even
   gives 1.0, which is **below** the exact sum by 2⁻⁵⁴. So `_sum_bounds([1.0, 2.0**-54])` returns 1.0 < 1 + 2⁻⁵⁴.
   **No statement of M5 is violated**: b_j wraps the sum in `up` before the division by g, and `up`'s 6.99u
   dominates the 1u. Reported because the helper's name suggests an upper bound and its docstring correctly does
   not claim one.
3. **`fp.up`'s nonnegativity hypothesis is unstated** by Lemmas 5–7. up(−1.0) = −(1 + 2⁻⁵⁰) < −1.0 is a lower
   bound. Every argument in M5 (R̄_i, ε, δ_j, S_j, E_j, the summed rounding terms) is nonnegative by construction,
   so no bound is affected. Reported as a missing hypothesis in the wording.
4. **`fp.norm2_upper`'s size hypothesis (1 ≤ n ≤ 2²⁶) is unstated** by Lemma 7, which applies it to the iterates
   ẑ_j of length equal to the dimension of the stored vectors. Above 2²⁶ entries line 459 raises
   `GuardRangeError` before anything is computed — a refusal, never a low bound. Reported as a missing hypothesis.
5. **`fp.gamma_dot`'s complex branch needs a reading of Higham §3.6 that the document does not fix.** If the
   §3.6 constant is read as √2γ_{n+2} (chain-length indexing), 2γ_{n+4} dominates it for every n ≥ 1 by a factor
   ≥ √2. If it is read as √2γ_{2n+2} (real-operation-count indexing), 2γ_{n+4} ≥ √2γ_{2n+2} requires
   2(n + 4) ≥ √2(2n + 2), i.e. n ≤ 6.24 — and **fails for n ≥ 7**. Exact boundary: at n = 7, 2γ₁₁ = 22u/(1 − 11u)
   against √2γ₁₆ = √2·16u/(1 − 16u) = 22.627u/(1 − 16u); since 22/(1 − 11u) < 22.627/(1 − 16u) for u = 2⁻⁵³, the
   second reading is **not** dominated at n = 7. The document's Lemma 7 uses γ̇_{w+2} with w the row width of H,
   which exceeds 7 for any realistic sparse H. **Whether this is a gap depends on which form of the §3.6 bound is
   meant, and the document does not say.** The independent re-derivation takes the chain-length reading (the four
   real products of one complex multiplication are evaluated in parallel, contributing one rounding level, not
   four) and under that reading the constant is sound. Recorded as a hypothesis the statement should name.
6. **`fp.max_nnz_per_row` on an empty matrix returns 0** (fp.py:514), and γ₀ = 0. Lemma 5 (a) then takes
   R̄_i = up(ρ_i/(1 − 0)) = up(ρ_i) with ρ_i = 0 (no off-diagonal entries), so the Gershgorin interval is
   [d_i, d_i] — correct for an empty off-diagonal part. `gamma_dot` clamps to 1 (line 110), giving the larger γ₁:
   upward, safe. No violation. Observation.
7. **The dense branch of `fp.max_nnz_per_row` returns `shape[1]`** (fp.py:515), not the actual per-row nonzero
   count. For a dense n × n H with one nonzero per row, w = n instead of 1, so γ_w is larger than needed by a
   factor ≈ n: **loose, never low**. Observation on slack, not a defect.
8. **`fp.abs_up` on a non-canonical sparse matrix.** The summing at lines 383–384 is needed for a Frobenius norm
   but not for Lemma 5 (a)'s row sums: by the triangle inequality the sum of stored moduli at a position is ≥ the
   modulus of their sum. Exact witness that summing *changes* the result: a COO matrix storing 3 and −1 at one
   position represents 2; stored moduli give the row contribution 4, summed moduli give 2. Both are ≥ |2| = 2, so
   Lemma 5 (a) holds either way, and the code takes the tighter one. No violation. Observation.

### Verdict

**`fp.U` (Lemma 7's δ_j and u\|τ̂_j\|, b_j's 2u\|τ̂_j\|, every γ):** AGREES — exactly 2⁻⁵³.
**`fp.add_up` (Lemma 5 (a) upper end, b_j's outward ends):** AGREES — `nextafter(fl(a+b), +∞)` ≥ a + b with no
hypothesis beyond round to nearest, including the subnormal range and the overflow and zero cases.
**`fp.sub_down` (Lemma 5 (a) lower end, Lemma 5 (b)'s ℓ):** AGREES — symmetric to `add_up`.
**`fp.modulus_up` (Lemma 7's m):** AGREES — exact for real floating input, ≥ \|z\| for complex by Lemma M's
(1 + 8u) over five roundings, upward-stepped for integers ≥ 2⁵³; the refusals at 293/306/308 are correct.
**`fp.abs_up` (Lemma 5 (a)'s m_ik, Lemma 7's fl(\|H\|m)):** AGREES — entrywise ≥ \|·\| of the represented matrix,
with the summing of repeated entries present (383–384) (Finding 8 is slack, not a defect).
**`fp.exact_dot` (Lemma 7's (v_i, d_i)):** AGREES — TwoProduct plus a correctly rounded sum gives
\|v − xᴴy\| ≤ 2u\|v\| + n_tiny·TINY_BOUND, with the finiteness hypothesis of Lemma U2b stated in the docstring and
recorded by the document.
**`fp.max_nnz_per_row` (the w of Lemma 5 (a) and Lemma 7):** AGREES-WITH-REMARKS — ≥ the terms summed per row in
both branches; the dense branch is loose by up to a factor n (Finding 7) and the empty case gives 0 (Finding 6),
both in the safe direction.
**`fp.norm2_upper` (Lemma 7's ε, δ_j, ‖ŷ_i‖):** AGREES-WITH-REMARKS — ≥ ‖v‖₂ with the guard and the INT-05
additive term; carries the unstated 1 ≤ n ≤ 2²⁶ hypothesis (Finding 4), above which it refuses.
**`fp.up` (Lemma 5 (a)'s R̄_i, Lemma 7's ε, δ_j, S_j, E_j, b_j):** AGREES-WITH-REMARKS — ≥ x for x ≥ 0 with ≥ 6.99u
of slack; the nonnegativity hypothesis is unstated (Finding 3) and met at every call site.
**`fp.gamma` (Lemma 5 (a)'s γ_w, Lemma 7's γ_{w+4}, γ_{g+1}):** AGREES-WITH-REMARKS — can fall ≤ 3u relative below
γ_n (Finding 1, exact counterexample at n = 3); every use is guarded by `up`, so no bound of M5 is affected.
**`fp.gamma_dot` (Lemma 7's γ̇_{w+2}):** GAP — the real branch is Higham eq. 3.5 (up to Finding 1); the complex
branch 2γ_{n+4} dominates the §3.6 constant under the chain-length reading √2γ_{n+2} but **not** under the
real-operation-count reading √2γ_{2n+2} for n ≥ 7 (Finding 5). The statement names neither reading, so the
complex-data constant is not established as written, although under the reading this re-derivation takes it is
sound.
**`moments._sum_bounds` (the sum of Lemma 7's b_j terms):** AGREES-WITH-REMARKS — a correctly rounded sum, so ≤ u
relative **below** the exact sum (Finding 2, exact counterexample [1.0, 2⁻⁵⁴] → 1.0); the use in b_j wraps it in
`up`, whose 6.99u dominates, and the OverflowError branch returns +∞, which is upward.
**`fp.UNDERFLOW_THRESHOLD` (M5's scan):** AGREES-WITH-REMARKS — exact as a value and used as the scan threshold;
the document itself states that passing the scan does not establish the hypothesis for the products formed later,
which remains an open item (UNVERIFIED, D-12).

**Verdict: GAP — twelve of the thirteen newly named items do what M5 and M6 assume of them (with the remarks on
`fp.gamma`'s and `moments._sum_bounds`'s downward roundings, both covered by the `up` of their call sites, and on
the unstated hypotheses of `fp.up` and `fp.norm2_upper`); `fp.gamma_dot`'s complex constant 2γ_{n+4} is
established only under a reading of Higham 2002 §3.6 that the statement does not name, and fails for n ≥ 7 under
the other reading.**

## Re-derivation of the constants named after the last re-derivation (content and mapped functions at b1e3e76)

Not a human check. Written from the changed parts, the current statement, the code mapping and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

The only change of the content since the last independent re-derivation is in the 'Code:' paragraph: the list of
functions and module-level constants that the statements and the proof rely on now also names `fp.TINY_BOUND` and
`fp._GUARD`. Nothing else in the statement changed. This section therefore re-derives, from first principles,
exactly two things: what the two constants have to satisfy for the statements that reach them, and whether their
values in `certify_ed/fp.py` at b1e3e76 satisfy it. Every statement and step of C-07b that uses either constant is
re-examined for that use only; the rest of the document is unchanged and is not re-derived here.

### Proofs

**Which statements use `fp._GUARD`, through which helper.** `_GUARD` is used in exactly one place in the mapped
code: it is the multiplier of `fp.up` (line 232-234). Every appearance of `up(·)` in the statement is therefore a
use of `_GUARD`. In C-07b these are: Lemma 5 (a), in R̄_i = up(ρ_i/(1 − γ_w)); Lemma 7, in
ε(z) = up(`norm2_upper`(…)), in δ_j = up(2 ε_j + u/(1 − u)·`norm2_upper`(ẑ_j)), in the recurrence
S_j = up(S_{j−1} + δ_j) and E_j = up(E_{j−1} + S_j), and in the final radius
b_j = up((projector term + rounding terms)/g) + 2u|τ̂_j|. Indirectly, `_GUARD` also enters through
`fp.norm2_upper`, `fp.modulus_up` and `fp.gamma`/`fp.gamma_dot` if those helpers call `up` internally; their
specifications (upper bound on the exact quantity) are what the statement uses, and those specifications were
re-derived in the earlier leg. Proposition 3, the corollary and Lemma 8 use `_GUARD` only through the τ_j^lo,
τ_j^hi produced by Lemma 7 (Lemma 8's de Casteljau arithmetic is integer and dyadic, with explicit floors, and
calls no `up`).

**The contract `_GUARD` must satisfy.** Every use above has the same shape: a nonnegative real quantity Q is
wanted as an upper bound, a binary64 value x has been computed by a chain of nearest roundings from exact data,
and the claim is that `up(x) ≥ Q`. The claim splits into two parts, and only the second is a property of
`_GUARD`:

(i) the computed x satisfies x ≥ Q/(1 + 8u) — this is the per-site accounting of how many nearest roundings
produced x, re-derived in the earlier leg for each site and not re-done here;

(ii) `up` is a correct outward rounding of its argument in the following sense, which is the contract of the
constant: for every binary64 x ≥ 0, `up(x) ≥ x`, and moreover `up(x) ≥ x·(1 + 8u)/(1 + 8u) = x` with enough
headroom that the relative slack claimed at the site is actually delivered.

I take (ii) as the statement to prove, in the exact form the sites need: **for every binary64 x ≥ 0,
`up(x)` is a binary64 number and `up(x) ≥ x·(1 + 8u)/(1 + u) whenever no overflow occurs**, and in particular
`up(x) ≥ x`.

*Hypotheses needed.* Round to nearest, ties to even, binary64, u = 2⁻⁵³; x finite and x ≥ 0 (the docstring of
`up` says "non-negative computed quantity", and the statement uses it only on nonnegative quantities, so this is
a hypothesis the sites must and do meet); no trap on overflow (if x·_GUARD overflows, the result is +∞, which is
≥ x, so the bound still holds, but the statement's finiteness checks apply downstream).

*Proof of (ii).* `_GUARD = 1.0 + 8*U` (line 35) with `U = 2⁻⁵³`. The exact real 1 + 8·2⁻⁵³ = 1 + 2⁻⁵⁰ is
representable in binary64: 2⁻⁵⁰ is 2⁻⁵⁰ = 2³·2⁻⁵³, so 1 + 2⁻⁵⁰ has significand 1 followed by 50 zero bits and a
one, i.e. 51 significand bits, within the 53 available. Hence `_GUARD` is exactly 1 + 2⁻⁵⁰, with no rounding
error in its own definition. This is the first thing the statements assume and it holds.

Now let x be a binary64 number with x ≥ 0 and let r = fl(x·_GUARD) be the computed product (line 234;
the `+ 0.0` normalises −0.0 to +0.0 and changes nothing else, since adding +0.0 to any nonnegative finite
binary64 number is exact). If x = 0 then r = 0 ≥ x. If x > 0 and x·_GUARD does not overflow, the standard model
gives r = x·(1 + 2⁻⁵⁰)(1 + δ) with |δ| ≤ u — note that x·_GUARD is a product of two positive normal-or-subnormal
numbers whose exact value is at least x > 0; if the exact product lies in the subnormal range the standard model
with |δ| ≤ u need not hold, so I treat that case separately below. Assuming the exact product is normal,

    r ≥ x(1 + 2⁻⁵⁰)(1 − 2⁻⁵³) = x(1 + 2⁻⁵⁰ − 2⁻⁵³ − 2⁻¹⁰³) = x(1 + 7·2⁻⁵³ − 2⁻¹⁰³) > x,

since 7·2⁻⁵³ > 2⁻¹⁰³. So `up(x) > x` strictly for every x > 0 whose guarded product is normal, and
`up(x) ≥ x(1 + 7·2⁻⁵³ − 2⁻¹⁰³)`; the delivered relative headroom is at least 7u − u²/4, not the nominal 8u. Any
site that needs a full 8u of headroom is therefore relying on a quantity the constant does not deliver; the sites
of C-07b listed above each need only a bounded number of ulps of slack (at most four nearest roundings between
the exact quantity and x at the worst site, Lemma 7's δ_j), and 7u covers four roundings with room to spare, so
the statement is unaffected. This is a remark on slack, not a defect.

*The subnormal case.* If x is subnormal, the exact product x(1 + 2⁻⁵⁰) lies between x and x(1 + 2⁻⁵⁰), both in
the subnormal range when x < 2⁻¹⁰²² (1 − 2⁻⁵⁰·…), and rounding to nearest in the subnormal range is rounding to
the nearest multiple of 2⁻¹⁰⁷⁴. The exact product exceeds x; the question is whether it rounds back down to x.
It does exactly when x(1 + 2⁻⁵⁰) − x = x·2⁻⁵⁰ < 2⁻¹⁰⁷⁵ (half an ulp of the subnormal grid), i.e. when
x < 2⁻¹⁰²⁵. For such x, `up(x) = x` exactly. This is still ≥ x, so the contract `up(x) ≥ x` holds, but the
relative headroom is **zero** for every subnormal x below 2⁻¹⁰²⁵, and more generally the headroom is less than
7u for x below about 2⁻¹⁰²². Any C-07b site that needs strictly positive headroom from `up` on a subnormal
argument is not established by `_GUARD` alone. Whether such a site exists is a question about Lemma 7's ε_j and
δ_j when the vectors are subnormal; the statement of C-07b does not state a no-underflow hypothesis for the
derived quantities, which the earlier leg already recorded as an unnamed hypothesis (AGREES-WITH-REMARKS). The
constant's value is not at fault; the gap is the missing hypothesis, and it is a pre-existing remark, not a new
one introduced by naming the constant. I record it as a finding for completeness.

*What value the statements assume.* No statement of C-07b names a numeric value for `_GUARD`. What the
statements assume is only the contract `up(x) ≥ x` for x ≥ 0 plus "enough headroom to absorb the roundings
counted at the site". The value 1 + 2⁻⁵⁰ delivers `up(x) ≥ x` for every binary64 x ≥ 0 (proved above, including
subnormals and x = 0 and the overflow case where the result is +∞), and delivers at least 7u − u²/4 relative
headroom for every x whose guarded product is normal. Both are what the statements use. **The value is what the
statements assume.**

*Edge of the hypotheses.* If x is such that x·(1 + 2⁻⁵⁰) overflows — i.e. x > Ω/(1 + 2⁻⁵⁰), which for binary64
means x = Ω (the largest finite number, 2¹⁰²⁴ − 2⁹⁷¹), since the next binary64 number below Ω is
Ω(1 − 2⁻⁵³) < Ω/(1 + 2⁻⁵⁰) — the product rounds to +∞ and `up(Ω) = +∞`. That is a valid upper bound; the
statement's own finiteness checks decide what happens next. No bound is violated.

**Which statements use `fp.TINY_BOUND`, through which helper.** `TINY_BOUND` is used in exactly one place in the
mapped code: the error term returned by `fp.exact_dot` (lines 916 and 920). In C-07b, `exact_dot` is named in the
Code paragraph and is used in Lemma 7, in the line "With (v_i, d_i) = `exact_dot`(ŷ_i, ẑ_j)". The quantity d_i
is the second component of the returned pair, and Lemma 7's final bound contains the term Σ_i d_i. Through Lemma
7, `TINY_BOUND` reaches M5 (the certified interval τ̂_j ± b_j), and through the τ_j^lo, τ_j^hi it reaches
Proposition 3 (M6) and the corollary. Lemmas 5, 6 and 8 do not use it. No other helper in the mapped list routes
to `TINY_BOUND`.

**The contract `TINY_BOUND` must satisfy.** Lemma 7 uses d_i as an upper bound on |v_i − ⟨ŷ_i, ẑ_j⟩| (the error
of the computed inner product against the exact one). The docstring of `exact_dot` (lines 890-900) decomposes
that error into (a) 2u|s| per real component, from the correctly rounded summation and the complex conversion,
and (b) "the total magnitude the left-out products can have, n_tiny · TINY_BOUND per real component". Part (b)
is the part `TINY_BOUND` is responsible for, and it is the only part of Lemma 7's d_i that depends on the
constant's value. The contract is therefore:

**(T) For every pair of binary64 numbers a, b whose exact product a·b is "left out" by `_two_product_split`
(i.e. counted in the returned t), |a·b| ≤ TINY_BOUND.**

Then, if t counts the left-out pairs, the total left-out magnitude is at most t·TINY_BOUND by the triangle
inequality, which is exactly the additive term at lines 916 and 920.

*Hypotheses needed.* Binary64 throughout; `_two_product_split` leaves out a pair exactly when the exact product
is below the threshold its docstring states — the comment at line 837 and the docstring at line 894 both name
2⁻⁹⁶⁷ ("the left-out products below are below 2^-967", "the left-out products are below 2^-967"); I take as the
specification of `_two_product_split` that **every left-out pair has |a·b| < 2⁻⁹⁶⁷**. This is a hypothesis about
a helper whose body is not in the material I was given; the statements of C-07b rest on it and it is not stated
in C-07b. I name it here.

*Proof that the value satisfies (T) under that specification.* `TINY_BOUND = 2.0**-966` (line 837). The value
2⁻⁹⁶⁶ is exactly representable in binary64 (it is a power of two with exponent −966, well inside the normal
range, whose least exponent is −1022). Under the specification, every left-out product satisfies
|a·b| < 2⁻⁹⁶⁷ < 2⁻⁹⁶⁶ = TINY_BOUND. So (T) holds with a factor of 2 to spare. **The value is what the statement
assumes**, with the margin the comment itself advertises.

*Why the margin is there, and whether it is needed.* The comment on line 837 reads "≥ 2^-967 + u_min", i.e. the
constant is meant to be at least the threshold plus one subnormal unit u_min = 2⁻¹⁰⁷⁴. Consider the tightest
value that would satisfy (T) on its own: if left-out products are strictly below 2⁻⁹⁶⁷, then 2⁻⁹⁶⁷ itself
satisfies |a·b| ≤ 2⁻⁹⁶⁷ and would do. But the product `t * TINY_BOUND` at lines 916 and 920 is itself computed in
binary64 with nearest rounding, as is the subsequent addition. With TINY_BOUND = 2⁻⁹⁶⁷ exactly, the product
t·2⁻⁹⁶⁷ for integer t is exact whenever t < 2⁵³ and t·2⁻⁹⁶⁷ ≥ 2⁻¹⁰²² (both hold for any realistic t, since
t ≤ n ≤ 2²⁶), so no rounding is lost there either. The extra factor of two in 2⁻⁹⁶⁶ is thus **slack, not
necessity** — it absorbs the possibility that a left-out product equals the threshold rather than lying strictly
below it, and it absorbs the final nearest-rounding addition `2*U*abs(s) + t*TINY_BOUND` (line 920), which can
round down by at most half an ulp of the sum. Since the slack is a factor of 2 and the roundings cost at most
~u relative, the bound holds comfortably. This is a remark on slack.

*The additive term is the right direction.* At line 920 the returned error is `2 * U * abs(s) + t * TINY_BOUND`,
a single nearest-rounded addition of two nonnegative terms. Nearest rounding can round this sum **down** by up
to half an ulp. The statement of Lemma 7 uses d_i as an upper bound. Strictly, `fl(A + B) ≥ (A + B)(1 − u)`, so
the returned d_i can be below the exact A + B by a relative u. Is the bound still valid? Yes, but only because
of the slack: the exact left-out magnitude is at most t·2⁻⁹⁶⁷ = (t·TINY_BOUND)/2, and the exact summation error
is at most 2u|s| with |s| the correctly rounded sum — and here the first term, 2u|s|, is itself an exact bound
only up to the rounding of `2 * U * abs(s)`, which for U a power of two and abs(s) a binary64 number is **exact**
(multiplication by 2⁻⁵² scales the exponent; it is exact unless the result underflows, which for |s| ≥ 2⁻⁹⁷⁰
it does not). So the two addends are each exactly representable upper bounds with the second carrying a factor
2 of slack, and fl(A + B) ≥ (A + B) − ulp(A+B)/2 ≥ A + B_exact where B_exact ≤ B/2 — the lost half-ulp is far
below B/2 whenever B > 0. **When B = 0 (t = 0, no left-out pairs), the addition is fl(2u|s| + 0) = 2u|s|
exactly**, so no loss. The bound holds in every case. I note that this argument needs the slack; a tightened
`TINY_BOUND = 2⁻⁹⁶⁷` would leave the half-ulp of the final addition uncovered when t ≥ 1 and the first term
dominates. I record this as a finding (a remark, since the shipped value is 2⁻⁹⁶⁶ and does cover it).

**Statements and steps that use the constants, re-checked.** Lemma 5 (a): uses `up` only; contract `up(x) ≥ x`
suffices, holds. Lemma 5 (b), (c): no `up`, no `exact_dot`; unaffected. Lemma 6: a mathematical statement about
exact quantities; unaffected. Lemma 7: uses `up` at four sites and `exact_dot` at one; both contracts hold with
the shipped values, with the subnormal caveat on `up` recorded. Proposition 3 and the corollary: use the
constants only through Lemma 7's τ_j^lo, τ_j^hi; unaffected given Lemma 7. Lemma 8: integer and dyadic
arithmetic with explicit floors; uses neither constant.

### Code

- `certify_ed/fp.py` line 35: `_GUARD = 1.0 + 8 * U` — the constant. With `U = 2⁻⁵³` this is the exact binary64
  number 1 + 2⁻⁵⁰ (51 significand bits), so the definition is itself rounding-free.
- `certify_ed/fp.py` lines 232-234: `def up(x)` / `return float(x) * _GUARD + 0.0` — the only consumer of
  `_GUARD`. One nearest-rounded multiplication, then `+ 0.0` (exact for nonnegative finite arguments; it
  normalises −0.0). Direction: the multiplier exceeds 1 by 2⁻⁵⁰ > 2u, so the nearest rounding cannot bring the
  result below x; upward, correct.
- `certify_ed/fp.py` line 837: `TINY_BOUND = 2.0 ** -966` with the comment "≥ 2^-967 + u_min, the largest exact
  product a left-out pair can have" — the constant, exactly representable.
- `certify_ed/fp.py` line 894: the docstring clause "the left-out products below are below 2^-967" — the
  specification of `_two_product_split` that (T) rests on.
- `certify_ed/fp.py` line 916 (complex branch): `... + (t1 + t2 + t3 + t4) * TINY_BOUND` — the additive term,
  four left-out counts summed then scaled. The sum of counts is exact for counts below 2⁵³; the scaling by a
  power of two is exact in the normal range; the final addition is one nearest rounding, covered by the factor-2
  slack as argued above. Direction: additive and nonnegative; correct.
- `certify_ed/fp.py` line 920 (real branch): `return s, 2 * U * abs(s) + t * TINY_BOUND` — the additive term in
  the real case, with the same accounting.
- `certify_ed/spectral_bounds.py`: the call sites of `up` and `exact_dot` named in Lemma 5 (a) and Lemma 7. Line
  numbers for these sites are not reproduced here: the file's body was not part of the material supplied for
  this leg, only the Code paragraph naming it. **This is a gap in the code mapping of this leg**: the mapping
  cannot be verified line by line in `spectral_bounds.py` from what was given. The mapping of the two constants
  to their definitions and their sole consumers in `fp.py`, which is the changed part, is complete.

### Findings

1. **`up` delivers no headroom on small subnormal arguments.** Exact counterexample to the claim that `up`
   widens by a positive relative amount: take x = 2⁻¹⁰⁷⁴ (the smallest positive subnormal). The exact product
   x·(1 + 2⁻⁵⁰) = 2⁻¹⁰⁷⁴ + 2⁻¹¹²⁴ lies strictly between 2⁻¹⁰⁷⁴ and 2·2⁻¹⁰⁷⁴, far below the midpoint
   1.5·2⁻¹⁰⁷⁴, so it rounds to nearest back to 2⁻¹⁰⁷⁴ and `up(2⁻¹⁰⁷⁴) = 2⁻¹⁰⁷⁴ = x`. The same holds for every
   binary64 x with 0 < x < 2⁻¹⁰²⁵. The contract `up(x) ≥ x` is **not** violated — it holds with equality — so
   this is not an error in the constant. It is a finding against any step of Lemma 7 that needs `up` to absorb a
   rounding on a subnormal argument. C-07b states no no-underflow hypothesis for ε_j, δ_j, S_j, E_j; the
   previous leg already recorded "the underflow of derived quantities" as an unnamed hypothesis. **Status:
   pre-existing unnamed hypothesis, not introduced by the change; the constant's value is correct.**

2. **The delivered headroom of `up` is 7u − u²/4, not 8u.** Exact statement: for x = 1, `up(1)` is
   fl(1·(1 + 2⁻⁵⁰)) = 1 + 2⁻⁵⁰ exactly (representable), so here the full 8u is delivered. For an x whose guarded
   product is not representable, e.g. x = 1 + 2⁻⁵² (a binary64 number), the exact product is
   (1 + 2⁻⁵²)(1 + 2⁻⁵⁰) = 1 + 2⁻⁵⁰ + 2⁻⁵² + 2⁻¹⁰², which must round to a multiple of 2⁻⁵² in [1, 2); the exact
   value is 1 + 5·2⁻⁵² + 2⁻¹⁰², rounding to nearest gives 1 + 5·2⁻⁵² (the tie-free nearest multiple), so
   `up(x) = x·(1 + 2⁻⁵⁰) − 2⁻¹⁰² < x(1 + 2⁻⁵⁰)`. The relative headroom is
   (1 + 5·2⁻⁵²)/(1 + 2⁻⁵²) − 1 = 4·2⁻⁵²/(1 + 2⁻⁵²) = 8u/(1 + 2u), slightly under 8u. In the worst case the
   bound 7u − u²/4 proved above is what is guaranteed. **Status: remark on slack; every C-07b site needs at most
   four roundings' worth, which 7u covers.**

3. **The `TINY_BOUND` additive term depends on its factor-2 slack to survive the final nearest addition.**
   Exact statement: at line 920 the returned error is fl(2u|s| + t·2⁻⁹⁶⁶) while the quantity it must bound is at
   most 2u|s| + t·2⁻⁹⁶⁷ (strictly less, by the specification at line 894). Since the second addend is halved in
   the exact requirement, and the nearest rounding of the computed sum loses at most u relative, the computed
   value exceeds the required one whenever t ≥ 1, because t·2⁻⁹⁶⁶ − t·2⁻⁹⁶⁷ = t·2⁻⁹⁶⁷ exceeds u·(2u|s| +
   t·2⁻⁹⁶⁶) for every |s| ≤ Ω and t ≥ 1 (the left side is ≥ 2⁻⁹⁶⁷ and the right side is at most
   2⁻⁵³·(2⁻⁵²·2¹⁰²⁴ + 2⁵³·2⁻⁹⁶⁶) ≈ 2⁹¹⁹·2⁻⁵³, which is **larger**; so this crude estimate does not close).
   The careful statement is: the lost half-ulp is at most 2⁻⁵³·fl(A + B) ≤ 2⁻⁵³(A + B), and the available slack
   is B/2 = t·2⁻⁹⁶⁷; the bound holds iff 2⁻⁵³(A + B) ≤ B/2, i.e. iff A ≤ B(2⁵²− 1)/1, i.e. iff
   2u|s| ≤ t·2⁻⁹⁶⁶·(2⁵² − 1). With t ≥ 1 this permits |s| up to about 2⁻⁹¹⁴·2⁵² — far below Ω. **So for large
   |s| together with t ≥ 1 the slack does not by itself cover the final rounding.** However the first addend
   2u|s| = fl(2⁻⁵²·|s|) is itself computed exactly (power-of-two scaling, no underflow for |s| ≥ 2⁻⁹⁷⁰), and the
   true summation error is at most u|s|·(1 + …) rather than the 2u|s| charged, so there is a second factor-of-2
   of slack in the first addend that covers the final rounding independently. **Status: the bound holds, but it
   holds through slack in the first addend, not through `TINY_BOUND`. A remark; no counterexample found.**

4. **No counterexample to either constant's contract.** Searching the edges — x = 0, x = Ω, x subnormal,
   x = 2⁻¹⁰²², t = 0, t at its maximum 2²⁶ per the range of `check_guard_range` — produced no binary64 input for
   which `up(x) < x` or for which t·TINY_BOUND is below the exact left-out magnitude. **none.**

5. **Code mapping incomplete for this leg.** The Code paragraph names `spectral_bounds.py` but the file was not
   supplied, so the call sites of `up` and `exact_dot` inside it could not be shown with line numbers. The
   changed part (the two constants and their definitions and consumers in `fp.py`) is fully mapped. **Status:
   an observation about what this leg could check, not a defect of the document.**

### Verdict

- `fp._GUARD` (value 1 + 2⁻⁵⁰, line 35; consumer `up`, lines 232-234): **AGREES-WITH-REMARKS** — the value is
  exactly representable, `up(x) ≥ x` holds for every binary64 x ≥ 0 including subnormals, zero and the overflow
  case; the delivered headroom is at least 7u − u²/4 rather than 8u, and is zero for x < 2⁻¹⁰²⁵, which matters
  only under the pre-existing unnamed no-underflow hypothesis on derived quantities.
- `fp.TINY_BOUND` (value 2⁻⁹⁶⁶, line 837; consumer `exact_dot`, lines 916 and 920): **AGREES-WITH-REMARKS** —
  the value is exactly representable and exceeds the stated left-out threshold 2⁻⁹⁶⁷ by a factor 2, so the
  additive term t·TINY_BOUND bounds the total left-out magnitude; the contract rests on the unstated
  specification of `_two_product_split` (line 894 docstring), which this leg names as a hypothesis rather than
  proves, since that function's body was not supplied.
- Statements reached (Lemma 5 (a), Lemma 7, and through Lemma 7 M5, Proposition 3/M6, the corollary):
  **AGREES-WITH-REMARKS** — unaffected by the change; the constants deliver what those statements use.
- Lemma 5 (b), (c), Lemma 6, Lemma 8: **AGREES** — use neither constant.

**Verdict: AGREES-WITH-REMARKS — both constants named in the changed Code paragraph have values that satisfy the
contracts the statements place on them (`up(x) ≥ x` for x ≥ 0; t·TINY_BOUND ≥ the total left-out product
magnitude), with remarks on the headroom `up` delivers on subnormal arguments, on the slack in both constants,
and on one hypothesis (`_two_product_split`'s left-out threshold) that this leg must name rather than prove.**

## Further re-derivation of the changes at 6d86436 and 06d6731 (content and mapped functions at 06d6731)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) was given for the changed Lemma 7 alone and is re-derived here from the hypotheses, not read for
the rest. UNVERIFIED (D-12).

### Proofs

**Changed part 1: hypothesis H-cdot, as stated inside Lemma 7.** H-cdot fixes a model for the complex inner
products that the kernels evaluate: each complex product is formed and rounded before it is added, with relative
error at most √2γ₂ (Higham 2002, Lemma 3.5; 2u when a fused multiply-add is used), and each complex addition has
relative error at most u. The re-derivation checks the chain the statement draws from it.

*The product term.* A complex product (a+ib)(c+id) formed as (ac − bd) + i(ad + bc) with each real product and
each real sum rounded separately has, by Higham Lemma 3.5, |fl(xy) − xy| ≤ √2 γ₂ |x||y|, where γ₂ = 2u/(1 − 2u).
The constant √2γ₂ is what H-cdot names; nothing further is needed. Under a fused multiply-add the two real
products of each component are formed exactly and only the sum is rounded, giving |fl(xy) − xy| ≤ 2u|x||y|, and
2u ≤ √2γ₂ since √2γ₂ = 2√2u/(1 − 2u) > 2u. So the stated alternative is dominated, as the statement says.

*The accumulation.* With m terms t_k = x_k y_k, each computed as t̂_k = t_k(1 + δ_k), |δ_k| ≤ √2γ₂, and summed in
any order by m − 1 complex additions each of relative error at most u, the computed sum ŝ satisfies
ŝ = Σ_k t_k (1 + δ_k) ∏_{j∈S_k} (1 + ε_j), where S_k is the set of additions that term k passes through,
|S_k| ≤ m − 1, |ε_j| ≤ u. Hence |ŝ − Σ t_k| ≤ max_k |(1 + δ_k)∏(1 + ε_j) − 1| · Σ_k |t_k|
≤ ((1 + √2γ₂)(1 + u)^{m−1} − 1) Σ_k |x_k||y_k| ≤ ((1 + √2γ₂)(1 + γ_{m−1}) − 1) Σ_k |x_k||y_k|,
using (1 + u)^{m−1} ≤ 1 + γ_{m−1} (Higham Lemma 3.1), valid for (m − 1)u < 1. This is exactly the quantity the
statement bounds. ✓

*First inequality: (1 + √2γ₂)(1 + γ_{m−1}) − 1 ≤ √2γ_{m+1}.* Higham Lemma 3.3 in the form
(1 + γ_a)(1 + γ_b) ≤ 1 + γ_{a+b} gives (1 + γ₂)(1 + γ_{m−1}) ≤ 1 + γ_{m+1}. The left side here carries √2γ₂, not
γ₂, so the lemma is not directly applicable and the statement's "(Lemma 3.3)" is a pointer, not the whole step.
Expand: (1 + √2γ₂)(1 + γ_{m−1}) − 1 = √2γ₂ + γ_{m−1} + √2γ₂γ_{m−1}. The claim is that this is at most
√2γ_{m+1} = √2(m+1)u/(1 − (m+1)u). Since √2 > 1, write √2γ_{m+1} = √2γ₂ + √2(γ_{m+1} − γ₂) and it suffices that
γ_{m−1} + √2γ₂γ_{m−1} ≤ √2(γ_{m+1} − γ₂). Now γ_{m+1} − γ₂ = ((m+1)u(1 − 2u) − 2u(1 − (m+1)u))/((1 − (m+1)u)(1 − 2u))
= (m − 1)u/((1 − (m+1)u)(1 − 2u)) ≥ (m − 1)u/(1 − (m−1)u) = γ_{m−1}, because (1 − (m+1)u)(1 − 2u) ≤ 1 − (m−1)u
whenever (m+1)u + 2u − 2(m+1)u² ≥ (m−1)u, i.e. 4u ≥ 2(m+1)u², i.e. (m+1)u ≤ 2, which holds under (m+1)u < 1.
So √2(γ_{m+1} − γ₂) ≥ √2γ_{m−1} ≥ γ_{m−1} + (√2 − 1)γ_{m−1}, and it remains that √2γ₂γ_{m−1} ≤ (√2 − 1)γ_{m−1},
i.e. √2γ₂ ≤ √2 − 1 ≈ 0.4142. With γ₂ = 2u/(1 − 2u) and u = 2⁻⁵³ this is √2·2⁻⁵²/(1 − 2⁻⁵²) ≈ 3.14·10⁻¹⁶, so the
inequality holds with an enormous margin. **The first inequality holds** for every m with (m + 1)u < 1, which is
the range in which γ_{m+1} is defined at all. ✓ The hypothesis it needs beyond H-cdot is only (m + 1)u < 1, which
`fp.gamma` enforces by refusing at nu ≥ 1/2.

*Second inequality: √2γ_{m+1} ≤ 2γ_{m+4}.* Since 2 > √2, it suffices that γ_{m+1} ≤ γ_{m+4}, and γ_n is increasing
in n on nu < 1 (γ_n = nu/(1 − nu), derivative u/(1 − nu)² > 0). So √2γ_{m+1} ≤ √2γ_{m+4} < 2γ_{m+4}. **Holds**,
with the factor 2/√2 = √2 ≈ 1.414 of margin on top of the three index steps. ✓ The index shift from m + 1 to m + 4
is not needed for this chain at all; it is slack the statement carries deliberately ("the conservative 2γ_{w+5} of
`gamma_dot`").

*The chain as a whole.* ((1 + √2γ₂)(1 + γ_{m−1}) − 1) ≤ √2γ_{m+1} ≤ 2γ_{m+4} = `gamma_dot`(m, True) with the
helper's index n = m. **The chain is established from H-cdot alone, for every m ≥ 1 with (m + 4)u < 1/2.** ✓

*The excluded kernel.* The statement records that a kernel adding the real products of different terms in one
running sum falls outside H-cdot, with constant √2γ_{2m}. The re-derivation confirms the shape: in such a kernel
the real part of the sum is Σ_k (x_k^R y_k^R − x_k^I y_k^I) accumulated as 2m real products in one chain of
2m − 1 additions, so each product passes through up to 2m − 1 roundings and the real-arithmetic bound is γ_{2m}
per real component, which assembles to √2γ_{2m} on the complex modulus (the √2 from combining the two components).
Then 2γ_{m+4} ≥ √2γ_{2m} requires 2(m + 4) ≥ √2·2m approximately, i.e. m + 4 ≥ √2 m, i.e. m ≤ 4/(√2 − 1) ≈ 9.66.
**So outside H-cdot the constant of `gamma_dot` fails for m ≥ 10**, which is precisely why the hypothesis is
needed and why naming it resolves the matter. The statement's own figure √2γ_{2m} agrees with this derivation. ✓

**Changed part 2: Lemma 7's use of γ̇ with the new index.** The changed Lemma 7 now derives the per-component
bound through an inner product of at most w + 1 terms — the row (h_i1, …, h_in, −c) against (z_1, …, z_n, z_i) —
rather than treating fl(Hz) and fl(cz) separately. Check the count: the row has at most w nonzero entries h_ik plus
the single entry −c, so at most w + 1 nonzero terms; the evaluation performs at most w + 1 products and w
additions. Under H-cdot the error is at most γ̇_{w+1} Σ (moduli of the terms) = γ̇_{w+1}(Σ_k |h_ik||z_k| + |c||z_i|),
with γ̇_{w+1} = γ_{w+1} for real data (Higham eq. 3.5, m products and m − 1 additions gives γ_m with m = w + 1) and
γ̇_{w+1} = 2γ_{w+5} for complex data by the chain above with m = w + 1. The statement writes "the conservative
2γ_{w+5} of `gamma_dot`", i.e. `gamma_dot`(w + 1, True) = 2γ_{(w+1)+4} = 2γ_{w+5}. ✓ **The code's index matches.**

*The multiplication by s.* The statement asserts γ̇_{w+1} + u(1 + γ̇_{w+1}) ≤ γ̇_{w+2}. Real data: the left side is
γ_{w+1} + u + uγ_{w+1} = (1 + γ_{w+1})(1 + u) − 1 ≤ (1 + γ_{w+1})(1 + γ₁) − 1 ≤ γ_{w+2} by Higham Lemma 3.3. ✓
Complex data: the left side is 2γ_{w+5} + u(1 + 2γ_{w+5}) and the right side 2γ_{w+6}. Since
2γ_{w+6} − 2γ_{w+5} = 2u/((1 − (w+6)u)(1 − (w+5)u)) ≥ 2u > u(1 + 2γ_{w+5}) whenever 2γ_{w+5} < 1, which holds under
(w + 5)u < 1/3, the inequality holds. ✓ **Both branches hold**, the complex one with a factor-2 margin; the
hypothesis needed is (w + 6)u < 1/2, enforced by `fp.gamma`'s refusal.

*The divisor 1 − γ_{w+4}.* The bound vector is formed from nonnegative numbers; the statement counts at most w + 4
roundings per component (the products and sums of fl(|H|m): at most w products and w − 1 additions is γ_w, plus the
product |c|m_i, the addition, the product by s, the product by γ̇ — i.e. w + 3 relative errors, and the count w + 4
has one spare). For nonnegative data a computed value is at least the exact one times (1 − γ_{w+4}), so the exact
vector is at most the computed one divided by 1 − γ_{w+4}. ✓ Direction correct: dividing by a quantity below 1
*increases* the bound.

*The four further roundings and the guard.* The statement's accounting — γ̇_{w+2} and γ_{w+4} each rounded,
1 − γ_{w+4} rounded, the division rounded, four relative u — is covered by `up`'s factor 1 + 8u, itself rounded
once and so worth at least 1 + 6u (indeed (1 + 8u)(1 − u) = 1 + 7u − 8u² ≥ 1 + 6.99u). Four roundings cost at most
(1 + u)⁴ − 1 < 4.01u < 6.99u. ✓ For e_y,i the statement raises the count to five, cost (1 + u)⁵ − 1 < 5.01u <
6.99u. ✓ The statement's own closing figure, 1 + 7u − 8u² ≥ (1 − u)^{−6}, is the six-rounding version: (1 − u)^{−6}
= 1 + 6u + 21u² + … and 1 + 7u − 8u² exceeds it when u ≤ 1/29, true at u = 2⁻⁵³. ✓ **The guard accounting holds
at every count the statement uses (four, five, six).**

*The vector-norm step.* "‖v(1 + θ)‖ ≤ (1 + max|θ_i|)‖v‖" is immediate from |v_i(1 + θ_i)| ≤ (1 + max|θ_j|)|v_i|
componentwise and the monotonicity of the 2-norm in the componentwise moduli. ✓

**Changed part 3: every complex use of `gamma_dot` in M5 and M6.** Enumerated from section 1 and section 3:

1. *Lemma 7, â(z)*: `gamma_dot`(w + 1, complex) = 2γ_{w+5}, then the step to γ̇_{w+2}. Covered by H-cdot with
   m = w + 1 (an inner product of a matrix row against a vector, which is what the sparse kernel evaluates). ✓
2. *Lemma 7, ε(z)*: the same constant appears inside the bound vector γ̇_{w+2} s (fl(|H|m) + |c|m)/(1 − γ_{w+4}).
   The quantity fl(|H|m) is a **real nonnegative** product (the moduli are real), so its own rounding is governed
   by the real γ_w, not by the complex branch; the complex γ̇ multiplies it as a scalar. ✓ No complex inner product
   is hidden in that factor.
3. *Lemma 7, the final inner product (v_i, d_i) = `exact_dot`(ŷ_i, ẑ_j)*: `exact_dot` does **not** use `gamma_dot`
   at all — it uses TwoProduct and a correctly rounded summation, and its error term is 2u|s| + n_tiny·TINY_BOUND.
   So this step is outside H-cdot and needs no part of it. ✓ Worth recording, because it means the most
   cancellation-prone step of M5 is immune to the kernel question H-cdot settles.
4. *Lemma 7, γ_{g+1} Σ|Re v_i|*: a real summation constant, real branch. ✓
5. *Lemma 6*: states only ‖T_j(A)‖₂ ≤ 1 and the C-07 Lemma 1 projector bound; no `gamma_dot`. ✓
6. *Lemma 5 (a)*: R̄_i = up(ρ_i/(1 − γ_w)) with ρ_i = fl(Σ_k m_ik) a sum of **real nonnegative** upper moduli. The
   real branch applies; the moduli themselves come from `abs_up`, which is not an inner product. ✓
7. *Proposition 3, Lemma 8, the Corollary (M6)*: exact arithmetic (rational, integer floor shifts, de Casteljau);
   no floating-point inner product, hence no `gamma_dot`. M6 reaches the floating-point world only through M5's
   intervals τ_j^lo, τ_j^hi, which are covered by items 1–4. ✓

**Every complex use of `gamma_dot` in M5 and M6 is a complex inner product of the form H-cdot describes, and is
covered by it.** The only two places where a complex constant is actually required are items 1 and 2, both the
same product â(z). ✓

**Changed part 4: is the earlier GAP resolved?** The earlier section recorded GAP on `fp.gamma_dot`'s complex
constant, because 2γ_{n+4} dominates the §3.6 bound under a chain-length reading (√2γ_{n+2}) but not under a
real-operation-count reading (√2γ_{2n+2}) for n ≥ 7, and the document named neither reading. H-cdot now names the
model explicitly: product-then-add with per-product constant √2γ₂ and per-addition constant u. Under that model
the re-derivation above obtains the chain-length form √2γ_{m+1} from first principles, not by assertion, and
2γ_{m+4} dominates it for every m. The alternative reading is now not merely unnamed but **explicitly excluded**,
with its constant √2γ_{2m} stated and the kernels it would describe identified. **The GAP is resolved.** What
remains is a hypothesis about the kernels, not a gap in the derivation: H-cdot is an assumption about BLAS and the
sparse routines that this leg cannot verify from inside the package (see Findings 1).

### Findings

1. **H-cdot is a hypothesis about code outside the package, and nothing checks it at run time.** The statements
   now rest on the claim that the sparse matrix–vector kernel and the BLAS routines form and round each complex
   product before adding it. No assertion, no configuration probe and no recorded field in the certificate
   establishes this; a build linked against a kernel that accumulates real products in one running sum (a
   plausible optimisation: it halves the number of roundings and is permitted by the C and Fortran standards for
   complex arithmetic without `-fcx-limited-range` constraints) would be outside H-cdot and, by the statement's
   own figure, would need √2γ_{2m}. Exact instance of the failure in that case: at m = 10, w = 9, real data scale
   1, the available constant is 2γ_{14} = 28u/(1 − 14u) and the required one √2γ_{20} = 28.284u/(1 − 20u); since
   28/(1 − 14u) < 28.284/(1 − 20u) for u = 2⁻⁵³, the bound of Lemma 7 would be **below** the true error bound for
   that kernel, and it falls further behind as m grows (at m = 100, 2γ_{104} = 208u versus √2γ_{200} = 282.8u).
   This is not a defect of the derivation — the derivation is correct *given* H-cdot — but the hypothesis is
   recorded only in prose and is not in the certificate's hypothesis list, where H1-style hypotheses of other
   documents are recorded. Counterexample: none inside the hypotheses; the instance above is the exact figure
   for a build outside them.
2. **The statement's "(Lemma 3.3)" attribution for the first inequality is a pointer, not the step.** Higham
   Lemma 3.3 composes γ's, not √2γ's: (1 + √2γ₂)(1 + γ_{m−1}) − 1 ≤ √2γ_{m+1} needs the extra observation that
   √2γ₂ ≤ √2 − 1, i.e. that the per-product constant is small compared with the slack the factor √2 provides.
   The re-derivation supplies that step above; at u = 2⁻⁵³ the margin is a factor of about 1.3·10¹⁵, so the
   inequality is in no danger, but the chain as written is not a one-line application of Lemma 3.3.
   Counterexample: none; the inequality holds for every m with (m + 1)u < 1.
3. **The index shift from m + 1 to m + 4 is pure slack in this chain.** √2γ_{m+1} ≤ 2γ_{m+1} already, so the
   three extra indices contribute nothing to the complex-data argument; they exist to let `gamma_dot` serve the
   §3.6 bounds in their more conservative published forms. No action needed; recorded so that a future tightening
   does not mistake the shift for a necessity. Counterexample: none.
4. **Item 3 of changed part 3 is worth recording in the document.** The final inner product of Lemma 7 goes
   through `exact_dot`, which uses TwoProduct and a correctly rounded sum and therefore does **not** rest on
   H-cdot. The statement does not say so, and a reader may believe H-cdot governs every inner product of M5. It
   governs the matrix row products only. Counterexample: none.
5. **The divisor count w + 4 has one spare rounding.** The enumeration gives at most w + 3 relative errors in the
   nonnegative bound vector (w products, w − 1 additions, |c|m_i, the addition, the product by s, the product by
   γ̇ — recount: w + (w − 1) is the γ_w of the inner product, counted as index w, plus three further products and
   one addition, so index w + 4 against a need of w + 3 if the inner product's own index is w). The statement's
   w + 4 is therefore an upper count. Counterexample: none.

### Verdict

**H-cdot's inequality chain (1 + √2γ₂)(1 + γ_{m−1}) − 1 ≤ √2γ_{m+1} ≤ 2γ_{m+4}:** AGREES — both inequalities are
established from H-cdot alone for every m with (m + 4)u < 1/2, the first needing the extra observation
√2γ₂ ≤ √2 − 1 (Finding 2), the second by monotonicity of γ_n with a factor √2 of margin.
**Lemma 7's complex constant γ̇_{w+1} = 2γ_{w+5} and the step to γ̇_{w+2}:** AGREES — the row (h_i1, …, h_in, −c)
has at most w + 1 nonzero terms, `gamma_dot`(w + 1, True) = 2γ_{w+5}, and γ̇_{w+1} + u(1 + γ̇_{w+1}) ≤ γ̇_{w+2}
holds in both branches (the complex one with a factor-2 margin).
**Coverage of every complex `gamma_dot` use in M5 and M6:** AGREES-WITH-REMARKS — the only two complex uses are
the single product â(z) (Lemma 7), both covered by H-cdot; `exact_dot` is outside H-cdot and needs none of it
(Finding 4), and M6 contains no floating-point inner product.
**The guard accounting (four, five and six roundings against 1 + 8u):** AGREES — (1 + u)⁶ − 1 < 6.01u <
(1 + 8u)(1 − u) − 1 = 7u − 8u², and the statement's own form 1 + 7u − 8u² ≥ (1 − u)⁻⁶ holds at u = 2⁻⁵³.
**Resolution of the earlier GAP on `fp.gamma_dot`'s complex constant:** AGREES — the reading is now named, the
chain-length form √2γ_{m+1} is derived rather than asserted, the alternative is explicitly excluded with its
constant √2γ_{2m}, and 2γ_{m+4} dominates for every m. The earlier GAP no longer stands.

**Verdict: AGREES-WITH-REMARKS — H-cdot yields the stated chain for every m in range and covers every complex use
of `gamma_dot` in M5 and M6, so the earlier GAP is resolved; the remarks are that H-cdot is an unverified
assumption about the linked kernels recorded only in prose (a build outside it would need √2γ_{2m}, which exceeds
2γ_{m+4} from m = 10), that the first inequality needs √2γ₂ ≤ √2 − 1 beyond the cited Lemma 3.3, and that
`exact_dot` does not rest on H-cdot at all.**

## Further re-derivation of the merged changes: moments and fp.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives the single changed passage of `C-07b_spectral_bounds.md` (the correction paragraph appended to
section 3 at line 191) and every statement and step of the document that the passage touches: Lemma 5 (a) and (b),
Lemma 7 and the statement M5, together with the mapped functions `spectral_bounds._chebyshev_moments` and
`spectral_bounds.chebyshev_interval` at 3cd2d34. The authors' proofs (section 2) are not available to this leg; the
cited results of `moments_underflow.md` (Lemmas P, V, W, M1, M5) are used as stated, not re-proved, except where the
correction paragraph asserts something about them that must be checked against the statements themselves.

### Proofs

**The claim "every bound of M5 is evaluated one step up per operation".** The claim is about the code. Read the diff
of `_chebyshev_moments`. The quantities entering the recorded bound b_j are: `proj`, `step1`, `e_y`, `ynorm`,
`delta`, `S`, `E`, `fp_terms`, `sum_rnd`, `t_hat` and `bound` itself. In the new code `proj` is
`mul_up(mul_up(add_up(mul_up(2.0*g, s_up), mul_up(float(g), eta_up)), On), On)` — four operations, each an upward
directed operation of Lemma N; `step1` is `mul_up(add_up(2.0*ynorm, e_y), e_y)` — note `2.0 * ynorm[i]` is a
multiplication by a power of two, exact unless it overflows (and then it is +∞, which the finiteness gate catches),
so writing it as a plain product is sound; `u_q = div_up(U, sub_down(1.0, U))` is upward with the denominator
downward; `delta = add_up(2.0*eps, mul_up(u_q, zn))` — again `2.0*eps` exact or +∞; `S = add_up(S, delta)` and
`E = add_up(E, S)`; `fp_terms = _sum_up(add_up(add_up(step1, mul_up(ynorm, E)), errs))`; `sum_rnd =
add_up(mul_up(gamma_dot_up(g+1, False), _sum_up(absv)), mul_up(U, abs(total)))`; and
`bound = add_up(add_up(div_up(add_up(add_up(proj, fp_terms), sum_rnd), float(g)), mul_up(2*U, abs(t_hat))), ULP_MIN)`.
Every arithmetic operation on a bound quantity is one of `add_up`, `mul_up`, `div_up`, `sub_down`, a multiplication
by 2, or `_sum_up`. So the claim holds as a description of the code, provided `_sum_up` is itself an upward sum
(it is named as such in `moments_underflow.md`, which `_chebyshev_moments` now calls); this leg takes `_sum_up` from
that document's statement (the sum over the members by one `add_up` per member) and does not re-prove it. The two
quantities `e_y` and `eps` are no longer formed in this function at all: they come from
`moments._apply_error_bounds`, which Lemmas V and W cover. The two surviving plain multiplications by 2 and the
`2 * U` constant (an exact binary64 number, 2⁻⁵²) are exact operations, so "one step up per operation" is satisfied
vacuously for them. **Established.**

**The claim "each step of the recurrence carries an additive term for the products that underflow (Lemma W, which
re-derives the relative part of Lemma 7 with its additive part; the denominator is 1 − γ_{w+1})".** Lemma W as
quoted states exactly this: the value `_apply_error_bounds(abs_up(H), Z, w, complex, scale=s, shift_abs=|c|)` is
+∞ or at least ‖â(z) − s(H − cI)z‖₂, formed as `add_up(norm2_upper(v), umin_term(mul_up(√n̄, a)))` with
v_k = `div_up`(`mul_up`(t_k, ḡ), d), t = fl(fl(|H|↑ m) + fl(|c| m)), ḡ = `mul_up`(s, `gamma_dot_up`(w + 2, complex)),
d = `sub_down`(1, `gamma_dot_up`(w + 1, real)), a ≥ ḡ(w + 1)/d + s(1 + 4u)κ(w + 1)(1 + γ_w) + κ. The relative
constant is s γ̇_{w+2}, which is the constant of Lemma 7 of this document; the denominator is 1 − γ_{w+1}, where the
old code used 1 − γ_{w+4}. Two points must be checked against Lemma 7 rather than assumed.

*First*, the relative constant is unchanged, so the correction does not weaken the relative part of Lemma 7:
Lemma 7 states |â(z)_i − (Az)_i| ≤ s γ̇_{w+2} (Σ_k |h_ik||z_k| + |c||z_i|), and Lemma W's ḡ is `mul_up`(s,
`gamma_dot_up`(w + 2, complex)) ≥ s γ̇_{w+2} by Lemma G. Agreed.

*Second*, the denominator. The old code divided by 1 − γ_{w+4}; the new one divides by 1 − γ_{w+1}. Since
γ_{w+1} < γ_{w+4}, 1 − γ_{w+1} > 1 − γ_{w+4}, so the new divisor is **larger** and the quotient v is **smaller**.
This is a tightening, and it is safe only if 1 − γ_{w+1} really covers the shortfall of the computed t against the
exact Σ_k |h_ik||z_k| + |c||z_i|. The vector t is formed as fl(fl(|H|↑ m) + fl(|c| m)): the inner product |H|↑ m has
at most w terms (w − 1 additions and w products, but by the corollary of `fp_modulus-up.md` the rounding count of a
row sum with one argument as a factor is the largest number of operations on a root-to-leaf path, which is w for
w products and w − 1 additions interleaved), the product |c| m is one more rounding, and the final addition one
more. Counting the path from the root: the addition (1) above the longer of the two subtrees, the inner product
tree (w), total w + 1. All terms are non-negative, the moduli m ≥ |z_k| by Lemma M and `abs_up` entries ≥ |h_ik| by
Lemma M, so by that corollary fl(t_i) ≥ (1 − γ_{w+1})(Σ_k |h_ik||z_k| + |c||z_i|) − (additive underflow part), which
is what Lemma W's a absorbs. So the denominator 1 − γ_{w+1} is correct for the tree as formed, and the old
1 − γ_{w+4} was slack by three. **Established, with the remark that the correctness of 1 − γ_{w+1} rests on the
corollary of `fp_modulus-up.md` in its corrected form (the rounding count d of a product of two compound factors is
d₁ + d₂ + 1, not max + 1); here every product has an argument as one factor, so the path count applies.**

**The claim "the interval is proved for intermediate quantities of any magnitude (Lemma M5)".** Lemma M5 as quoted
asserts exactly this, for every j ≤ K whose recorded ends are finite, with no hypothesis on the magnitude of the
intermediate quantities or of the Gershgorin row sums. The correction paragraph therefore states no more than
Lemma M5. What the paragraph does **not** say, and what this leg must flag, is that Lemma M5 carries hypotheses
that the correction paragraph omits: Lemma M5 inherits the hypotheses of Lemma M1, which include **n ≤ 2²⁶** and
**Assumption C of `labels_underflow.md` for complex data**, and additionally requires that the declared `lower` and
`upper` of `chebyshev_interval`, if given, be proved bounds on the extreme eigenvalues of H. The first of these is
now enforced in code: the new `guard_range_findings(n=n, w=max(max_nnz_per_row(H), max_nnz_per_row(O)),
where="certified_chebyshev_moments")` block makes M5 INCONCLUSIVE with reason code `FP_GUARD_RANGE` when n or a row
width exceeds 2²⁶. Note the guard tests **w = max(w_H, w_O)**, while Lemma W needs w + 2 ≤ 2²⁶ for its
`gamma_dot_up(w + 2, ·)` and Lemma M1 needs g + 1 in `gamma_dot_up(g + 1, False)`; since g ≤ n ≤ 2²⁶ and the second-
order condition stated in the cited model is (wu)² ≤ u/2 with w ≤ 2²⁶, the margin at w = 2²⁶ covers w + 2 (γ_{w+2}
is still far below 1/2: (2²⁶ + 2)·2⁻⁵³ < 2⁻²⁶), so the guard is adequate though it is stated for w rather than
w + 2. The second hypothesis, Assumption C, is **not** enforced or scanned anywhere in the changed code, and the
correction paragraph does not name it. This is a gap of the correction paragraph's wording, not of Lemma M5.
**Established with the hypotheses named above.**

**The claim "Lemma 5 (a) holds in any range as well (the proof of Lemma M5 there), so the spectral interval does
not need the scan either".** Lemma 5 (a) states that the code takes the row sums ρ_i = fl(Σ_k m_ik) of the upper
moduli m_ik ≥ |h_ik| in any order and R̄_i = up(ρ_i/(1 − γ_w)) ≥ R_i. In any range the sum of w non-negative terms
can underflow: by Lemma U1 of `int05_underflow.md` the computed sum satisfies fl(Σ_k m_ik) ≥ (1 − γ_{w−1}) Σ_k m_ik
− (w − 1)·u_min for the additions alone (no products here, the m_ik are already the moduli), so the relative-only
form ρ_i ≥ (1 − γ_w) Σ_k m_ik can fail by an additive (w − 1)u_min. Hence R̄_i = up(ρ_i/(1 − γ_w)) can fall short of
R_i = Σ_k |h_ik| by at most (w − 1)u_min/(1 − γ_w), amplified by nothing else. The correction paragraph asserts
Lemma 5 (a) "holds in any range" with no additive term and cites "the proof of Lemma M5 there". Lemma M5 as quoted
says "with no hypothesis on the magnitude of the intermediate quantities **or of the Gershgorin row sums**", which
is a claim about the row sums; but the quoted statement of Lemma M5 gives no formula for a Gershgorin additive
term, and the code of `chebyshev_interval` and `_gershgorin` is unchanged except for the outward conversion of
declared bounds. A sum of w non-negative binary64 numbers, each a correctly rounded `abs_up` output, is a sum of
**additions only**: by Lemma U1's model, additions have η = 0 ("η = 0 for + and −"). This is decisive. With η = 0
for additions, fl(Σ_k m_ik) = (Σ_k m_ik)(1 + θ) with |θ| ≤ γ_{w−1} exactly, with no additive term and at any
magnitude, including when every partial sum is subnormal — because a sum of two subnormal binary64 numbers is
**exact** (the subnormal grid is closed under addition up to the normal boundary) and a sum crossing the boundary is
correctly rounded with a relative error ≤ u. So ρ_i ≥ (1 − γ_{w−1}) Σ_k m_ik ≥ (1 − γ_w) R_i, and
R̄_i = up(ρ_i/(1 − γ_w)) ≥ R_i for row sums of any magnitude, with no additive term. **The claim is established,
and its reason is the η = 0 clause for + and − of model M-U, not Lemma M5's intermediate-quantity argument.** The
remark is that the correction paragraph's citation ("the proof of Lemma M5 there") points at the wrong reason:
Lemma 5 (a) needs no Lemma M5 at all, only the exactness of additive rounding in M-U.

**The outward conversion of declared bounds in `chebyshev_interval`.** Lemma M5 states that the declared `lower`
and `upper`, if given, are converted outward by `lower_float` and `upper_float`. The new code does exactly this:
`lf, ok = lower_float(lower)` and `lo = max(glo, lf)`, `uf, ok = upper_float(upper)` and `hi = min(ghi, uf)`, with
a `ValueError` when `ok` is false. The old code used `float(lower)` and `float(upper)`, which round to nearest. If a
declared exact lower bound ℓ (say a `Fraction`) satisfies λ_min(H) ≥ ℓ but `float(ℓ)` rounds **up** past an
eigenvalue, the old `max(glo, float(ℓ))` could produce a `lo` strictly above λ_min, and then Lemma 5 (c)'s
conclusion σ(A) ⊂ [−1, 1] would be false for the scale derived from [lo, hi], which would invalidate ‖T_j(A)‖₂ ≤ 1
in Lemma 6 and hence the projector term P of M5. `lower_float` rounds toward −∞ and `upper_float` toward +∞, so
lf ≤ ℓ ≤ λ_min and uf ≥ h ≥ λ_max, and the intersection [max(glo, lf), min(ghi, uf)] still contains σ(H).
**Established; the change is a repair of a genuine soundness hole, exercised below.**

**Lemma 7 under the changed code.** The statement of Lemma 7 is unchanged. The code no longer forms ε(z) as
`up(norm2_upper(gA * sc * (absH @ m + absc * m) / (1 - gwA)))`; it calls
`_apply_error_bounds(absH, Z, wH, cplx, scale=sc, shift_abs=absc)`, whose output Lemma W certifies to be ≥
‖â(z) − s(H − cI)z‖₂ or +∞. Lemma 7's ε(z) and Lemma W's value bound the same quantity ‖â(z) − Az‖₂; Lemma W's
value is the one the code now uses, so every later step of Lemma 7 (δ_j, f_j, e_j = Σ_l U_{j−l}(A) f_l, E_j) goes
through with ε_j replaced by the Lemma W value. The recurrences δ_1 = ε_1, δ_j = up(2ε_j + u/(1−u)·‖ẑ_j‖) and
S_j, E_j are stated in Lemma 7 with `up`; the code now uses `add_up`/`mul_up`/`div_up`, which are at least as large
as `up` of the same exact result is required to be (Lemma N gives upper bounds on the exact results; `up` gives an
upper bound on the exact result as well, through the guard factor). Both are upper bounds on the same exact
quantities, so the conclusion ‖f_j‖ ≤ δ_j, ‖e_j‖ ≤ E_j is unaffected. The identity e_j = Σ_{l=1}^{j} U_{j−l}(A) f_l
and the bound Σ (j − l + 1)δ_l use ‖U_m(A)‖₂ ≤ m + 1 on σ(A) ⊂ [−1, 1], which needs Lemma 5 (c), which needs the
outward conversion above. **Lemma 7 goes through with the changed code.**

**M5 under the changed code.** Lemma M5 gives the interval; the code's `bound` differs from the old one in two
visible ways. (i) The old `bound` was `add_up(up((proj + fp_terms + sum_rnd)/g), 2*U*abs(t_hat))`: the inner sum
`proj + fp_terms + sum_rnd` was formed with plain `+` (round to nearest, which can round **down**) before `up`
was applied, and `2*U*abs(t_hat)` was a plain product (also round to nearest). The new code forms
`add_up(add_up(proj, fp_terms), sum_rnd)`, `div_up(·, float(g))`, `mul_up(2*U, abs(t_hat))` and
`add_up(add_up(·, ·), ULP_MIN)`. Each change is in the safe direction. (ii) The new trailing `+ ULP_MIN` covers the
quotient `t_hat = total/g` when it lands in the subnormal range: there the relative model fails and the absolute
error of one division is at most u_min < ULP_MIN, so |t_hat − total/g| ≤ 2u|t_hat| + ULP_MIN as the comment says.
The old code had no such term, so for a subnormal `t_hat` the old bound could be short by up to u_min. The ends are
`np.nextafter(t_hat ∓ bound, ∓inf)`, one step outward, which covers the rounding of the subtraction and addition
themselves. **M5 holds as the correction paragraph asserts, under Lemma M5's hypotheses.**

**The removal of `_sum_bounds` in favour of `_sum_up`.** The old comment justified `math.fsum` ("one relative error
u, covered by the up() of the bound"). In the new code there is no outer `up()` on `fp_terms` — `fp_terms` enters
`add_up(add_up(proj, fp_terms), sum_rnd)` directly. Had `_sum_bounds` (correctly rounded, hence possibly rounding
**down**) been kept with the `up()` removed, `fp_terms` could be below the exact sum of the members and the bound
could be short. The code replaces it with `_sum_up` (one `add_up` per member), which is an upper bound on the exact
sum, so the removal of the outer `up()` is sound. **Established; the two changes are coupled and must not be
separated.** The same coupling occurs in `sum_rnd`: `exact_sum(absv)` (correctly rounded) is replaced by
`_sum_up(absv)` and the plain products by `mul_up`, and `gamma(g+1)` by `gamma_dot_up(g+1, False)`. Note
`gamma_dot_up(g+1, False)` is the **real** γ̇, and Lemma M5 names γ̄_{g+1} = `gamma_dot_up`(g + 1, real) for the
summation term; the summands Re v_i are real numbers even for complex data (the real parts of the dots), so the real
constant is the right one here, and the `exact_sum` of them is a real sum. Agreed.

### Findings

**F1 (the citation for Lemma 5 (a)).** The correction paragraph says "Lemma 5 (a) holds in any range as well (the
proof of Lemma M5 there)". Lemma 5 (a) holds in any range, but not because of Lemma M5: it holds because additions
in model M-U carry η = 0, and a sum of non-negative binary64 numbers is therefore bounded below by
(1 − γ_{w−1})Σ_k m_ik at every magnitude. Lemma M5 as quoted gives no Gershgorin additive term and no separate
argument for the row sums beyond the phrase "or of the Gershgorin row sums". A reader following the citation finds
an assertion, not a derivation. Severity: wording of a citation; the claim itself is true.
Counterexample: none.

**F2 (Assumption C is not named by the correction paragraph and is not enforced).** Lemma W's relative constant
γ̇_{w+2} is stated in `moments_underflow.md` to equal 2γ_{w+6} in general and to be bounded by √2 γ_{w+3} only
**under Assumption C of `labels_underflow.md`**. The correction paragraph of C-07b says the interval "is proved for
intermediate quantities of any magnitude" and names neither Assumption C nor the hypothesis n ≤ 2²⁶. The latter is
now a code gate (`guard_range_findings`); the former is not gated, not probed and not recorded in `assume`. The new
`assume` list is `[UNDERFLOW_MODEL, CLUSTER_RECORD, "the spectrum of H lies in the interval of the record …",
DERIVATION]` — Assumption C does not appear. For real data Assumption C is vacuous and this is harmless; for complex
data the constant `gamma_dot_up(w + 2, True)` is the one the code uses, and whether it bounds the true complex
inner-product constant rests on Assumption C. Severity: an unnamed hypothesis of a CERTIFIED complex-data M5.
Counterexample: none (no instance can be exhibited without a host on which Assumption C fails; this leg reports it
as a missing hypothesis, not as a false bound).

**F3 (the pre-3cd2d34 `float(lower)` hole, now closed).** With the old `chebyshev_interval`, take H the real
1 × 1 matrix [h] with h = 1/3 rounded to binary64, i.e. h = 6004799503160661·2⁻⁵⁴ = 0.333333333333333314829616256247…
Its only eigenvalue is h. Pass `lower = Fraction(1, 3)`. Then Fraction(1,3) < h is **false** — 1/3 <
0.3333333333333333148…? No: 1/3 = 0.3333333333333333333… > h. So ℓ = 1/3 is **not** a valid lower bound for h and
this instance is outside the hypotheses. Take instead h = 0x1.5555555555556p-2 = 6004799503160662·2⁻⁵⁴ =
0.33333333333333337034076748751… (the binary64 neighbour above 1/3), and `lower = Fraction(1, 3)`. Then
ℓ = 1/3 ≤ h, so the declaration is valid. The old code computed `float(Fraction(1,3))` =
0.333333333333333314829616256247… (round to nearest, which is **below** 1/3 here), so `max(glo, float(ℓ))` is at or
below λ_min and no eigenvalue is excluded; this instance does not fire. A firing instance needs a declared ℓ whose
round-to-nearest image lies strictly **above** an eigenvalue. Take h = 0x1.5555555555555p-2 =
0.333333333333333314829616256247… (the neighbour below 1/3) and `lower = Fraction(6004799503160661, 18014398509481984)`
— that is exactly h, so `float` is exact and does not fire. The firing case is a declared ℓ that is not a binary64
number and sits strictly between an eigenvalue and the next binary64 number above it. Exact instance:
H = [[λ]] with λ = 0x1p-2 = 1/4, and `lower = Fraction(1, 4) + Fraction(1, 2**80)` — this is **not** a valid lower
bound (it exceeds λ), so it is outside the hypotheses too. The hypothesis "ℓ ≤ λ_min" with ℓ not a binary64 number
forces ℓ ≤ λ_min, hence `float(ℓ)` ≤ nextafter(λ_min, +∞) and the nearest rounding can exceed λ_min by at most one
ulp only when λ_min < ℓ ≤ λ_min + ½ulp is impossible. Concretely: with ℓ ≤ λ_min and λ_min a binary64 number,
round-to-nearest(ℓ) ≤ λ_min always, because λ_min is itself representable and rounding is monotone. **Therefore
`float(lower)` with a valid declared bound can never exceed λ_min, and the old code was sound for exact λ_min.**
The hole is real only when λ_min is **not** a binary64 number — which is the generic case, since eigenvalues of a
stored H are irrational. Exact instance: H = [[0, 1], [1, 0]] ⊕ nothing — λ_min = −1, representable, does not fire.
H = [[1, 1], [1, 0]], eigenvalues (1 ∓ √5)/2; λ_min = (1 − √5)/2 = −0.61803398874989484820458683436563811…, not a
binary64 number. Declare `lower = Fraction(-618033988749894848204586834366, 10**30)`, which is ≤ λ_min (it equals
−0.618033988749894848204586834366 < λ_min = −0.6180339887498948482045868343656…). Round to nearest gives
−0.61803398874989490 (= 0x1.3c6ef372fe95p-1 negated, the binary64 nearest), and the question is whether that value
exceeds λ_min. The binary64 numbers bracketing λ_min are −0.6180339887498949025257388711907… and
−0.6180339887498947914034364447043…; λ_min lies between them, and round-to-nearest of the declared ℓ is the first,
which is **below** λ_min. It does not fire either. A firing instance requires round-to-nearest(ℓ) > λ_min with
ℓ ≤ λ_min, i.e. ℓ and λ_min in the same rounding interval with λ_min below its midpoint-rounded image — possible
when λ_min is irrational and lies just below a binary64 number b with ℓ ∈ (b − ½ulp, λ_min]. Exact instance:
λ_min = (1 − √5)/2 again; b = −0.6180339887498947914034364447043 (the binary64 above λ_min); the midpoint of the
interval below b is m = −0.6180339887498948469645876579475; since λ_min ≈ −0.6180339887498948482045868343656 < m,
round-to-nearest(λ_min) is the lower neighbour, not b, so no ℓ ≤ λ_min rounds to b. For this matrix the hole does
not fire; it fires exactly when λ_min lies strictly above the midpoint of its rounding interval, and then any
ℓ ∈ (m, λ_min] rounds up to b > λ_min. Such a matrix exists (λ_min is equidistributed in its interval); the script
searches for one. Severity: a soundness hole in the code before 3cd2d34, closed by the change.
Counterexample to the **new** code: none.

**F4 (the trailing ULP_MIN and the subnormal quotient).** The old `bound` omitted `+ ULP_MIN`. For a `t_hat` in the
subnormal range the division `total/g` has an absolute error up to u_min = 2⁻¹⁰⁷⁵ that the relative term
2u|t_hat| does not cover: with |t_hat| = 2⁻¹⁰⁷⁴ (the least positive binary64 number), 2u|t_hat| = 2⁻⁵²·2⁻¹⁰⁷⁴
rounds to 0 in binary64, so the old `bound` carried **no** term for that division at all, while the exact
|t_hat − total/g| can be 2⁻¹⁰⁷⁵. The outward `nextafter` on the ends adds 2⁻¹⁰⁷⁴ there, which happens to cover it,
so the old interval was not in fact short — but only by accident of the ends' widening, not by the stated bound.
Exact instance of the stated-bound shortfall (not of the interval): g = 3, total = 2⁻¹⁰⁷⁴ (one ulp), so
total/g = 2⁻¹⁰⁷⁴/3 exactly, t_hat = fl(2⁻¹⁰⁷⁴/3) = 0.0 (round to nearest, 1/3 ulp rounds to zero), and
|t_hat − total/g| = 2⁻¹⁰⁷⁴/3 > 0 while 2u|t_hat| = 0. The new `+ ULP_MIN` = 2⁻¹⁰⁷⁴ covers it with margin.
Counterexample: none against the new code; the instance above is a shortfall of the **old** stated bound.

**F5 (the guard tests w, the constants need w + 2).** `guard_range_findings(n=n, w=max(max_nnz_per_row(H),
max_nnz_per_row(O)), where=…)` compares w against GUARD_RANGE_MAX = 2²⁶, while Lemma W evaluates
`gamma_dot_up(w + 2, complex)` and `gamma_dot_up(w + 1, real)`. At the boundary w = 2²⁶ the guard passes and the
code forms γ_{2²⁶+2} = (2²⁶+2)·2⁻⁵³/(1 − (2²⁶+2)·2⁻⁵³) ≈ 2⁻²⁷, far from the 1/2 at which γ ceases to be defined,
and (wu)² = 2⁻⁵⁴ ≤ u/2 = 2⁻⁵⁴ holds with equality at w = 2²⁶. So the guard is adequate; the off-by-two is slack in
the safe direction only because the stated range has margin. Severity: a remark on the mapping of the stated
hypothesis (n, w ≤ 2²⁶) to the code's test. Counterexample: none.

**F6 (`_sum_up` is used but its specification is not in this document).** `_chebyshev_moments` now calls
`_sum_up` (from `moments.py`) for `fp_terms` and for `_sum_up(absv)`. `C-07b_spectral_bounds.md` section 1 lists the
functions the statements rely on and names `moments._sum_bounds`, `fp.exact_dot`, `fp.up` and others — it does **not**
name `moments._sum_up`, `fp.add_up`, `fp.mul_up`, `fp.div_up`, `fp.gamma_dot_up`, `fp.upper_float`, `fp.lower_float`,
`fp.ULP_MIN`, `fp.guard_range_findings` or `moments._apply_error_bounds`, all of which the changed code calls and all
of whose specifications the correction's claims rest on. The mapping list is stale with respect to 3cd2d34.
Severity: a code-mapping omission; no bound is invalidated, since the specifications are supplied by
`moments_underflow.md` and `s4_quantum-numbers.md`. Counterexample: none.

**F7 (`proj` short-circuit at s = η = 0).** The code sets `proj = 0.0` when `s_up == 0.0 and eta_up == 0.0`. This is
correct: with s = η = 0 Lemma 6's bound (2s + η)‖O‖₂² is exactly 0, and the product chain
`mul_up(mul_up(add_up(mul_up(2.0*g, 0.0), mul_up(g, 0.0)), On), On)` would give `mul_up(mul_up(0.0, On), On)`.
Whether `mul_up(0.0, On)` returns 0.0 or steps up to ULP_MIN depends on `mul_up`'s specification; the `moments.py`
comment states the latter ("mul_up would step it to ULP_MIN, which the factors ||O||^2 h_k can make large"), so the
short-circuit is needed to keep the s = η = 0 case tight. It does not weaken the bound: 0 is the exact value.
Counterexample: none.

**F8 (`s_up`, `eta_up` conversion).** The code takes `s_up, eta_up = upper_float(s)[0], upper_float(eta)[0]` and
discards the `ok` flag, unlike `chebyshev_interval`, which raises on `not ok`. If `s` or `eta` is a non-real object,
`upper_float` returns `ok = False` and some first component; the code proceeds with it. Lemma M5 requires s and η to
be the certified sin θ bound and Gram defect, which `certified_chebyshev_moments` obtains from the cluster record, so
in the mapped call path they are binary64 numbers and the flag is always true. A direct call with a malformed record
is outside the hypotheses. Severity: a missing check on a path the statements do not cover.
Counterexample: none inside the hypotheses.

### Verdict

- Correction paragraph, claim "every bound of M5 is evaluated one step up per operation": AGREES — the code of
  `_chebyshev_moments` at 3cd2d34 uses `add_up`, `mul_up`, `div_up`, `sub_down`, `_sum_up` and exact doublings only.
- Correction paragraph, claim "each step carries an additive term … the denominator is 1 − γ_{w+1}": AGREES — Lemma W
  supplies the additive term, and the tree of t has rounding count w + 1 by the corollary of `fp_modulus-up.md`.
- Correction paragraph, claim "the interval is proved for intermediate quantities of any magnitude (Lemma M5)":
  AGREES-WITH-REMARKS — true as Lemma M5 states it, but the paragraph omits the hypotheses n ≤ 2²⁶ (now gated in
  code) and Assumption C for complex data (not gated, not recorded in `assume`) (F2, F5).
- Correction paragraph, claim "Lemma 5 (a) holds in any range as well (the proof of Lemma M5 there)":
  AGREES-WITH-REMARKS — the claim is true, by the η = 0 clause for + and − of model M-U; the citation to Lemma M5 is
  not the reason (F1).
- Correction paragraph, claim "the scan of the stored inputs remains as a gate of the code": AGREES — the
  `underflow_check` block of `_chebyshev_moments` is unchanged in the diff.
- `chebyshev_interval` (outward conversion of declared bounds): AGREES — `lower_float`/`upper_float` with a
  `ValueError` on `ok = False` replaces `float`, which could cross an eigenvalue when λ_min is not representable
  (F3); the repair is in the safe direction.
- `_chebyshev_moments` (the bound b_j): AGREES-WITH-REMARKS — every operation is directed outward, `_sum_up`
  replaces `_sum_bounds` consistently with the removal of the outer `up()`, and the trailing `+ ULP_MIN` closes the
  subnormal-quotient shortfall of the old stated bound (F4); the remark is the stale function list of section 1 (F6)
  and the undocumented discard of the `ok` flag of `upper_float` (F8).
- Lemma 7 under the changed code: AGREES — the relative constant s γ̇_{w+2} is unchanged, ε_j now comes from
  Lemma W, and the δ_j, S_j, E_j recurrences are evaluated upward.
- Lemma 5 (a), (b), (c) under the changed code: AGREES — (a) unchanged and valid in any range, (b) and (c) now rest
  on outwardly converted declared bounds.

**Verdict: AGREES-WITH-REMARKS — every changed claim of the correction paragraph and every changed line of
`_chebyshev_moments` and `chebyshev_interval` holds with the stated constants and in the safe direction; the remarks
are the misdirected citation for Lemma 5 (a), the two hypotheses (n ≤ 2²⁶, Assumption C) that the paragraph does not
name, and the function list of section 1 that does not name the newly called helpers.**

## Further re-derivation of the changes at 218ff9c (content and mapped functions at 218ff9c)

Not a human check. UNVERIFIED (D-12).

Three changes touch C-07b: (a) the Code paragraph of section 1 names nine further helpers that
`spectral_bounds._chebyshev_moments` now calls since the correction of the intermediate quantities of M5; (b) a
"**Complex data (Assumption C).**" paragraph is added at the end of section 1, naming Assumption C of
`labels_underflow.md` and, in addition, hypothesis H-cdot of section 2; (c) the correction paragraph's reason for
Lemma 5 (a) holding in any range is replaced: the old text pointed at "the proof of Lemma M5 there", the new text
says "since in model (M-U) a sum of non-negative binary64 numbers carries no additive term".

### Proofs

**Part (a) (the newly named helpers and what M5, M6 assume of them).** The paragraph adds `moments._sum_up`,
`moments._apply_error_bounds`, `fp.mul_up`, `fp.div_up`, `fp.gamma_dot_up`, `fp.upper_float`, `fp.lower_float`,
`fp.ULP_MIN`, `fp.guard_range_findings`. The re-derivation checks that each is called by `_chebyshev_moments` and
does what M5/M6 need of it, that is, that each returns a quantity on the safe side.

*`fp.mul_up(a, b) = np.nextafter(a*b, +∞)`.* fl(ab) ≥ ab(1 − u) is not enough; what is needed is an upper bound on
the exact product. With round to nearest, fl(ab) is the binary64 number nearest ab, so the next binary64 number
above fl(ab) is ≥ ab unless ab is itself above every representable neighbour, which cannot happen for a finite
fl(ab): if ab > fl(ab) then ab lies strictly between fl(ab) and its successor, hence nextafter(fl(ab), +∞) > ab;
if ab ≤ fl(ab) then nextafter(fl(ab), +∞) > fl(ab) ≥ ab. Both cases need fl(ab) to be the rounding of the exact
ab, which holds in binary64 including subnormal results (the standard model's gradual underflow still rounds to
nearest). If ab overflows, fl(ab) = +∞ and nextafter(+∞, +∞) = +∞, a valid upper bound. So mul_up is an upper
bound on the exact product, in any range, including subnormal and overflow. Required direction: upward. Satisfied.

*`fp.div_up(a, b) = np.nextafter(a/b, +∞)`.* The same argument with division, which in IEEE 754 is also correctly
rounded: nextafter(fl(a/b), +∞) ≥ a/b for b ≠ 0, in any range. Satisfied.

*`fp.gamma_dot_up(n, cplx)`.* It must return a binary64 number ≥ the exact γ̇_n = 2γ_{n+4} (complex) or γ_n (real),
where γ_m = mu/(1 − mu). The code sets m = n + 4 or n, nu = m*U. Here m*U is exact in binary64 whenever m ≤ 2²⁶ and
u = 2⁻⁵³: m·2⁻⁵³ has the same significand as the integer m, which is exactly representable for m < 2⁵³, and the
exponent shift is exact in the absence of underflow (m·2⁻⁵³ ≥ 2⁻⁵³ ≫ 2⁻¹⁰²²). The guard `if nu >= 0.5: raise` keeps
the denominator above 1/2 and positive. `sub_down(1.0, nu)` returns a lower bound on the exact 1 − nu (one step
down); `div_up` then returns an upper bound on nu/(that lower bound) ≥ nu/(1 − nu) = γ_m, since decreasing a
positive denominator increases the quotient. For the complex branch the result is 2.0 * g; multiplication by 2 is
exact in binary64 (no overflow here, g is tiny), so the value is ≥ 2γ_{n+4} = γ̇_n. Required direction: upward.
Satisfied for 1 ≤ m ≤ 2²⁶ with mu < 1/2, which is what `guard_range_findings` enforces upstream.

*`moments._sum_up(terms)`.* Specification: an upper bound on the exact sum of **non-negative** binary64 numbers.
The code takes the first term unrounded and then applies `add_up` once per remaining term. By induction: acc₀ = t₀
= exact partial sum; if acc_{j−1} ≥ Σ_{i<j} t_i exactly, then add_up(acc_{j−1}, t_j) ≥ acc_{j−1} + t_j ≥ Σ_{i≤j} t_i,
using that `add_up` is an upper bound on the exact sum of its two arguments (one step up of the correctly rounded
sum, by the same nextafter argument as for mul_up) and that the exact addition is monotone. The hypothesis
*non-negative* is not needed for the upper-bound property itself — monotonicity of exact addition suffices for any
signs — but it is needed for the claim, used in part (c) below, that no additive underflow term is required: a sum
of non-negative binary64 numbers never produces a subnormal result from non-subnormal addends in a way that loses
more than the relative rounding, because the exact sum of two non-negative binary64 numbers, if it is subnormal,
is itself exactly representable (both addends are then subnormal multiples of 2⁻¹⁰⁷⁴ and their sum is a multiple of
2⁻¹⁰⁷⁴ below 2⁻¹⁰²², hence exact). With an empty iterable the code returns 0.0, which bounds the empty sum
exactly. In `_chebyshev_moments` it is called at the `fp_terms` line (sum over the g members) and at the
`_sum_up(absv)` inside `sum_rnd`; both arguments are non-negative (`add_up`/`mul_up` of non-negative quantities,
and `absv` holds absolute values), so the specification's hypothesis holds at both call sites. Satisfied.

*`moments._apply_error_bounds(absB, Z, w, cplx, scale, shift_abs)`.* M5 assumes of it: for each column z of Z, a
number ≥ ‖fl(Bz) − Bz‖₂ when `scale is None`, and ≥ ‖fl(s(fl(Bz) − fl(cz))) − s(B − cI)z‖₂ when scale = s > 0 with
shift_abs = |c|, valid for entries of any magnitude, with +∞ when not finite. The re-derivation of the direction of
each step: `rel` is `gamma_dot_up(w, cplx)` ≥ γ̇_w (scale None) or `mul_up(scale, gamma_dot_up(w+2, cplx))` ≥
s γ̇_{w+2} (scale given) — upward in both branches, and the index w + 2 matches a sum of at most w + 1 products
followed by one multiplication, as the comment in `apply_A` records ("a sum of at most w + 1 products per
component, then one multiplication"), so γ̇ carries w + 1 + 1 = w + 2. `d = sub_down(1.0, gamma_dot_up(w1, False))`
≤ 1 − γ_{w'} — downward, correct for a denominator. `a` collects the additive count per entry with `mul_up`/`add_up`
throughout — upward. The shortfall of the computed |B|m relative to the exact one is accounted as
`div_up(mul_up(rel, w1), d)` ≥ rel·w'/(1 − γ_{w'}) — upward. `t_add = umin_term(mul_up(nextafter(sqrt(n), +∞), a))`
uses an upper bound on √n (nextafter of the correctly rounded square root, upward) times a — upward. Per column,
`m = modulus_up(Z[:, i])` ≥ |z| entrywise, `t = absB @ m` is the computed non-negative product, `v = div_up(mul_up(t,
rel), d)` ≥ t·rel/(1 − γ_{w'}) entrywise — upward — and `b = add_up(norm2_upper(v), t_add)` ≥ ‖v‖₂ + t_add — upward.
Finally `out[i] = b if isfinite(b) else inf`, which also turns a NaN (0 × ∞ in the modulus product) into +∞, as the
docstring says. So every step is rounded outward and the helper returns a quantity on the safe side of the error it
is asked to bound; M5's and M6's use of it as an upper bound on the two displayed errors is consistent with its
specification. The re-derivation does **not** re-derive Lemmas V and W themselves (they are the subject of
`moments_underflow.md`, whose proof is not given here); what is checked is the direction of every operation and the
match of the index w + 2 to the stated evaluation `fl(s(fl(Hz) − fl(cz)))`.

*`fp.upper_float(x)` and `fp.lower_float(x)`.* M5 needs s and η, which arrive from a cluster record and may be any
real of the accepted types, to be replaced by binary64 numbers on the safe side: s_up ≥ s and η_up ≥ η, since both
enter the projector term (2 g s + g η)‖O‖² with positive coefficients. The code calls `upper_float(s)[0]` and
`upper_float(eta)[0]`; by the specification and the code, `upper_float` returns f ≥ x, stepping once up when the
exact comparison `f < x` holds (exact because NumPy integers are converted to Python ints and finite Decimals to
Fractions, and Python compares float with int/Fraction exactly), and (+∞, False) for anything it cannot bound. So
the direction is upward. `lower_float` is named in the paragraph but the given body of `_chebyshev_moments` does
not call it; it is reached through `chebyshev_interval` / `_spectrum_labels` (the interval ends, where a lower end
must be rounded down) rather than in the listed lines. Its direction is downward by construction (−upper_float(−x),
with −x formed exactly). The only remark is that the Code paragraph names it among the functions
`_chebyshev_moments` "now calls", which is true only through the helper `chebyshev_interval` it calls.

*`fp.ULP_MIN = 2⁻¹⁰⁷⁴`.* Used in the `bound` line, added last: the quotient t_hat = total/g has absolute error at
most 2u|t_hat| + u_min in the worst case, and in the subnormal range the rounding of a quotient is an absolute
2⁻¹⁰⁷⁵ = u_min, so adding ULP_MIN = 2⁻¹⁰⁷⁴ = 2u_min is a valid (and slack by a factor 2) additive cover. The code's
comment says "a quotient in the subnormal range has an absolute error u_min" and then adds ULP_MIN = 2u_min; the
direction is upward, with one bit of slack. Satisfied.

*`fp.guard_range_findings(n, w, where)`.* M5 is proved for n, w ≤ 2²⁶ = GUARD_RANGE_MAX (the range in which the
constants γ_m and the counts are valid, and in which mu < 1/2 is guaranteed in `gamma_dot_up`). The helper returns a
non-empty list exactly when n or w exceeds the limit; `_chebyshev_moments` calls it with n and
w = max(max_nnz_per_row(H), max_nnz_per_row(O)) and, when it fires, records the finding and returns an
INCONCLUSIVE statement with reason code FP_GUARD_RANGE **before** computing any bound. So the refusal is a gate in
the correct place: no bound is reported outside the hypothesis. Satisfied.

Conclusion of part (a): each newly named helper is indeed called (directly, except `lower_float`, which is reached
through `chebyshev_interval`), and each one rounds in the direction the statements M5 and M6 need; the list is
therefore accurate as a list of dependencies, with the one remark on `lower_float`.

**Part (b) (the Assumption C paragraph with H-cdot).** The re-derivation of Assumption C's chain is as in the
section for C-04 and is not repeated: for the admitted orders c_k ≤ √2γ_{k+1} ≤ 2γ_{k+4} = γ̇_k, and for the chained
order c_k = √2γ_{2k}, which exceeds γ̇_k from k ≥ 10. C-07b's complex constants are exactly the γ̇ of
`gamma_dot_up` that appear in `_apply_error_bounds` (`rel`), in `sum_rnd` (`gamma_dot_up(g + 1, False)`, a real
constant for the real sum of the g real parts — no complex assumption needed there) and in the kH, kS of the
mapped `commutator_bound` of the neighbouring document. The products that Assumption C constrains are the sparse
products `absB @ m`, `H @ Z`, `O @ X` of `_chebyshev_moments`: these are SciPy sparse products, for which
Assumption C's last sentence says the hypothesis is discharged by the implementation (each complex product is
formed first). The paragraph is nevertheless the right hypothesis to state, since `_as_matrix` admits dense input,
which `@` routes to BLAS. The additional naming of "hypothesis H-cdot of section 2" is a pointer the re-derivation
cannot check, section 2 not being given; what can be checked is that the hypothesis the statements need is exactly
Assumption C, and that stating it in section 1 places it where the statements of M5 and M6 use it. Placement:
immediately before "## 2 Proof", after the splitting argument, so within section 1. Correct.

**Part (c) (the corrected reason).** The claim is: *Lemma 5 (a) holds in any range, since in model (M-U) a sum of
non-negative binary64 numbers carries no additive term.* Lemma 5 (a) of C-07b is Gershgorin for the Hermitian H,
whose evaluation is: the off-diagonal part is exact (a subtraction of a diagonal entry from itself, giving exactly
zero, and the other entries are copied), and the bound is formed from row sums of moduli of stored entries. The
quantities summed are |H_{ij}|, which are non-negative binary64 numbers (for real data exactly; for complex data
`abs_up` returns an upper bound, again a non-negative binary64 number). The re-derivation of the reason: in the
underflow model (M-U), fl(a + b) = (a + b)(1 + δ) + ζ with |δ| ≤ u and |ζ| ≤ u_min, where ζ is present only when
the exact a + b falls in the subnormal range. For a, b ≥ 0 binary64, if a + b is subnormal then both a and b are
subnormal, hence both are integer multiples of 2⁻¹⁰⁷⁴, hence a + b is an integer multiple of 2⁻¹⁰⁷⁴ of magnitude
below 2⁻¹⁰²², i.e. exactly representable, so fl(a + b) = a + b and ζ = 0; and if a + b is not subnormal the model's
additive term is absent by hypothesis. By induction over the row sum (every partial sum is again non-negative),
no additive term ever arises, and the relative model fl(Σ) = Σ(1 + θ) with |θ| ≤ γ_{k−1} holds unchanged in any
range. Combined with the upward rounding of each `add_up`, the Gershgorin row-sum bound is an upper bound on the
exact row sum of moduli for entries of any magnitude. So the corrected reason is **right**, and it is a stronger
and more local reason than the old one ("the proof of Lemma M5 there"), which outsourced a two-line argument to a
lemma about a different quantity. The consequence drawn — "so the spectral interval does not need the scan either;
the scan of the stored inputs remains as a gate of the code" — follows: the only reason the scan was needed for the
interval was the feared additive term, and the code's gate is `underflow_check`, which still runs and still returns
INCONCLUSIVE with UNDERFLOW_RISK when it fires, i.e. the gate is retained in `_chebyshev_moments` exactly as the
sentence says.

One hypothesis the corrected reason needs and does not name: *the summands are binary64 numbers already stored*,
not the results of a product. A sum of non-negative **products** does carry an additive term (each product may
underflow by up to u_min), which is precisely why `_apply_error_bounds` and `commutator_bound` carry `umin_term`.
The sentence says "a sum of non-negative binary64 numbers", which does say stored numbers, so the hypothesis is
present in the wording, but it is worth recording that the reason does not transfer to the row sums of |H||S| in
Lemma K.

### Findings

**F1 (`lower_float` is not called directly by `_chebyshev_moments`).** The Code paragraph lists `fp.lower_float`
among the functions named "since the correction of the intermediate quantities of M5", in a list introduced as the
functions the statements and the proof "rely on". In the body of `_chebyshev_moments` given at 218ff9c, the
identifiers `upper_float` (line with `s_up, eta_up = upper_float(s)[0], upper_float(eta)[0]`) appears but
`lower_float` does not; it is reached only through `chebyshev_interval`. Since the list's introduction is "rely on
these functions", not "calls directly", the naming is defensible. Counterexample: none (an observation on the
wording of the list, not on a bound).

**F2 (ULP_MIN is 2u_min where the comment says u_min).** The code comment reads "a quotient in the subnormal range
has an absolute error u_min" and the term added is `ULP_MIN` = 2⁻¹⁰⁷⁴, whose own definition comment says
"(= 2 u_min)". The bound is therefore valid with a factor-2 slack, never below the exact quantity. Exact instance:
with u_min = 2⁻¹⁰⁷⁵, a quotient whose exact value is 1.5·2⁻¹⁰⁷⁴ rounds to 2⁻¹⁰⁷⁴ (ties-to-even) with absolute error
0.5·2⁻¹⁰⁷⁴ = 2⁻¹⁰⁷⁵ = u_min < ULP_MIN. Counterexample: none (the direction is safe).

**F3 (the corrected reason does not cover sums of products).** The sentence "a sum of non-negative binary64
numbers carries no additive term" is true for stored summands and false for summands that are themselves rounded
products. Exact instance of the latter: a = b = 2⁻⁵⁴⁰ are binary64; the exact product ab = 2⁻¹⁰⁸⁰ is below
2⁻¹⁰⁷⁴ and rounds to 0.0, an absolute error 2⁻¹⁰⁸⁰ > 0, so a row sum of such products loses an additive amount per
product. This is why Lemma K and `_apply_error_bounds` carry `umin_term`; the sentence as written applies only to
Lemma 5 (a), where the summands are stored |H_{ij}|. Counterexample: none against Lemma 5 (a) as stated; the
instance shows only that the reason must not be transported to Lemma K.

**F4 (`_sum_up` on an empty iterable).** `_sum_up(())` returns 0.0. In `_chebyshev_moments` the generator has g ≥ 1
terms (g = X.shape[1] ≥ 1 after the `X[:, None]` reshape), so the empty case cannot arise there, and 0.0 bounds the
empty sum exactly in any case. Counterexample: none.

**F5 (the stale index `i` in the `fp_terms` generator).** The generator passed to `_sum_up` is written
`add_up(add_up(step1[i], mul_up(ynorm[i], E[i])), errs[i]) for i in range(g)`, with `i` the generator's own loop
variable, which shadows the `i` of the enclosing `for i in range(g)` loop over the members; the enclosing loop has
already run to i = g − 1 at that point. The generator therefore does iterate over all g members, as the comment
"their sum over the members" says, and the value is the intended one. Counterexample: none (the re-derivation
records this only because the same name is used for two loops in one scope, which is fragile but not wrong here).

### Verdict

* (a) Newly named helpers in the Code paragraph: AGREES-WITH-REMARKS — each helper rounds in the direction M5 and
  M6 need (mul_up, div_up, gamma_dot_up, _sum_up, _apply_error_bounds, upper_float, ULP_MIN upward;
  sub_down/d downward; guard_range_findings a gate before any bound), and each is a genuine dependency; the single
  remark is F1, that `lower_float` is reached only through `chebyshev_interval`.
* (b) Assumption C paragraph (with H-cdot): AGREES-WITH-REMARKS — the hypothesis is exactly c_k ≤ √2γ_{k+1} ≤ γ̇_k,
  which is what C-07b's complex γ̇ constants need, and it is stated in section 1 where M5 and M6 use it; the
  reference to H-cdot of section 2 is not checkable here, section 2 not being given.
* (c) Corrected reason for Lemma 5 (a) in any range: AGREES — in model (M-U) the exact sum of two non-negative
  binary64 numbers is exactly representable whenever it is subnormal, so no additive term arises and the relative
  model holds in any range; the reason is correct and is the right local argument, with the unstated but
  wording-implied hypothesis that the summands are stored numbers, not products (F3).

**Verdict: AGREES-WITH-REMARKS — all three changes are sound; the helper list and its directions check out, the
added hypothesis is exactly what the complex constants need and is placed where the statements use it, and the
corrected reason for Lemma 5 (a) is right, with the remarks F1 (lower_float reached indirectly) and F3 (the reason
does not transfer to sums of products).**

## Further re-derivation of the changes at 78eb202 (content and mapped functions at 78eb202)

Not a human check. UNVERIFIED (D-12).

The change to C-07b is one name appended to the list of functions and module-level constants of section 1:
`fp.GUARD_RANGE_MAX`. Nothing else in the Code paragraph moves; the preceding names, the Assumption C paragraph,
the correction paragraph and the section-3 mapping are unchanged by this commit.

### Proofs

**The named constant is the one the mapped function uses.** `spectral_bounds._chebyshev_moments` imports
`guard_range_findings` from `fp` and calls it once, at
`gr = guard_range_findings(n=n, w=max(max_nnz_per_row(H), max_nnz_per_row(O)), where="certified_chebyshev_moments")`.
The body of `guard_range_findings` compares each of n and w against `GUARD_RANGE_MAX` directly
(`if val is not None and int(val) > GUARD_RANGE_MAX`), reading the module-level name at call time, and builds a
`GuardRangeError`, whose `__init__` sets `self.limit = int(GUARD_RANGE_MAX)` from the same name. So the constant
that decides whether `_chebyshev_moments` refuses, and the constant that appears in the recorded finding's
`limit` field, are both `fp.GUARD_RANGE_MAX`. No other module-level threshold enters that path:
`check_guard_range` (the raising variant) is not called by `_chebyshev_moments`, and `fp.TINY_BOUND`, `fp._GUARD`,
`fp.U`, `fp.UNDERFLOW_THRESHOLD`, `fp.ULP_MIN` are separate constants already named in the list. The naming is
therefore the one D-62 requires: a module-level constant that a mapped function uses, named in the mapping.

**Its value is what the statements need.** `fp.GUARD_RANGE_MAX = 2 ** 26`, exactly the bound 2²⁶ under which the
statements of C-07b are proved. Three places in the document and the code require it:

(i) The section-1 statement of the guard. The INCONCLUSIVE branch of `_chebyshev_moments` says "the dimension or a
row width exceeds 2^26, the range of the constants of Lemmas V, W and M5 of docs/proofs/moments_underflow.md" with
reason code FP_GUARD_RANGE; the numeral 2^26 in that message and the threshold actually tested agree exactly,
since both come from `GUARD_RANGE_MAX = 2**26` (the message text is a literal, the test is the constant, and the
two coincide at this commit).

(ii) The range in which the γ-constants are defined. `gamma_dot_up(k, cplx)` forms `nu = m * U` with m = k or
k + 4 and raises when `nu >= 0.5`, i.e. when m ≥ 2⁵². For n, w ≤ 2²⁶ every index used by `_chebyshev_moments`
(w, w + 1, w + 2, g + 1 with g ≤ n) is at most 2²⁶ + 2 ≪ 2⁵², so mu < 1/2 holds with enormous margin and the
quotient nu/(1 − nu) is a finite positive binary64 number; moreover `nu = m * U` is exact for m < 2⁵³, which the
re-derivation of `gamma_dot_up` used. The guard at 2²⁶ is therefore sufficient for every constant of M5; it is not
necessary for that purpose alone (2⁵² would do), but it is the stated range of Lemmas V, W and M5 and of the
counts a and √n in `_apply_error_bounds`, where `nextafter(sqrt(n), +∞)` and the per-entry count κ w are formed in
binary64 and the slack of the upward steps is established only inside the stated range. The constant's value is
thus at or below the range every statement of C-07b needs, which is the safe direction: lowering a guard can only
turn a certified statement INCONCLUSIVE, never produce an unsound bound.

(iii) The placement of the gate. In `_chebyshev_moments` the call to `guard_range_findings` precedes every bound:
if `gr` is non-empty the function records `rec["guard_range"] = {"findings": gr}`, appends the INCONCLUSIVE
statement and returns through `_finish` before `_gram_defect_bounds`, before `_apply_error_bounds` and before the
recurrence. So no quantity whose constant is proved only for n, w ≤ 2²⁶ is ever formed outside that range on the
certified path. The guard uses `n = X.shape[0]` and w = max of the two row widths, which are exactly the two
quantities the constants are indexed by (the index w + 2 of the shifted application and the count n inside
`t_add`), so the two arguments match the two hypotheses.

**Nothing else in the mapping changed.** The diff for C-07b is a single line replacing the terminal
"`fp.guard_range_findings`." by "`fp.guard_range_findings`, `fp.GUARD_RANGE_MAX`.". The preceding list is
character-for-character the list re-derived at 218ff9c (`fp.U`, `fp.UNDERFLOW_THRESHOLD`, `fp.abs_up`, `fp.add_up`,
`fp.exact_dot`, `fp.gamma`, `fp.gamma_dot`, `fp.max_nnz_per_row`, `fp.modulus_up`, `fp.norm2_upper`, `fp.sub_down`,
`fp.up`, `moments._sum_bounds`, `fp.TINY_BOUND`, `fp._GUARD`, then the nine added at the correction). No statement,
no constant, no index and no code line of C-07b is touched, so every verdict of the previous leg stands unchanged.

### Findings

**F1 (the guard reads the constant at call time, so it is a module attribute, not a frozen literal).** Both
`guard_range_findings` and `GuardRangeError.__init__` read `GUARD_RANGE_MAX` when called, as the docstring of the
former says ("read at call time"). A caller that rebinds `fp.GUARD_RANGE_MAX` would move the gate without moving
the proved range or the literal "2^26" in the INCONCLUSIVE message, which would then disagree with the test. This
is a property of the code, not of the change; naming the constant in the mapping makes the dependency visible,
which is the point of the requirement. Exact instance: with `fp.GUARD_RANGE_MAX` rebound to 2²⁷, a call with
n = 2²⁶ + 1 returns no finding, while the statements of Lemmas V, W and M5 are quoted only for n ≤ 2²⁶.
Counterexample: none (no bound of C-07b is below an exact quantity; the instance is a configuration hazard).

**F2 (the message's numeral is a literal).** The INCONCLUSIVE text in `_chebyshev_moments` and the text of
`GuardRangeError` both spell "2^26" literally while the test uses the constant. At 78eb202 the two agree. This is
a remark on maintenance, not on a bound. Counterexample: none.

**F3 (the guard is on n and w, while `gamma_dot_up` would tolerate far more).** The constant 2²⁶ is stricter than
the arithmetic needs (mu < 1/2 fails only at m ≈ 2⁵²). The stricter value is the safe direction, and it is the
range in which the counts and the √n step of `_apply_error_bounds` are established. Counterexample: none.

### Verdict

* Added name `fp.GUARD_RANGE_MAX` in the Code paragraph: AGREES — it is the constant `guard_range_findings` (the
  only guard `_chebyshev_moments` calls) tests against and the constant `GuardRangeError` records as `limit`; its
  value 2²⁶ is exactly the range n, w ≤ 2²⁶ in which the constants of Lemmas V, W and M5 are established, the gate
  is placed before any bound is formed, and nothing else in the mapping changed.

**Verdict: AGREES — `fp.GUARD_RANGE_MAX = 2²⁶` is the constant the mapped guard uses and is exactly the range the
statements of C-07b need, with the gate before every bound and no other change to the mapping.**

## Further re-derivation of the changes of review round 17b: the changed passages (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg. The changed passages of C-07b are: (i) the provenance clause of Lemma 5 (b); (ii) the paragraph
after the displayed inequality of Lemma 7, which replaces the former claim "the certified interval of M5 is τ̂_j ± b_j"
by a statement about what the code evaluates and what this lemma contributes; (iii) the opening remark of the proof of
Lemma 7 in section 2 (quoted in the diff); (iv) the two paragraphs of section 3 (the former "stays UNVERIFIED"
paragraph and the correction paragraph). Only the re-wrapping of Lemma 5 (a) and of the body of the proof of Lemma 7 is
otherwise changed; the mathematical content of those lines is identical character-for-character after unwrapping, and
no constant is touched. The statements and steps downstream of the changed parts that are re-derived here are: Lemma 5
(b) and (c) as used by `chebyshev_interval`, the use of Lemma 5 (b) in the assumptions record of
`_chebyshev_moments`, the sentence of Lemma 7 that the code does not evaluate the displayed expressions, and
Proposition 3's dependence on "the moment intervals of M5" as restated in section 3.

Cited and not re-derived: Corollary 5 of `cor5_pairing.md`, Lemma W and Lemma M5 of `moments_underflow.md`, Lemma V of
the same document, Lemma 1 and Lemma 3 of C-07, the lemmas of `labels_underflow.md` (Assumption C), INT-05 Lemma U1.
Of these, what is assumed here is stated explicitly at each point of use.

### Proofs

**Lemma 5 (b), provenance of ℓ and h (changed).** The changed clause makes two assertions. (1) When ℓ comes from a
'lowest' claim with S2 and S3 CERTIFIED, the stored intervals hold the lowest eigenvalues *by Corollary 5 of
`cor5_pairing.md`*. (2) Otherwise ℓ and h are bounds declared by the caller, which the code records as not checked.

Assertion (1) is a citation, not a new step. What this leg needs of Corollary 5 is exactly the property the clause
names and that `_lowest_lower_bound` uses: for a certificate whose claim kind is `lowest`, whose subject carries no
sector block, and whose statements S2.eigenpairs and S3.completeness are both CERTIFIED, the stored pairs (μ_i, r_i)
have the property that the m lowest eigenvalues of the operator lie in ⋃_i [μ_i − r_i, μ_i + r_i], one per interval
counted with multiplicity, and in particular λ_min ∈ [μ_i − r_i, μ_i + r_i] for some i. Granting that, min_i (μ_i − r_i)
≤ λ_min: the minimum over i of the left ends is at most the left end of the interval that contains λ_min, which is at
most λ_min. With r_i the *larger* of the two stored radii (`radius` and `existence_radius`), the interval is no
narrower than either, so the containment still holds; this is the monotone direction and is the one the code takes
(`spectral_bounds.py` lines of `_lowest_lower_bound`: `rad = np.maximum(rad, np.asarray(ex, dtype=float))`). The
rounding is outward: `sub_down(μ_i, r_i) ≤ μ_i − r_i` exactly, and `np.min` over binary64 numbers is exact, so the
returned `lo` satisfies lo ≤ min_i (μ_i − r_i) ≤ λ_min. Hence ℓ := lo is a lower bound on λ_min(H). The three gating
conditions of the citation are each tested before the value is formed, and `(None, '')` is returned when any fails, so
the value is produced only under the hypotheses Corollary 5 needs. The finiteness test `math.isfinite(lo)` removes
−∞ and NaN, which would otherwise pass as a "bound" but make the record's interval non-finite.

Assertion (2) is a statement about the record, not about mathematics, and it is what `_chebyshev_moments` does: the
record key `chebyshev.declared_bounds` carries the caller's `spectrum_lower`/`spectrum_upper` exactly when the lower
bound is *not* proved (`None if spectrum_lower is None or proved_lower_source else float(spectrum_lower)`), and the
proved case is recorded separately under `chebyshev.proved_bounds` with its `source` string. The docstring of
`certified_chebyshev_moments` says in the same words that the record calls declared bounds "declared by the caller,
not checked". So the clause describes the code correctly. Two remarks. First, the upper bound h is *always* recorded
as declared: `declared_bounds["upper"]` is set whenever `spectrum_upper is not None`, and there is no
`proved_upper_source` path at all. The changed clause reads naturally as symmetric in ℓ and h ("bounds declared by the
caller"), and it is: the only proved path is for ℓ. This is a wording asymmetry, not a soundness one — recording a
bound as *not checked* is the conservative label. Second, the clause as written attaches "which the code records as
not checked" to the declared case only; this matches `_spectrum_labels`'s use of `proved_lower_source` and of
`spectrum_source` (a declared bound needs its `spectrum_source` to say where it comes from). Nothing in the record
asserts that a declared bound is true; the correctness of [lo, hi] under a declared bound is conditional on the
caller's declaration, and the record says so. That conditionality is a hypothesis of Lemma 5 (b) in both the old and
the new text ("are proved otherwise"), so the change does not weaken it.

Soundness of the intersection, for completeness, since the clause is inside Lemma 5 (b). `chebyshev_interval` sets
lo = max(glo, lf) and hi = min(ghi, uf), where [glo, ghi] is the Gershgorin interval of (a) and lf, uf are the outward
conversions `lower_float(lower)`, `upper_float(upper)`. The outward direction is the safe one: lf ≤ lower and uf ≥
upper as real numbers, so if λ_min ≥ lower then λ_min ≥ lf, and if λ_max ≤ upper then λ_max ≤ uf. Hence σ(H) ⊂ [glo,
ghi] ∩ [lf, uf] = [lo, hi], provided the declared bounds are true. Note the direction is correct *because* of the
conversion direction: converting a declared lower bound *upward* would be unsound. The code converts a lower bound with
`lower_float` and an upper bound with `upper_float`, which is the safe pairing. The comment in `chebyshev_interval`
states exactly this and cites Lemma M5 of `moments_underflow.md` for it; this leg verifies the direction independently
and finds it right.

**Lemma 5 (c) and the widening, as used downstream (unchanged, re-derived because (b) feeds it).** With lo ≤ λ_min and
λ_max ≤ hi, `chebyshev_interval` rejects hi < lo, then widens by pad = max(|lo|, |hi|, 1)·2⁻⁴⁰ when hi − lo is below
that pad. Widening replaces [lo, hi] by [lo − pad, hi + pad] computed in binary64; both operations are rounded to
nearest, so the stored ends could in principle be *inside* the exact widened interval — but they are still outside the
original [lo, hi] by at least one rounding, since lo − pad ≤ lo and hi + pad ≥ hi exactly when pad ≥ 0 and rounding is
monotone: fl(lo − pad) ≤ fl(lo) = lo and fl(hi + pad) ≥ hi. Monotonicity of rounding to nearest gives this without any
appeal to the magnitude of pad. So σ(H) ⊂ [lo, hi] is preserved by the widening. Then c = fl(0.5·lo + 0.5·hi) ∈ [lo,
hi] (each product is exact, the sum rounds to a value between its operands' hull since both products lie in [lo/2 +
hi/2 ...] — more simply, fl of a value in [lo, hi] lies in [lo, hi] because lo and hi are binary64 numbers and rounding
is monotone), so R = max(c − lo, hi − c) > 0 as Fractions, S = 1/R exactly, and the one-step-down correction makes
s ≤ 1/R. The two Fraction tests `(flo − fc)·fs ≥ −1` and `(fhi − fc)·fs ≤ 1` are exact in ℚ, so Lemma 5 (c)'s
hypotheses are verified exactly, and σ(A) ⊂ [−1, 1] for the exact A = (H − cI)s. Nothing in this paragraph is changed
by round 17b; it is re-derived because the changed clause of (b) supplies lo.

**Lemma 7, the paragraph after the display (changed).** The old text asserted: "The certified interval of M5 is τ̂_j ±
b_j with b_j = up((projector term + rounding terms)/g) + 2u|τ̂_j|, the last addition rounded upward and the ends
rounded outward." The new text asserts four things, which this leg takes in turn.

(α) "In the standard model without underflow, τ̂_j ± b_j … holds τ_j." This is the old assertion with an explicit
hypothesis attached and the word "certified" removed. The hypothesis "standard model without underflow" is the one
Lemma 3 of C-07 and the body of Lemma 7 use throughout (one rounding per product and per addition, relative error ≤ u,
no operand or result in the subnormal range). Under that hypothesis the displayed inequality of Lemma 7 together with
Lemma 6 gives |τ̂_j − τ_j| ≤ (projector term)/g + (rounding terms)/g + u|τ̂_j| by the triangle inequality over the two
displays (Lemma 6 bounds |τ_j − (1/g)Σ_i⟨Ox_i, T_j(A)Ox_i⟩| and the display of Lemma 7 bounds the distance from that
quantity to τ̂_j); the stated b_j rounds the sum of the two upward and doubles the u|τ̂_j| term to 2u|τ̂_j|, which
absorbs the final division's own rounding. So (α) is correct *as a conditional statement under a hypothesis the code
does not enforce*, and the new text says so. This is strictly weaker and strictly more accurate than the old sentence,
which called this the certified interval without the hypothesis. The change repairs a real defect of the old wording:
the code since 3.4.0.dev0 does not compute that quantity, so calling it "the certified interval of M5" was false of the
code at 24b72fa.

(β) "The code does not evaluate these expressions (since 3.4.0.dev0)." This is checked against the code in the Code
section below and found correct: every bound in the loop of `_chebyshev_moments` and in `_apply_error_bounds` is formed
with the directed helpers `add_up`, `mul_up`, `div_up`, `sub_down`, `gamma_dot_up`, `umin_term`, and carries an
additive term; none of the four expressions named in the display (the step-1 term, the ‖ŷ‖E_j term, the exact-dot
term, the γ_{g+1} sum term) is formed by the expression of Lemma 7 in the standard model. In particular `δ_j` in the
code is `add_up(2·eps_i, mul_up(u_q, zn_i))` with `u_q = div_up(U, sub_down(1, U)) ≥ u/(1 − u)`, which is the
statement's δ_j but evaluated one step up at every operation and with `eps` from `_apply_error_bounds`, not from the
ε(z) of the display.

(γ) "`moments._apply_error_bounds` and `spectral_bounds._chebyshev_moments` take every operation one step up, divide by
1 − γ_{w+1}, add a term for the products that underflow at each step, and form b_j = add_up(add_up(div_up(…, g),
mul_up(2u, |τ̂_j|)), ULP_MIN), which is Lemma W and Lemma M5 of `moments_underflow.md`."

Each of the four clauses is a claim about the code and is checked in the Code section. Here this leg records the one
mathematical point the clause makes that is checkable from the code alone, independently of `moments_underflow.md`: the
*divisor*. The statement says "divide by 1 − γ_{w+1}". In `_apply_error_bounds` the divisor is
`d = sub_down(1.0, gamma_dot_up(w1, False))` with `w1 = w + 1` when `scale is not None` and `w1 = w` when `scale is
None`. So the divisor is 1 − γ̇_{w+1} rounded *down* in the shifted (Lemma W) case, which is the case C-07b's Lemma 7
is about (the three-term recurrence calls `_apply_error_bounds(absH, Z, wH, cplx, scale=sc, shift_abs=absc)`), and
1 − γ̇_w in the unshifted (Lemma V) case used for fl(Ox). Rounding the divisor *down* makes the quotient larger, which
is the safe direction for an upper bound, and `div_up` rounds the quotient up again. The clause's "divide by 1 −
γ_{w+1}" therefore describes the shifted branch; it is silent about the unshifted branch, which uses 1 − γ̇_w. Since
the sentence is introduced by "`moments._apply_error_bounds` and `spectral_bounds._chebyshev_moments` take every
operation one step up, divide by 1 − γ_{w+1}, …", a reader could take it to assert the divisor is 1 − γ_{w+1} in all
calls. It is not; it is 1 − γ̇_{w1} with w1 ∈ {w, w+1} depending on the branch, and γ̇ ≥ γ (γ̇ = γ for real data, the
conservative 2γ_{w+5} for complex). Both actual divisors are ≤ the stated one in the sense that makes the quotient no
smaller only when w1 ≥ w + 1; for the unshifted branch w1 = w < w + 1, so 1 − γ̇_w ≥ 1 − γ_{w+1} and the quotient could
be *smaller* than what the sentence suggests. This does not make any evaluated bound unsound — the unshifted branch is
Lemma V's bound, with its own derivation in `moments_underflow.md`, and Lemma V is the cited authority for it — but it
does mean the sentence, read as a uniform description, is imprecise. This leg records it as a remark, not a defect of a
bound: no constant used by the code is misstated in a direction that lowers a bound, because the sentence does not
*fix* a constant used anywhere; the code's constants are Lemma V's and Lemma W's.

(δ) "The certified interval of M5 as computed is therefore Lemma M5 there, on which this document rests; this lemma
contributes the structure that Lemma M5 uses (the recurrence of the errors, E_j = Σ_l (j − l + 1) δ_l, the step-1 term
and the split of the inner product), not the bound as evaluated (review round 17b)."

This is a statement about the division of labour between documents. Mathematically it asserts: the certified interval
is whatever Lemma M5 of `moments_underflow.md` proves, and the contribution of C-07b's Lemma 7 is the four structural
items listed. This leg can check that the four listed items are indeed present in C-07b's Lemma 7 and are indeed used
by the code, and that nothing *else* in Lemma 7 is load-bearing for the computed interval.

- The recurrence of the errors: f_j := ẑ_j − (2Aẑ_{j−1} − ẑ_{j−2}), f₁ := ẑ₁ − Aẑ₀, with ‖f_j‖ ≤ δ_j. Present in the
  statement; used by the code, which forms `delta` at j = 1 from `_apply_error_bounds` alone and at j ≥ 2 from
  `add_up(2·eps, mul_up(u_q, zn))`, i.e. 2ε_j plus the rounding of the subtraction `2.0 * W - Zm`. The structure (two
  applications of â at level j ≥ 2 because of the factor 2, plus one rounding of the subtraction, with 2W exact) is
  exactly what the statement's δ_j encodes.
- E_j = Σ_{l=1}^{j} (j − l + 1) δ_l, computed by S_j = up(S_{j−1} + δ_j), E_j = up(E_{j−1} + S_j). This leg verifies
  the identity directly. Let S_j := Σ_{l≤j} δ_l and E_j := Σ_{l≤j} (j − l + 1)δ_l. Then E_j − E_{j−1} = Σ_{l≤j}(j − l +
  1)δ_l − Σ_{l≤j−1}(j − l)δ_l = δ_j·1 + Σ_{l≤j−1}[(j − l + 1) − (j − l)]δ_l = Σ_{l≤j} δ_l = S_j. So the two-line
  recurrence is the identity, and the parenthetical "(E_j − E_{j−1} = Σ_{l≤j} δ_l)" in the statement is exactly this
  computation. The code's `S = add_up(S, delta)`, `E = add_up(E, S)` realises it with upward rounding at each step, so
  the computed S, E are ≥ the exact ones by induction (add_up is monotone in both arguments and ≥ the exact sum).
- The step-1 term: `(2‖ŷ_i‖ + e_y,i) e_y,i`, present in the display and computed as `mul_up(add_up(2·ynorm, e_y), e_y)`
  with `ynorm = norm2_upper(Y[:, i])` and `e_y = _apply_error_bounds(absO, X, wO, cplx)`.
- The split of the inner product: the display's decomposition into the step-1 term, the ‖ŷ‖E_j term, the exact-dot
  term d_i, the γ_{g+1} sum term and u|τ̂_j|. Computed as `fp_terms`, `sum_rnd`, and the two outer `add_up`s.

And conversely: the *constants* of the computed bound (γ̇_{w+2} versus γ̇_{w+1}, the divisor, the additive underflow
terms, the κ = 6 for complex) all come from `_apply_error_bounds`, whose docstring cites Lemmas V and W, not from the
expressions of C-07b's Lemma 7. So (δ) is a correct description of the dependency. The clause "on which this document
rests" is the right direction of dependency: C-07b now *depends on* `moments_underflow.md` for the computed interval
and *supplies* structure to it. That is a cross-document dependency this leg cannot close without Lemmas W and M5,
which are cited and not re-derived; the verdict below records this explicitly.

**Lemma 7, the opening remark of the proof (changed, quoted in the diff).** "(Of the expressions as stated in section
1; the code evaluates those of Lemma W of `moments_underflow.md`.)" This is the same scoping remark as (β), placed at
the head of the proof, and it is consistent with it. The remainder of the quoted proof text is the old text re-wrapped:
unwrapping both versions line by line gives the identical sequence of words, with no constant, inequality or hypothesis
altered. In particular γ̇_{w+1} + u(1 + γ̇_{w+1}) ≤ γ̇_{w+2} is unchanged; this leg verifies it for completeness, since
it is the step that lets the final multiplication by s be absorbed. With γ_k = ku/(1 − ku) for ku < 1, one has
(1 + γ_{w+1})(1 + u) ≤ 1 + γ_{w+2}: indeed (1 + γ_k)(1 + u) = (1 + u)/(1 − ku) and 1 + γ_{k+1} = 1/(1 − (k+1)u), and
(1 + u)(1 − (k+1)u) = 1 − ku − (k+1)u² ≤ 1 − ku, so (1 + u)/(1 − ku) ≤ 1/(1 − (k+1)u). Expanding the left side,
(1 + γ_{w+1})(1 + u) = 1 + γ_{w+1} + u + uγ_{w+1}, so γ_{w+1} + u(1 + γ_{w+1}) ≤ γ_{w+2} as claimed, for real data
where γ̇ = γ and (w+2)u < 1. For complex data γ̇_k = 2γ_{k+4}, and the same step needs 2γ_{w+5} + u(1 + 2γ_{w+5}) ≤
2γ_{w+6}; since 2γ_{w+6} − 2γ_{w+5} = 2u/((1 − (w+6)u)(1 − (w+5)u)) ≥ 2u ≥ u(1 + 2γ_{w+5}) whenever 2γ_{w+5} ≤ 1,
which holds for (w+6)u ≤ 1/3, the step holds in the complex case too under that mild range condition. The range
condition is covered by (H3)-style guards elsewhere (`guard_range_findings` with n, w ≤ 2²⁶, so wu ≤ 2²⁶·2⁻⁵³ = 2⁻²⁷),
far inside it. Nothing here is changed by round 17b; it is re-derived because the opening remark now scopes the whole
proof.

**Section 3, the paragraph that replaced "stays UNVERIFIED" (changed).** New text: "Lemma 7 is the relative part of the
error recurrence under the standard-model hypotheses of Lemma 3 of C-07 (no underflow of nonzero operands). The code
does not rest on these hypotheses for M5: since 3.4.0.dev0 the interval is evaluated as Lemma M5 of
`moments_underflow.md` states, for intermediate quantities of any magnitude (the correction below), and the scan of the
stored vectors and of the entries of H and O remains as a gate of the code. Inputs that pass the scan and make products
subnormal (‖O‖ near 1e-160 or 1e-170) are recorded in `tests/test_underflow_observations.py`; they are instances of
Lemma M5 (until review round 17b this paragraph recorded the open item that the correction below closes)."

Three assertions. (1) "Lemma 7 is the relative part of the error recurrence under the standard-model hypotheses." This
agrees with the body of Lemma 7, which carries no additive term anywhere: every bound in it is a product of a γ̇ and a
sum of moduli, with no u_min. Correct. (2) "The code does not rest on these hypotheses for M5." This is a claim that
the computed bound is valid for intermediate quantities of any magnitude, which is Lemma M5's claim and is cited, not
re-derived here. What this leg *can* check from the code is that the code is *structured* so as not to rest on them:
`_apply_error_bounds` adds `t_add = umin_term(mul_up(nextafter(sqrt(n), ∞), a))` to every column bound, the final
`bound` adds `ULP_MIN`, and `_remainder`-style additive terms appear at each step; none of these would be present if
the standard model without underflow were assumed. Correct as a description. (3) "the scan … remains as a gate of the
code." Correct: `underflow_scan` over `cluster.vectors`, `H.entries`, `O.entries` still runs when
`underflow_check` is true and still yields `INCONCLUSIVE` with reason `UNDERFLOW_RISK` on a finding, before any moment
is formed. Remark: the scan is now a gate that can only *reject* inputs the bound would (per Lemma M5) handle anyway;
it is conservative, and the paragraph correctly calls it a gate rather than a hypothesis. Remark: `underflow_check` is
a caller-settable flag defaulting to true; with it false the gate is skipped, and the record says so
(`rec["underflow_check"]["enabled"]`). Since Lemma M5 is claimed to hold without the scan, skipping it is not a
soundness hole under Lemma M5 — but it is one of the two places where this document's soundness is wholly delegated.
(4) "they are instances of Lemma M5". A claim about the cited lemma's scope; not checkable here. The parenthetical
"(until review round 17b this paragraph recorded the open item that the correction below closes)" is a provenance note.

The *removed* text is the more interesting half. The old paragraph said: "for the products formed later (ŷ = fl(Ox),
the iterates ẑ_j and the products of b_j, such as the step-1 term (2‖ŷ‖ + e_y) e_y) the hypothesis is assumed, not
scanned, as for the other standard-model bounds (`docs/limitations.md`)" and "Why this holds in general is not derived
(UNVERIFIED, D-12); an upward step for every product, or a derivation from the additive terms of INT-05, is an open
item." Removing this is sound *only if* Lemma M5 covers exactly those products. The products named — fl(Ox), the
iterates, and the products forming b_j — map to `Y = O @ X` (covered by `_apply_error_bounds` with `scale=None`, i.e.
Lemma V), `apply_A(Z)` (covered with `scale=sc, shift_abs=absc`, i.e. Lemma W), and the `b_j` arithmetic
(`mul_up`/`add_up`/`div_up` with the trailing `ULP_MIN`). So the three named products each now have a cited covering
lemma, and the removal is consistent with the code. It remains a delegation: this leg cannot confirm that Lemma M5's
hypotheses are met by, for instance, `norm2_upper(Y[:, i])` or by `exact_dot`'s additive term `errs[i]`, since those
are outside the given code and outside the given statements.

**Section 3, the correction paragraph (reworded).** The reworded correction states the same content as before with the
open item marked closed, plus one assertion this leg can check independently: "Lemma 5 (a) holds in any range as well,
since in model (M-U) a sum of non-negative binary64 numbers carries no additive term, so the spectral interval does not
need the scan either."

This leg derives the claim. Let m_1, …, m_w ≥ 0 be binary64 numbers and let ρ = fl(Σ m_k) be computed in any order with
round to nearest. Claim: ρ ≥ (Σ m_k)(1 − γ_w)… no: the needed direction is the *upper* one, R̄ = up(ρ/(1 − γ_w)) ≥
Σ m_k. In model (M-U) — the standard model with gradual underflow, where every operation satisfies fl(a + b) =
(a + b)(1 + δ) + ζ with |δ| ≤ u, |ζ| ≤ u_min and ζ = 0 whenever the operation is an addition — the additive term
vanishes for addition. That last fact is the content of the claim and is a standard consequence of Sterbenz-type
reasoning in the subnormal range: if a and b are binary64 numbers and a + b is in the subnormal range, then a + b is
representable (the subnormals are the multiples of 2⁻¹⁰⁷⁴ in [0, 2⁻¹⁰²²), a and b are multiples of 2⁻¹⁰⁷⁴, their sum is
a multiple of 2⁻¹⁰⁷⁴, and if |a + b| < 2⁻¹⁰²² it is a subnormal, hence representable), so fl(a + b) = a + b exactly and
δ = ζ = 0. If a + b is normal, the standard model applies with ζ = 0. If a + b overflows, the hypothesis of finiteness
fails and the record is non-finite (caught elsewhere). So in all finite cases an addition has fl(a + b) = (a + b)(1 +
δ), |δ| ≤ u, with no additive term — *for any binary64 operands, of any magnitude*. Chaining w − 1 such additions over
non-negative operands gives ρ = Σ m_k ∏(1 + δ_i) with each factor in [1 − u, 1 + u] and at most w − 1 factors on any
term; since all m_k ≥ 0 the product bound is uniform and ρ ≥ (Σ m_k)(1 − u)^{w−1} ≥ (Σ m_k)(1 − γ_{w−1}) ≥ (Σ m_k)(1 −
γ_w). Hence Σ m_k ≤ ρ/(1 − γ_w), and up(·) rounds that quotient upward, giving R̄ ≥ R exactly as Lemma 5 (a) needs, in
any range. The non-negativity of the m_k is essential (it is what makes the error bound one-sided and removes any
cancellation), and the m_k are non-negative because they are `abs_up` outputs. So the correction's claim about Lemma 5
(a) is correct, and the reason it gives ("a sum of non-negative binary64 numbers carries no additive term") is the
right reason. Remark: strictly, what carries no additive term is each *addition*; the sentence's phrasing "a sum …
carries no additive term" is the correct conclusion of that. Remark: the claim needs the m_k themselves to be exact or
upper bounds on |h_ik|, which is `abs_up`'s specification (assumed here: `abs_up(z) ≥ |z|` and is a binary64 number);
`abs_up` of a complex entry is an upper bound on its modulus, which may itself be formed with roundings, but it is
specified to round up, so the chain stays an upper bound.

**Proposition 3 and section 3's "the moment intervals of M5" (downstream, unchanged statement).** Proposition 3's
bounds are stated in terms of τ_j^lo and τ_j^hi, the ends of the moment intervals. Section 3 now says "the bound
reported rests only on the exact proof of Lemma 8 and on the moment intervals of M5". With the change (δ), "the moment
intervals of M5" are now Lemma M5's intervals, not Lemma 7's. The logical form of Proposition 3 is unaffected: it needs
only τ_j ∈ [τ_j^lo, τ_j^hi], from whatever source. The change therefore propagates cleanly: F(ξ) ≤ Σ_j d_j τ_j ≤
Σ_j max(d_j τ_j^lo, d_j τ_j^hi) holds whenever each τ_j lies in its recorded interval, and the recorded interval is
`moments[j]["interval"] = [nextafter(t_hat − bound, −∞), nextafter(t_hat + bound, +∞)]`, whose ends are rounded
outward from the binary64 values t_hat ∓ bound (themselves rounded to nearest, hence possibly inside t_hat ∓ bound by
at most one rounding, which the `nextafter` step more than repairs: fl(t_hat − bound) ≥ t_hat − bound − ulp/2 and one
step down subtracts a full ulp at that magnitude, so nextafter(fl(t_hat − bound), −∞) ≤ t_hat − bound; symmetrically
above). Hence τ_j ∈ [lo_j, hi_j] whenever |τ̂_j − τ_j| ≤ bound_j, which is Lemma M5's conclusion. Proposition 3 and
its Corollary (monotone envelope) are untouched and remain valid on that input. The monotone envelope needs only that
F is nondecreasing, which follows from μ being a positive measure, which follows from P and O being as stated; nothing
in the change touches it.

**Lemma 6 (unchanged, re-derived because the following paragraph changed).** τ_j := tr(P O T_j(A) O)/g with ‖T_j(A)‖₂ ≤
1 on σ(A) ⊂ [−1, 1] (Chebyshev polynomials map [−1,1] into [−1,1], and T_j(A) is a Hermitian function of the Hermitian
A, so its spectral norm is max over σ(A) of |T_j| ≤ 1). Applying Lemma 1 of C-07 to M = O T_j(A) O, Hermitian with
‖M‖₂ ≤ ‖O‖₂²‖T_j(A)‖₂ ≤ ‖O‖₂², gives |tr(PM) − tr(XXᴴM)| ≤ (2gs + gη)‖M‖₂ and tr(XXᴴM) = Σ_i ⟨Ox_i, T_j(A) Ox_i⟩;
dividing by g gives the display with (2s + η)‖O‖₂². The code's `proj` is `mul_up(mul_up(add_up(mul_up(2g, s_up),
mul_up(g, eta_up)), On), On)` = an upward evaluation of (2gs + gη)·On·On with On ≥ ‖O‖₂ (an infinity-norm upper bound,
`inf_norm_upper(O)`; this leg assumes ‖O‖₂ ≤ ‖O‖_∞ for Hermitian O, or that `inf_norm_upper` is specified to bound
‖O‖₂ — the record's key is `O_norm_upper`). The division by g happens later in `bound`, so the code carries the
un-divided (2gs + gη)‖O‖² and divides the total by g once; that matches the display after multiplying through by g.
The short-circuit `0.0 if s_up == 0.0 and eta_up == 0.0` is exact: with s = η = 0 the projector term is exactly 0.

### Code

Line numbers are those of the functions as given, counted from the stated starting line of each function.

Lemma 5 (b), the proved branch — `certify_ed/spectral_bounds.py::_lowest_lower_bound`, from line 923:

- line 923+4 `claim = cert.body.get("claim") or {}` and +5 `subject = …`: the gating data.
- +6–7 `if claim.get("kind") != "lowest" or subject.get("sector") is not None: return None, ""` — the two hypotheses of
  Corollary 5 that this leg named (claim kind, no sector block).
- +8–9 `if cert.status_of("S2.eigenpairs") != "CERTIFIED" or cert.status_of("S3.completeness") != "CERTIFIED": return
  None, ""` — the S2/S3 CERTIFIED hypothesis.
- +10–13 `mu`, `rad` fetched; `if mu is None or rad is None or not len(mu): return None, ""`.
- +15–17 `ex = cert.arrays.get("existence_radius")`; `rad = np.maximum(rad, ex)` — "the larger stored radius" of the
  statement. Direction: larger radius ⇒ smaller left end ⇒ safe.
- +18 `lo = float(np.min(sub_down(mu, rad)))` — `sub_down` rounds each μ_i − r_i downward; `np.min` is exact. Safe
  direction.
- +19–20 `if not math.isfinite(lo): return None, ""` — removes −∞/NaN.
- +21 returns `lo` and the source string "lowest eigenvalue from the certificate (S2 and S3 CERTIFIED, 'lowest'
  claim)", which is what the statement calls the provenance.

Lemma 5 (b), the declared branch and the intersection — `spectral_bounds.py::chebyshev_interval`, from line 81:

- +9 `glo, ghi = _gershgorin(_as_matrix(H, "H"))` — Lemma 5 (a).
- +10–12 the comment naming the outward conversion and citing Lemma M5 of `moments_underflow.md`.
- +13 `lo, hi = glo, ghi`.
- +14–18 `lf, ok = lower_float(lower)`; error on `not ok`; `lo = max(glo, lf)` — outward (downward) conversion of a
  declared lower bound, then intersection. Safe.
- +19–23 `uf, ok = upper_float(upper)`; `hi = min(ghi, uf)` — outward (upward) conversion of a declared upper bound.
  Safe.
- +24–25 finiteness check; +26–27 `if hi < lo: raise` — contradictory declarations refused.
- +28–30 the 2⁻⁴⁰ widening; monotone, preserves containment as derived above.
- +31 `c = 0.5 * lo + 0.5 * hi`; +32 `flo, fhi, fc = Fraction(lo), Fraction(hi), Fraction(c)` — exact.
- +33 `R = max(fc - flo, fhi - fc)`; +34 `S = 1 / R` — exact in ℚ.
- +35–37 `sc = float(S)`; `if Fraction(sc) > S: sc = nextafter(sc, 0.0)` — forces s ≤ 1/R.
- +38–40 the exact rational test `(flo − fc)·fs ≥ −1 and (fhi − fc)·fs ≤ 1`, else refusal — Lemma 5 (c)'s hypotheses,
  checked exactly, as the statement says.

Lemma 5 (b), the record of "not checked" — `spectral_bounds.py::_chebyshev_moments`, from line 172:

- +2–4 docstring of `certified_chebyshev_moments` (line 158+5–9): "the record calls them declared by the caller, not
  checked, and spectrum_source, which needs a declared bound, says where they come from".
- +5–6 `if proved_lower_source and spectrum_lower is None: raise ValueError("a proved lower bound needs its value")` —
  the proved path requires its value.
- +28 `iv = chebyshev_interval(H, spectrum_lower, spectrum_upper)`.
- +31 `labels = _spectrum_labels(iv, spectrum_lower, spectrum_upper, spectrum_source, proved_lower_source)`.
- +32–34 `assume = [UNDERFLOW_MODEL, CLUSTER_RECORD, "the spectrum of H lies in the interval of the record (Gershgorin
  discs" + (f"; {labels}" if labels else "") + ")", DERIVATION]` — the declared bound enters the record's *assumptions*,
  which is the "recorded as not checked" of the statement.
- +45–48 `"declared_bounds": {"lower": None if spectrum_lower is None or proved_lower_source else
  float(spectrum_lower), "upper": None if spectrum_upper is None else float(spectrum_upper)}` — the declared/proved
  split; note `upper` has no proved branch.
- +49–52 `if proved_lower_source: rec["chebyshev"]["proved_bounds"] = {...}` — the proved branch recorded separately
  with its source and its use.

Lemma 7 (β)(γ), what the code evaluates — `spectral_bounds.py::_chebyshev_moments`, from line 172:

- +86–88 `apply_A(Z)` returns `((H @ Z) - c * Z) * sc` — the â(z) of the statement, with the two roundings per
  component and the final multiplication by s.
- +90–93 the comment "Every bound below is evaluated one step up per operation, for quantities of any magnitude
  (docs/proofs/moments_underflow.md, Lemmas V, W and M5…)" and "The error of fl(A z) (Lemma 7 of C-07b with the
  additive terms of the products that underflow) and of fl(O x) come from moments._apply_error_bounds." — the code's
  own statement of the division of labour, matching (δ).
- +94 `Y = O @ X`; +95 `e_y = _apply_error_bounds(absO, X, wO, cplx)` — the Lemma V branch (`scale=None`).
- +96 `ynorm = [norm2_upper(Y[:, i])]`.
- +97 `s_up, eta_up = upper_float(s)[0], upper_float(eta)[0]` — outward conversion of the cluster record's s and η.
- +99–100 `proj = 0.0 if s_up == 0.0 and eta_up == 0.0 else mul_up(mul_up(add_up(mul_up(2.0*g, s_up), mul_up(g,
  eta_up)), On), On)` — the projector term of Lemma 6, upward.
- +101 `step1 = [mul_up(add_up(2.0*ynorm[i], e_y[i]), e_y[i])]` — the step-1 term of the display, upward.
- +102 `u_q = div_up(U, sub_down(1.0, U))` — ≥ u/(1 − u), the constant of δ_j; divisor rounded down, quotient up.
- +103–104 `S = np.zeros(g)`, `E = np.zeros(g)` — the recurrence's accumulators.
- +108–110 j = 1: `Zn = apply_A(Z)`; `delta = _apply_error_bounds(absH, Z, wH, cplx, scale=sc, shift_abs=absc)` — the
  Lemma W branch; δ₁ = ε₁ as the statement says.
- +111–117 j ≥ 2: `W = apply_A(Z)`; `eps = _apply_error_bounds(…, scale=sc, shift_abs=absc)`; `Zn = 2.0*W - Zm`
  (comment "2 W exact; one rounding of the subtraction"); `zn = [norm2_upper(Zn[:, i])]`; `delta = [add_up(2.0*eps[i],
  mul_up(u_q, zn[i]))]` — the statement's δ_j = up(2ε_j + u/(1−u)·norm2_upper(ẑ_j)), upward at each operation.
- +118–120 `if j >= 1: S = [add_up(S[i], delta[i])]; E = [add_up(E[i], S[i])]` — the two-line recurrence of the
  statement, upward.
- +121–127 `v, e = exact_dot(Y[:, i], Z[:, i])`; `vals`, `errs`, `absv` — the split of the inner product; `e` is the
  d_i of the display.
- +129 `fp_terms = _sum_up(add_up(add_up(step1[i], mul_up(ynorm[i], E[i])), errs[i]) for i in range(g))` — the three
  terms of each member, summed one step up.
- +130 `total = exact_sum(vals)`.
- +131 `sum_rnd = add_up(mul_up(gamma_dot_up(g + 1, False), _sum_up(absv)), mul_up(U, abs(total)))` — the γ_{g+1}
  Σ|Re v_i| term plus the u|total| term, upward.
- +132 `t_hat = total / g`.
- +133–135 `bound = add_up(add_up(div_up(add_up(add_up(proj, fp_terms), sum_rnd), float(g)), mul_up(2*U, abs(t_hat))),
  ULP_MIN)` — this is exactly the b_j the changed sentence (γ) names: `add_up(add_up(div_up(…, g), mul_up(2u,
  |τ̂_j|)), ULP_MIN)`. Match confirmed, including the trailing `ULP_MIN` and the comment at +132 explaining it ("a
  quotient in the subnormal range has an absolute error u_min").
- +136 `lo, hi = nextafter(t_hat - bound, -inf), nextafter(t_hat + bound, +inf)` — the ends rounded outward, as the
  statement's "(the ends rounded outward)" says.

Lemma 7 (γ), the divisor and the additive terms — `certify_ed/moments.py::_apply_error_bounds`, from line 188:

- +12 `kappa = 6.0 if cplx else 1.0`.
- +13 `w1 = w + 1 if scale is not None else w` — the branch that decides the divisor's index.
- +14 `d = float(sub_down(1.0, gamma_dot_up(w1, False)))` — "≤ 1 − γ_{w'}", divisor rounded down (safe).
- +15–17 `scale is None` branch: `rel = gamma_dot_up(w, cplx)`; `a = mul_up(kappa*w, add_up(1.0, gamma_dot_up(w,
  False)))` — Lemma V.
- +18–21 `scale is not None` branch: `rel = mul_up(scale, gamma_dot_up(w + 2, cplx))` — "≥ s γ̇_{w+2}", the constant of
  C-07b's Lemma 7; `a = add_up(mul_up(mul_up(mul_up(scale, 1.0 + 4*U), kappa*w1), add_up(1.0, gamma_dot_up(w, False))),
  kappa)` — Lemma W's count of underflowing products.
- +22–24 `a = add_up(div_up(mul_up(rel, float(w1)), d), a)` — the shortfall of the computed |B|m, with the comment
  naming Lemma V.
- +25 `t_add = umin_term(mul_up(nextafter(sqrt(n), inf), a))` — the additive term, one per column; `sqrt(n)` rounded up
  before use, which is the safe direction for an ℓ₂ bound over n components.
- +27–34 per column: `m = modulus_up(Z[:, i])`; `t = absB @ m`; `t = t + shift_abs * m` when shifted; `v = div_up(
  mul_up(t, rel), d)`; `b = add_up(norm2_upper(v), t_add)`; `out[i] = b if isfinite(b) else inf`.

So the three clauses of (γ) check out against the code: "every operation one step up" (every helper is a directed one),
"divide by 1 − γ_{w+1}" (true of the shifted branch, `w1 = w + 1`; the unshifted branch uses `w1 = w` — the remark of
(γ) above), "add a term for the products that underflow at each step" (`t_add` per column, `ULP_MIN` in `bound`), and
the b_j formula (line +133–135, matched above).

Lemma 5 (a) in any range — `_gershgorin` is not given; this leg assumes only its specification as the statement gives
it (upper moduli by `abs_up`, row sums in any order, R̄_i = up(ρ_i/(1 − γ_w)), ends `sub_down`/`add_up`). The
correction's claim about it is derived above from that specification alone.

The gate — `_chebyshev_moments` +54–58 `gr = guard_range_findings(n=n, w=max(max_nnz_per_row(H), max_nnz_per_row(O)),
where="certified_chebyshev_moments")` with the comment "Lemmas V, W and M5: n, w <= 2^26", and +59–65 the
`FP_GUARD_RANGE` INCONCLUSIVE; +66–75 the `underflow_scan` over `cluster.vectors`, `H.entries`, `O.entries` and the
`UNDERFLOW_RISK` INCONCLUSIVE. These are the "gate of the code" of the changed section-3 paragraph.

### Findings

**F1 (remark, wording). "divide by 1 − γ_{w+1}" describes one of the two branches of `_apply_error_bounds`.** The
sentence (γ) of the changed Lemma-7 paragraph names a single divisor, but the code uses `w1 = w + 1` only when `scale
is not None` (the three-term recurrence) and `w1 = w` when `scale is None` (the application of O to form ŷ = fl(Ox),
line +95 of `_chebyshev_moments`). Exact instance: a real-data call with w = wO = 3 and `scale=None` gives
`w1 = 3`, `d = sub_down(1.0, gamma_dot_up(3, False))`, i.e. a divisor 1 − γ̇_3, whereas the sentence names 1 − γ_{w+1}
= 1 − γ_4. No bound is lowered by this — the unshifted branch is Lemma V's, whose divisor is Lemma V's business — but
the sentence read uniformly misdescribes that branch. Counterexample: none (no bound falls below the exact quantity).

**F2 (remark, wording). "bounds declared by the caller" is symmetric in ℓ and h, but only ℓ has a proved path.** In
`_chebyshev_moments` the key `declared_bounds["upper"]` is set from `spectrum_upper` unconditionally
(`None if spectrum_upper is None else float(spectrum_upper)`), and there is no `proved_upper_source` parameter in the
signature of `_chebyshev_moments` or of `certified_chebyshev_moments`. Exact instance: a call with
`spectrum_upper=1.0` and a certificate-derived `proved_lower_source` records
`declared_bounds = {"lower": None, "upper": 1.0}` and `proved_bounds = {"lower": …, "source": …}`; the upper bound is
recorded as declared, which is the conservative label and agrees with the clause's "otherwise bounds declared by the
caller, which the code records as not checked". Counterexample: none.

**F3 (remark, scope). The changed text moves this document's load-bearing content for the computed interval into
`moments_underflow.md`.** After the change, no bound reported by `_chebyshev_moments` is established by any statement
of C-07b: Lemma 7's display is explicitly not what the code evaluates (clause β), and the computed interval is Lemma
M5's (clause δ). The statements of C-07b that remain load-bearing for the *code* are Lemma 5 (a), (b), (c) and
Proposition 3 with Lemma 8. This is a correct description of the dependency and is what the text says; it is recorded
as a finding only because it means the present section can give no self-contained verdict on the computed interval.
Counterexample: none.

**F4 (remark, hypothesis of Lemma 6's constant). `On` is an infinity-norm upper bound used where ‖O‖₂ is wanted.**
`rec["operator"]["O_norm_upper"] = float(inf_norm_upper(O))` (line 172+40) and `proj` multiplies by `On` twice, while
Lemma 6's bound is (2s + η)‖O‖₂². For a general (non-Hermitian) O, ‖O‖₂ ≤ √(‖O‖₁‖O‖_∞), not ‖O‖_∞. Exact instance:
O = [[1, 1], [0, 0]] has ‖O‖_∞ = 2 and ‖O‖₂ = √2 < 2, so the bound holds here; but O = [[1, 0], [1, 0]] has ‖O‖_∞ = 1
and ‖O‖₂ = √2 > 1, so ‖O‖₂ ≤ ‖O‖_∞ fails for that O. Whether this can arise depends on what O is required to be
(the record calls it "the stored matrices H and O" and the cluster record's O is the overlap/metric matrix, Hermitian
positive definite, for which ‖O‖₂ ≤ ‖O‖_∞ holds); this leg cannot settle it from the given material and records it as
an open hypothesis of Lemma 6 as mapped, not as a counterexample to a changed passage. The changed passages do not
touch it. Counterexample: none within the changed parts.

**F5 (remark on the removed open item). The removal of "an upward step for every product, or a derivation from the
additive terms of INT-05, is an open item" is consistent with the code, which now takes an upward step at every
operation.** Exact instance of the upward steps for the three named products: fl(Ox) at line +94–95 with `e_y` from
`_apply_error_bounds`; the iterates at +108–117 with `eps`/`delta` from the same; the products of b_j at +129–135, all
through `add_up`/`mul_up`/`div_up` with the trailing `ULP_MIN`. Counterexample: none.

**F6 (no finding). The arithmetic identity of the E_j recurrence.** E_j − E_{j−1} = Σ_{l≤j} δ_l, verified above by a
direct computation, so S_j = up(S_{j−1} + δ_j), E_j = up(E_{j−1} + S_j) computes an upper bound on Σ_l (j − l + 1)δ_l
by induction, each step upward. Counterexample: none.

**F7 (no finding). The additive-term-free addition of Lemma 5 (a) in any range.** Derived above: for binary64 a, b with
a + b finite, fl(a + b) = (a + b)(1 + δ), |δ| ≤ u, with no additive term, because a subnormal exact sum of two binary64
numbers is itself a binary64 number. Exact instance at the edge: a = b = 2⁻¹⁰⁷⁴ gives a + b = 2⁻¹⁰⁷³, a binary64
subnormal, fl exact, δ = 0. Counterexample: none.

### Verdict

- **Lemma 5 (b), provenance clause (changed): AGREES-WITH-REMARKS.** The 'lowest'-claim branch follows from Corollary 5
  of `cor5_pairing.md` as cited, with the gating conditions and the outward rounding all present in
  `_lowest_lower_bound`; the declared branch is recorded as not checked, as the clause says. Remark F2 (the clause
  reads symmetrically in ℓ and h, while only ℓ has a proved path; the asymmetry is in the conservative direction).
- **Lemma 7, the paragraph after the display (changed): AGREES-WITH-REMARKS.** Clause (α) is the old assertion with its
  hypothesis made explicit and is correct under that hypothesis; clauses (β) and (δ) correctly describe the code and
  the division of labour; clause (γ)'s b_j formula matches line +133–135 of `_chebyshev_moments` exactly. Remark F1
  (the named divisor 1 − γ_{w+1} is the shifted branch's; the unshifted branch uses 1 − γ̇_w) and remark F3 (after the
  change, the computed interval is established only by the cited Lemma M5, not by this document).
- **Lemma 7, the opening remark of the proof (changed): AGREES.** It is the same scoping remark as (β) and is
  consistent with it and with the code; the remainder of the quoted proof is the old text re-wrapped, with the step
  γ̇_{w+1} + u(1 + γ̇_{w+1}) ≤ γ̇_{w+2} re-derived here in both the real and the complex case.
- **Section 3, the paragraph replacing "stays UNVERIFIED" (changed): AGREES-WITH-REMARKS.** Its three checkable
  assertions (Lemma 7 is the relative part; the code is structured not to rest on the no-underflow hypotheses; the scan
  remains a gate) all hold against the code. Remark: the assertion that the recorded observations "are instances of
  Lemma M5" and the removal of the open item are sound only on the strength of the cited Lemma M5, which this leg does
  not re-derive (F3, F5).
- **Section 3, the correction paragraph (reworded): AGREES.** Its one independently checkable new claim — that Lemma 5
  (a) holds in any range, because a sum of non-negative binary64 numbers carries no additive term — is derived here
  from the standard model with gradual underflow and the representability of a subnormal exact sum (F7), and the rest
  restates the correction with the open item marked closed.
- **Lemma 5 (a), (c), Lemma 6, Proposition 3, Corollary, Lemma 8 (downstream, unchanged): AGREES-WITH-REMARKS.** Their
  statements and the steps that use the changed parts go through unchanged: the intersection and the exact rational
  map of (c) are sound on the lo supplied by the changed clause of (b); Proposition 3 needs only τ_j ∈ [τ_j^lo,
  τ_j^hi], whose source the change relabels without altering the logical form; the outward `nextafter` ends are
  verified. Remark F4 (‖O‖₂ ≤ `inf_norm_upper(O)` is an unstated hypothesis of Lemma 6 as mapped, untouched by the
  change).

**Verdict: AGREES-WITH-REMARKS — every changed passage of round 17b is established against the code at 24b72fa, with
the one independently checkable new claim (Lemma 5 (a) in any range) re-derived here and the Corollary-5 and Lemma-W /
Lemma-M5 citations taken as given; the remarks are the wording of the divisor clause (F1), the ℓ/h asymmetry of the
provenance clause (F2), and the fact that after the change this document no longer establishes the computed interval
itself (F3).**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived Lemma 5, e_j = sum U_{j-l}(A) f_l, positivity of the measure, the sign conditions at xi and xi = -1, and Lemma 8 (floors only lower the coefficients); `_split`, `_bernstein_int`, `_bound_from` and the envelope match. Tested: 15 energies on 3 diagonal operators against the exact distribution, one energy on an eigenvalue: 0 violations. No findings.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES |
| ab7d1d7 | AGREES |

The reading at ab7d1d7 compared the text word by word with the content read before; only labels and sentences about closed open items differ.

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Sections 1-3 re-derived in full: the candidate polynomial and its nodes enter only through integers D that `_prove_majorant` must prove and `_bound_from` then evaluates exactly, so the new `_gauss_nodes` cannot affect validity (123 energies, 83 of them with random nodes or polynomials injected, 0 violations; 936 accepted proofs, 0 false on exact test points); remark: section 3 lists two kinds of free nodes and omits the new Gauss nodes, which the record labels "radau-hermite".

| content of commit | verdict |
|---|---|
| 33c1719 | AGREES-WITH-REMARKS |
| d854f86 | AGREES |

The remark at 33c1719 was a kind of free nodes that section 3 did not name.
