# E-05 Variational certificates for non-ED states: Rayleigh upper bound, existence radius, Temple lower bound

Notation as in `docs/theory.md`: H Hermitian n × n with eigenvalues λ₁ ≤ λ₂ ≤ … ≤ λ_n; ψ ≠ 0 a stored vector (the trial
state); θ = ⟨ψ, Hψ⟩/⟨ψ, ψ⟩ its Rayleigh quotient; r = ‖Hψ − θψ‖/‖ψ‖ its residual (so r² = ⟨ψ, H²ψ⟩/⟨ψ, ψ⟩ − θ², the
energy variance); u = 2⁻⁵³, γ_m = mu/(1 − mu), γ̇_m = `fp.gamma_dot(m)` (γ_m for real data, 2γ_{m+4} for complex data);
w the rounding count of a row of H (`adapter.width`: the largest number of nonzeros in a row of a stored H; for a
matrix-free operator W − 2 of `D-02_matrix-free.md`, which can exceed the nonzeros of a row). When the operator is
built from a spec, H_ref is the floating-point build, H_spec the operator the spec defines, and σ ≥ ‖H_ref − H_spec‖₂
the model shift (`certify._builder_shift`, `docs/proofs/appA_model-shift.md`). ‖·‖ is the Euclidean norm of a vector
and the spectral norm of a matrix.

## 1 Statement

**Lemma 1 (Rayleigh–Ritz; e.g. Parlett 1998, Thm 1.3.2 / Horn & Johnson 2013, Thm 4.2.2).** λ₁ ≤ θ ≤ λ_n for every
ψ ≠ 0. No hypothesis on ψ.

**Lemma 2 (Theorem 1 at the Rayleigh quotient).** Some eigenvalue λ_j of H satisfies |λ_j − θ| ≤ r. Moreover
r² = ⟨ψ, H²ψ⟩/⟨ψ, ψ⟩ − θ².

**Proposition 1 (Temple 1928; Kato 1949, Lemma 1 / Parlett 1998, Thm 4.6.3).** Let ρ be a real number with
θ < ρ ≤ λ₂. Then

    λ₁ ≥ θ − r² / (ρ − θ).

If λ₁ = λ₂ no such ρ exists (θ ≥ λ₁ = λ₂ ≥ ρ contradicts θ < ρ); the statement is empty, not false. For the
two-level trial state ψ = cos a · v₁ + sin a · v₂ (v_i exact eigenvectors) and ρ = λ₂ the bound is an equality.

**Lemma 3 (floating-point enclosure of θ and r; `enclosure.rayleigh_interval`, `variational.certify_variational`).**
Let ŷ = fl(Hψ), N̂ and D̂ the values returned by `fp.exact_dot(ψ, ŷ)` and `fp.exact_dot(ψ, ψ)` with their error
bounds e_N, e_D (|N̂ − ⟨ψ, ŷ⟩| ≤ e_N, |D̂ − ⟨ψ, ψ⟩| ≤ e_D), and â = fl(|H||ψ|). Put

    E_N = e_N + γ̇_{w+2} · fl(|ψ|ᵀ â) · (1 + γ_{n+2}) / (1 − γ_{w+1}),   E_D = e_D,

both rounded up by the guard of `fp.up`. If D̂ − E_D > 0 then θ ∈ [θ_lo, θ_hi], where θ_lo, θ_hi are the minimum and
maximum of the four quotients (N̂ ∓ E_N)/(D̂ ± E_D), each then moved outward by a relative 8u (4u until review round
17b). With θ̂ = fl(N̂/D̂) and r̂ the Theorem 1 radius at θ̂ (`enclosure.residuals`,
`docs/proofs/thm1_fp-accounting.md`: r̂ ≥ ‖Hψ − θ̂ψ‖/‖ψ‖),

    r ≤ r_stored := up( r̂ + max(θ_hi − θ̂, θ̂ − θ_lo) ).

All of this is under the standard model with the no-underflow hypothesis for the entries of ψ and H (recorded;
`fp.underflow_scan` makes the statements INCONCLUSIVE with UNDERFLOW_RISK when an entry below 2⁻⁹⁰⁰ is found) and is
about the stored matrix. For a spec (model shift σ) the stored H_ref need not be Hermitian (its floating-point build is
Hermitian only up to rounding); θ above is then Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩, the quantity the code encloses, and (i)–(iv)
hold unchanged. The statements are about the Hermitian H_spec: λ₁(H_spec) ≤ θ_hi + σ; some eigenvalue of H_spec lies in
[θ_lo − r_stored − σ, θ_hi + r_stored + σ]; and if θ_hi < ρ − σ, with ρ ≤ λ₂(H_spec),

    λ₁(H_spec) ≥ θ_lo − r² / (ρ − σ − θ_hi) − σ   for any r ≥ r_stored + σ.

(Before 2026-12-03 the last line read "for any r ≥ r_stored", proved through eigenvalues of H_ref; section 2, (v). The
code has always used r = r_stored + σ.)

**Lemma 4 (MPS contraction; `variational.state_from_mps`).** Let A⁽¹⁾, …, A⁽ᴸ⁾ be the tensors of an open-boundary
MPS (A⁽ʲ⁾ of shape D_{j−1} × d_j × D_j, D₀ = D_L = 1), ψ the exact vector ψ[s₁…s_L] = A⁽¹⁾[s₁]⋯A⁽ᴸ⁾[s_L] and ψ̂ the
left-to-right floating-point contraction T̂₁ = A⁽¹⁾[0], T̂_j = fl(T̂_{j−1} A⁽ʲ⁾) (each entry an inner product of
length D_{j−1}). Then, entrywise,

    |ψ̂ − ψ| ≤ c_L · |A⁽¹⁾|⋯|A⁽ᴸ⁾| + Z_L,   c_L = ∏_{j=2}^{L} (1 + g_j) − 1 ≤ γ_M,   g_j = γ̇_{D_{j−1}},

where Z₁ = 0 and Z_j = Z_{j−1}|A⁽ʲ⁾|(1 + g_j) + 2.1 D_{j−1}·2⁻¹⁰⁷⁴ is what products that underflow can add (0 when none does),
with M = Σ_{j≥2} D_{j−1} for real data and Σ_{j≥2} 2(D_{j−1} + 4) for complex data, so
‖ψ̂ − ψ‖ ≤ e := `norm2_upper`(up(γ_M) · P̂/(1 − γ_M) + 2Ẑ), where P̂ = fl(|A⁽¹⁾|⋯|A⁽ᴸ⁾|) and Ẑ_j = fl(Ẑ_{j−1}|A⁽ʲ⁾|)(1 + 8g_j) + 8D_{j−1}·2⁻¹⁰⁷⁴.

**Lemma 5 (Rayleigh quotient of the source state).** If ‖ψ − ψ̂‖ ≤ e < ‖ψ̂‖ then

    |θ(ψ) − θ(ψ̂)| ≤ ( 2 r(ψ̂) ‖ψ̂‖ e + (‖H‖ + |θ(ψ̂)|) e² ) / (‖ψ̂‖ − e)².

The certified statements V1–V3 are about the contracted vector ψ̂ as stored (Lemma 1 needs no hypothesis on the
vector, so ψ̂ is a legitimate trial state in its own right); Lemma 5 is recorded as information about the source MPS.

**Statements of the record** (`certify_ed.variational`, schema `certify-ed/variational/1.0`): V1 λ₁ ≤ θ_hi (+σ),
CERTIFIED unconditionally; V2 an eigenvalue in [θ_lo − r, θ_hi + r], CERTIFIED; V3 the Temple bound, with status
CERTIFIED when ρ is a certified lower bound on λ₂ read from a certificate of a 'lowest' claim on the same operator,
which the code checks (since review round 17c): the same matrix hash for a stored matrix, the same spec hash, a
recorded dimension equal to that of the whole space of the spec and radii that refer to the declared model for an
operator built from a spec, no sector block, and S1 of the certificate CERTIFIED where its radii refer to the declared
model (second smallest lower endpoint of its S2 enclosures when k ≥ 2 — two distinct eigenvalues lie in two distinct
enclosures, Corollary 5 — or S3's `next_eigenvalue_lower_bound` when k = 1), and status CERTIFIED_UNDER_HYPOTHESIS
with the named hypothesis `declared_gap` (ρ ≤ λ₂, the producer's source text) when the producer declares a gap and no
usable certificate is given, and status NOT_CHECKED (reason code NEEDS_DEPENDENCY, no bound) when neither is given; V4
producer-declared stochastic estimates, status DECLARED (reason code DECLARED_ESTIMATE), nothing rests on them.

**Complex data (Assumption C).** For complex data the constants γ̇ of `fp.gamma_dot` assume that the sparse and BLAS
kernels form and round each complex product before they add it (Assumption C of `docs/proofs/labels_underflow.md`,
hypothesis H-cdot of section 2); the library does not check the order of evaluation, and a kernel that added the real
products of different terms in one running sum would need √2γ_{2m} for m terms instead.

## 2 Proof

**Lemma 1.** Expand ψ = Σ c_j v_j in an orthonormal eigenbasis: θ = Σ λ_j |c_j|² / Σ |c_j|², a convex combination of
the eigenvalues, hence in [λ₁, λ_n]. ∎

**Lemma 2.** Theorem 1 (`docs/theory.md` §2) with μ = θ. For the variance identity: ‖Hψ − θψ‖² = ⟨ψ, H²ψ⟩ −
2θ⟨ψ, Hψ⟩ + θ²⟨ψ, ψ⟩ = ⟨ψ, H²ψ⟩ − θ²⟨ψ, ψ⟩ because ⟨ψ, Hψ⟩ = θ⟨ψ, ψ⟩; divide by ⟨ψ, ψ⟩. ∎

**Proposition 1.** Every eigenvalue λ_j satisfies (λ_j − λ₁)(λ_j − ρ) ≥ 0: for j = 1 the first factor is 0; for j ≥ 2,
λ_j ≥ λ₂ ≥ ρ and λ_j ≥ λ₁, so both factors are ≥ 0. Hence the Hermitian operator (H − λ₁)(H − ρ) is positive
semidefinite and ⟨ψ, (H − λ₁)(H − ρ)ψ⟩ ≥ 0, i.e. ⟨ψ, H²ψ⟩ − (λ₁ + ρ)⟨ψ, Hψ⟩ + λ₁ρ⟨ψ, ψ⟩ ≥ 0. Dividing by ⟨ψ, ψ⟩ and
using Lemma 2: r² + θ² − (λ₁ + ρ)θ + λ₁ρ ≥ 0, i.e. λ₁(ρ − θ) ≥ ρθ − θ² − r² = θ(ρ − θ) − r². Since ρ − θ > 0, λ₁ ≥ θ −
r²/(ρ − θ). Equality case: for ψ = cos a · v₁ + sin a · v₂ only j = 1, 2 carry weight and (λ_j − λ₁)(λ_j − λ₂) = 0 for
both, so the inequality is an equality when ρ = λ₂. ∎

**Lemma 3.** (i) *Numerator.* ⟨ψ, Hψ⟩ = ⟨ψ, ŷ⟩ + ⟨ψ, Hψ − ŷ⟩. Each entry of ŷ is an inner product of at most w terms,
so |ŷ − Hψ| ≤ γ̇_w |H||ψ| entrywise (Higham 2002, eq. (3.5); the complex constant of `gamma_dot` dominates the
√2γ_{w+1} of §3.6 under hypothesis H-cdot below), hence |⟨ψ, Hψ − ŷ⟩| ≤ |ψ|ᵀ γ̇_w |H||ψ|. The computed â = fl(|H||ψ|)
has non-negative entries, each an inner product of at most w non-negative terms, so |H||ψ| ≤ â/(1 − γ_w) ≤ â/(1 −
γ_{w+1}); the computed fl(|ψ|ᵀ â) of non-negative numbers satisfies |ψ|ᵀâ ≤ fl(|ψ|ᵀâ)/(1 − γ_n) ≤ fl(|ψ|ᵀâ)(1 +
γ_{n+2}) (since 1/(1 − γ_n) = 1 + nu/(1 − 2nu) ≤ 1 + γ_{n+2}). γ̇_w ≤ γ̇_{w+2}. Together |⟨ψ, Hψ⟩ − N̂| ≤ e_N +
γ̇_{w+2} fl(|ψ|ᵀâ)(1 + γ_{n+2})/(1 − γ_{w+1}) = E_N before the guard; the guard (1 + 8u) of `fp.up` covers the four
roundings of its last line (the two products, the rounding of 1 + γ_{n+2} and the sum; (1 + u)⁴ ≤ 1 + 8u). The other
roundings of the line (the division of each entry of â by the rounded 1 − γ_{w+1}, two roundings, and the rounding to
nearest of γ_{w+1} and of γ̇_{w+2} by `fp.gamma` and `fp.gamma_dot`) are carried by the spare indices: the error needs
γ̇_w and |H||ψ| ≤ â/(1 − γ_w), where the code uses γ̇_{w+2} and 1 − γ_{w+1}, and γ̇_{w+2}/γ̇_w ≥ 1 + 2/(w + 6) > 1 +
2⁻²⁶ for w ≤ 2²⁶ (real and complex constants alike), far above the at most six further relative errors u (review round
17b, reviewer C). (ii) *Denominator.* |⟨ψ, ψ⟩ − D̂| ≤ e_D by the contract of `exact_dot`. (iii) *Quotient.* θ = ⟨ψ,
Hψ⟩/⟨ψ, ψ⟩ with numerator in [N̂ − E_N, N̂ + E_N] and denominator in [D̂ − E_D, D̂ + E_D] ⊂ (0, ∞) (when H is not
Hermitian the code takes N̂ as the real part of the value of `exact_dot`, and |Re a − Re b| ≤ |a − b|, so the same
intervals enclose Re⟨ψ, Hψ⟩): the quotient is monotone in each argument on these intervals (the numerator interval may
contain 0, which is why both signs are tried), so its range is between the smallest and the largest of the four corner
quotients. Each corner is formed with three roundings (the sum or difference in the numerator, the one in the
denominator, and the division), so the exact corner q and the computed q̂ satisfy q = q̂(1 + β)/((1 + α)(1 + δ)) with
|α|, |β|, |δ| ≤ u, |q − q̂| ≤ ((1 + u)/(1 − u)² − 1)|q̂| < 3.01u|q̂|. The outward step is a relative 8u (since review
round 17b; 4u before, whose margin over the three roundings was of second order only, reviewer C): |lo|·8u is exact (a
scaling by a power of two) and the subtraction rounds once, so the stepped end is at most (1 − 8u)(1 + u)lo < (1 −
3.01u)lo for lo > 0 and at most (1 + 8u)(1 − u)lo < (1 + 3.01u)lo for lo < 0 (the step away from zero, as required by
the sign of the correction), below every exact corner; the upper end likewise. (iv) *Residual.* For the exact θ, ‖Hψ −
θψ‖ ≤ ‖Hψ − θ̂ψ‖ + |θ − θ̂|‖ψ‖, so r ≤ r̂ + |θ − θ̂| ≤ r̂ + max(θ_hi − θ̂, θ̂ − θ_lo) because θ ∈ [θ_lo, θ_hi] and θ̂ ∈
[θ_lo, θ_hi] as well (θ̂ = fl(N̂/D̂) lies within a relative u of N̂/D̂, which lies between the corners); one addition
and the guard of `up` cover the roundings. (v) *Model shift.* No eigenvalue statement is made about H_ref, which need
not be Hermitian (the independent re-derivation found a boson chain with complex hopping whose build has an
anti-Hermitian part of 1.1·10⁻¹⁶); the proof works with the Hermitian H_spec. Let Δ = H_spec − H_ref (‖Δ‖ ≤ σ), θ_r =
Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ ∈ [θ_lo, θ_hi] by (i)–(iii), and θ_s = ⟨ψ, H_specψ⟩/⟨ψ, ψ⟩, which is real. θ_s − θ_r = Re⟨ψ,
Δψ⟩/⟨ψ, ψ⟩, so |θ_s − θ_r| ≤ σ and θ_s ∈ [θ_lo − σ, θ_hi + σ]. V1: Lemma 1 for H_spec, λ₁(H_spec) ≤ θ_s ≤ θ_hi + σ.
Residual: θ̂ ∈ [θ_lo, θ_hi] by (iv), and ‖H_specψ − θ̂ψ‖ ≤ ‖H_refψ − θ̂ψ‖ + ‖Δψ‖ ≤ (r̂ + σ)‖ψ‖. V2: Theorem 1 for
H_spec at μ = θ̂ gives an eigenvalue of H_spec within r̂ + σ of θ̂, hence in [θ_lo − r_stored − σ, θ_hi + r_stored + σ]
(r̂ ≤ r_stored). V3: for Hermitian H_spec and real μ, ‖H_specψ − μψ‖² = ‖H_specψ − θ_sψ‖² + (μ − θ_s)²‖ψ‖², so the
residual r_s := ‖H_specψ − θ_sψ‖/‖ψ‖ is at most the value at μ = θ̂: r_s ≤ r̂ + σ ≤ r_stored + σ ≤ r. If θ_hi < ρ − σ
then θ_s ≤ θ_hi + σ < ρ ≤ λ₂(H_spec), and Proposition 1 for H_spec gives λ₁(H_spec) ≥ θ_s − r_s²/(ρ − θ_s) ≥ θ_s −
r²/(ρ − θ_s). The function θ ↦ θ − r²/(ρ − θ) is concave on (−∞, ρ), so its minimum over [θ_lo − σ, θ_hi + σ] is at an
endpoint, and both endpoint values are at least (θ_lo − σ) − r²/(ρ − θ_hi − σ) (the smallest first term with the
largest subtracted term), which is θ_lo − r²/(ρ − σ − θ_hi) − σ. ∎ The earlier proof applied Weyl's inequality, Lemma 2
and Proposition 1 to H_ref, which presupposes that H_ref is Hermitian; it is valid for a Hermitian build and gave the
statement with r ≥ r_stored. The recorded bounds are the same under both proofs, because the code uses r = r_stored + σ
for V2 and V3.

**Lemma 4.** Induction on j with P_j := |A⁽¹⁾|⋯|A⁽ʲ⁾| (entrywise absolute values) and the claim |T̂_j − T_j| ≤ c_j P_j,
c₁ = 0 (the first tensor is stored, not computed). Step: each entry of fl(T̂_{j−1}A⁽ʲ⁾) is an inner product of D_{j−1}
stored numbers, so fl(T̂_{j−1}A⁽ʲ⁾) = T̂_{j−1}A⁽ʲ⁾ + F with |F| ≤ g_j |T̂_{j−1}||A⁽ʲ⁾| (Higham eq. (3.5) and
`gamma_dot` for complex data, under H-cdot). Then |T̂_j − T_j| ≤ |T̂_{j−1} − T_{j−1}||A⁽ʲ⁾| + g_j(|T_{j−1}| + |T̂_{j−1}
− T_{j−1}|)|A⁽ʲ⁾| ≤ (c_{j−1} + g_j(1 + c_{j−1})) P_j = ((1 + c_{j−1})(1 + g_j) − 1) P_j, using |T_{j−1}| ≤ P_{j−1} and
|T_{j−1}||A| ≤ P_j. The computed P̂ (non-negative inner products, D_{j−1} terms per step) satisfies P_L ≤ P̂/∏(1 −
γ_{D_{j−1}}) ≤ P̂/(1 − γ_M). Both products of factors use Higham 2002, Lemma 3.3: ∏(1 + γ_{a_j}) ≤ 1 + γ_{Σa_j} (so c_L
≤ γ_M with a_j = D_{j−1} for real data), and for complex data 1 + 2γ_{a+4} ≤ (1 + γ_{a+4})² ≤ 1 + γ_{2(a+4)} (so a_j =
2(D_{j−1} + 4); the real P̂ needs only the real constants, so M overstates there). γ_M = Mu/(1 − Mu) is computed with
two roundings (Mu is exact), 1 − γ_M with one, the division and the product with one each: five roundings, covered by
the guard (1 + 8u) of `fp.up` applied to γ_M together with the (1 + 8u) guard inside `norm2_upper` ((1 + u)⁵ ≤ (1 +
8u)). Hence ‖ψ̂ − ψ‖₂ ≤ ‖γ_M P_L[:, 0]‖₂ ≤ `norm2_upper`(computed entrywise bound) when no product underflows.
*Underflow.* A real product that underflows has an absolute error of at most 2⁻¹⁰⁷⁵, additions have none, and an entry of step j has at most
4D_{j−1} real products, so F gains at most 2D_{j−1}(1 + γ)·2⁻¹⁰⁷⁴ per entry; the induction with the additional part Z_j gives Z_j ≤
Z_{j−1}|A⁽ʲ⁾|(1 + g_j) + 2.1D_{j−1}·2⁻¹⁰⁷⁴. The computed P̂ can be low by W_j ≤ W_{j−1}|A⁽ʲ⁾| + 0.6D_{j−1}·2⁻¹⁰⁷⁴, which enters multiplied by
γ_M/(1 − γ_M) ≤ 1. So Z_L + W_L obeys the recursion with 2.7D_{j−1} units. The code multiplies fl(Ẑ|A|) by 1 + 8g_j with at most four roundings of relative
size, so the product is at least (Ẑ|A|)(1 − γ_{D_{j−1}})(1 + 8g_j)(1 − 4u) − D_{j−1}·2⁻¹⁰⁷⁴. As γ_{D_{j−1}} ≤ g_j and u ≤ g_j, (1 − γ)(1 + 8g_j)(1 − 4u) ≥
(1 + 8g_j)(1 − 5g_j) = 1 + 3g_j − 40g_j² ≥ 1 + g_j for g_j ≤ 1/20, which D_{j−1} ≤ 2²⁶ guarantees. So Ẑ grows by at least the factor 1 + g_j, and its constant 8D_{j−1} exceeds 2.7D_{j−1} + D_{j−1} and the
rounding of the constant to the grid. Hence Ẑ_L ≥ Z_L + W_L; the factor 2 covers the last two sums. An overflow makes e = +∞. ∎

Hypothesis H-cdot (Lemmas 3 and 4). For complex data the inner products rest on the model of Higham 2002 §3.6
(hypothesis H-cdot on the sparse and BLAS kernels): each complex product is formed and rounded before it is added, with
relative error at most √2γ₂ (Lemma 3.5; 2u when fused), and each complex addition has relative error at most u; the
error of m terms is then at most (1 + √2γ₂)(1 + γ_{m−1}) − 1 ≤ √2γ_{m+1} ≤ 2γ_{m+4} times the sum of their moduli
(Lemma 3.3). A kernel that added the real products of different terms in one running sum would be outside H-cdot; its
constant would be √2γ_{2m}.

**Lemma 5.** Write ψ = ψ̂ + d with ‖d‖ ≤ e, θ̂ = θ(ψ̂). Then θ(ψ) − θ̂ = ⟨ψ, (H − θ̂)ψ⟩/⟨ψ, ψ⟩ and ⟨ψ, (H − θ̂)ψ⟩ =
⟨ψ̂, (H − θ̂)ψ̂⟩ + 2 Re⟨d, (H − θ̂)ψ̂⟩ + ⟨d, (H − θ̂)d⟩, whose first term vanishes by the definition of θ̂.
Cauchy–Schwarz: |2 Re⟨d, (H − θ̂)ψ̂⟩| ≤ 2e‖(H − θ̂)ψ̂‖ = 2e r(ψ̂)‖ψ̂‖ and |⟨d, (H − θ̂)d⟩| ≤ (‖H‖ + |θ̂|)e². The
denominator satisfies ‖ψ‖ ≥ ‖ψ̂‖ − e > 0. ∎

**Statement V3 from a certificate (ρ certified).** For a 'lowest' claim with S2 and S3 CERTIFIED, the k claimed
enclosures contain k distinct eigenvalues (Corollary 5) and no other eigenvalue lies below the certified count
threshold, so {λ₁, …, λ_k} are the eigenvalues in the enclosures. If k ≥ 2, λ₁ and λ₂ lie in two distinct enclosures
I_a, I_b, so λ₂ ≥ max(lo_a, lo_b) ≥ the second smallest lower endpoint. If k = 1, λ₂ ≥ `next_eigenvalue_lower_bound`
is S3's gap statement. The certificate's radii already contain its model shift (`radius_refers_to`), so ρ bounds λ₂ of
the operator the certificate refers to, and the code accepts the certificate only when that operator is the operator
of the record (since review round 17c; before, only the spec hash and the dimension were compared, and a certificate
of another stored matrix of the same dimension gave V3 CERTIFIED with a false bound, reviewers A and C): for a stored
matrix A the certificate must record the same `matrix_sha256`; when its radii refer to the declared model they enclose
the eigenvalues of H_spec with ‖A − H_spec‖₂ at most its model shift ε (the bound its S1 certifies, Theorem A4 of
appA_model-shift.md; the code requires S1 CERTIFIED, so a model shift that S1 does not certify is not used), so λ₂(A)
≥ λ₂(H_spec) − ε (Weyl) and the code takes ρ − ε rounded down; for an operator built from a spec the certificate must
have the same spec hash, record the dimension `spec.dim` of the whole space of the spec (a certificate that does not
record its dimension is refused, so that no block of the same spec qualifies) and refer to the declared model with S1
CERTIFIED, and then ρ bounds λ₂(H_spec), the operator of Proposition 1. A certificate of a sector block is refused. ∎

**Correction (2026-11-18), complex moduli in Lemmas 3 and 4; UNVERIFIED (D-12).** Lemma 3 (i) uses
|H||ψ| ≤ â/(1 − γ_w) and bounds |ψ|ᵀâ through the computed dot, and Lemma 4 uses P_L ≤ P̂/(1 − γ_M). Both steps take
the computed moduli as exact, or at least as upper bounds. For complex data the code took them from `numpy.abs`, whose
error is not bounded (2.47u below |z| on the reference host, `docs/proofs/fp_modulus-up.md`). Since 3.3.0.dev0
`enclosure.rayleigh_interval` and `variational.state_from_mps` take them from `fp.modulus_up` and `fp.abs_up`
(≥ the exact moduli, Lemma M there), so both steps hold as written for complex data, with the constants γ_{w+1},
γ_{n+2} and γ_M. No constant changes. The guard of E_N still covers its four roundings, and the division keeps
its spare count (γ_w ≤ γ_{w+1}).

## 3 Where the code implements it

`certify_ed/variational.py` (line numbers at the evidence commit of section 6):

* Lemma 3 (i)–(iv): `enclosure.rayleigh_interval` (enclosure.py lines 817–867; E_N at 847, E_D at 848, the four
  corners 856–857, the outward 8u at 862–863, r̂ from `residuals` at 865; N̂ and D̂ from `fp.exact_dot` at 834 and
  836), called at variational.py line 413 (only
  when the no-underflow scan at 400–412 found nothing); r_stored at 427 (`up`); r = r_stored + σ at 428 (`add_up`);
  the V1 upper bound at 429–430 (`add_up` with σ, then one `nextafter` outward); the V2 interval at 480
  (`sub_down`/`add_up` with r).
* Proposition 1 and Lemma 3 (v): `_temple` (509–563): ρ_eff = ρ − σ rounded down at 539, the hypothesis check
  θ_hi < ρ_eff at 542 (INCONCLUSIVE otherwise, never a bound), r² rounded up (+ ULP_MIN for a subnormal product) at
  548, the correction r²/(ρ_eff − θ_hi) rounded up at 549 (its denominator rounded down by `sub_down`), lower = θ_lo −
  correction rounded down at 550, − σ at 551–552, and a relative 8u step away from zero at 553. Status CERTIFIED only
  when `gap_from_certificate` (174–261: the operator identity at 197–229, the second smallest lower endpoint at 245,
  the k = 1 path at 250–255, the model shift subtracted at 256–258) returned a certified ρ; it receives the record's
  operator entry from `certify_variational` (call at 485–486); CERTIFIED_UNDER_HYPOTHESIS with `hypotheses =
  [{'name': 'declared_gap', ...}]` and the words "UNDER THE DECLARED HYPOTHESIS" in the summary otherwise; `_vstmt`
  asserts that a statement under hypothesis names one, and `schema.validate_record` rejects a record that does not.
* Lemma 4: `state_from_mps` (106–155): M accumulated at 146, γ_M at 151, the entrywise bound at 152 (`up(γ_M)`,
  division by 1 − γ_M), e at 153 (`norm2_upper`); SIZE_LIMIT above 2²² at 136–138. Lemma 5: lines 440–460 (`dth` at
  454, with `norm2_upper`/`norm2_lower` for ‖ψ̂‖ and the adapter's norm bound for ‖H‖; for a spec operator H is the
  floating-point build H_ref, not H_spec: `theta_source_vs_contracted` is an audit quantity, not a certified
  statement).
* Model shift σ: `certify._builder_shift`, called at variational.py line 326 (with `certify._NORMAL_MIN`, the
  threshold of its branch test); the no-underflow scan at 400–412 (state entries, operator entries or norm bound and
  σ); its findings make V1–V3 INCONCLUSIVE (UNDERFLOW_RISK) before any bound is formed (414–419).
* V4: lines 488–499, status DECLARED with reason code DECLARED_ESTIMATE (`scope.REASON_CODES`).

Rounding directions: every upper bound is rounded up (`up`, `add_up`, `nextafter(·, inf)`), the lower bound of V3
down (`sub_down`, the relative 8u step away from zero), the Temple denominator ρ_eff − θ_hi down (`sub_down`,
which makes the correction larger).

The statements and the proof also rely on these functions and module-level constants of the package: `fp.TINY_BOUND`,
`fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.abs_up`, `fp.div_up`, `fp.gamma`, `fp.gamma_dot`,
`fp.modulus_up`, `fp.mul_up`, `fp.underflow_scan`.

## 4 Computational verification

`docs/proofs/verify_E-05.py` (seed 20261030, `--cases 200`; exact rationals for θ and r², mpmath at 60 digits for
the eigenvalues). Run of 2026-10-30:

| part | what is compared | cases | violations |
|---|---|---:|---:|
| A | θ_lo ≤ θ_exact ≤ θ_hi (exact Fraction quotient of the stored data) and λ₁ ≤ the V1 upper bound; random Hermitian H (n = 2…6, real and complex, scales 10⁻³…10³), trial states random or ground state + perturbation 10⁻⁸…10⁻¹, vector scales 10⁻²…10² | 200 | 0 |
| B | r_impl² ≥ r_exact² = ⟨ψ, H²ψ⟩/⟨ψ, ψ⟩ − θ² (exact rational) and an eigenvalue inside the V2 interval | 200 | 0 |
| C | Temple with ρ = fl↓(λ₂) (hypothesis true): lower ≤ λ₁, or INCONCLUSIVE exactly when θ_hi ≥ ρ; adversarial: two-level mixtures (equality case: λ₁ − lower < 10⁻⁶(1 + |λ₁|)), trial states orthogonal to the ground state (INCONCLUSIVE with the θ < ρ message), **negative control** ρ = λ₃ > λ₂ declared on the two-level mixtures: the record stays CERTIFIED_UNDER_HYPOTHESIS, names `declared_gap`, and its bound exceeds λ₁ in 66/66 cases | 200 random + 198 adversarial | 0 |
| D | MPS contraction: ‖ψ̂ − ψ_exact‖² (exact rational contraction of the binary64 tensors, L = 2…5, D = 1…4, real and complex, scales 10⁻²…10²) ≤ e²; Lemma 5: \|θ(ψ) − θ(ψ̂)\| ≤ the recorded bound | 66 + 66 | 0 |
| E | tiny norms: entries ≈ 2⁻⁴⁵⁰ keep A–C valid; entries ≈ 2⁻⁶⁰⁰ (squares underflow) give NOT_CHECKED, never CERTIFIED; entries ≈ 2⁻⁹⁵⁰ are INCONCLUSIVE with UNDERFLOW_RISK | 30 adversarial | 0 |
| F (2026-12-03) | Lemma 3 (v): stored H_ref = H_spec + E with E not Hermitian (‖E‖₂ = 2⁻⁵²‖H_spec‖₂ or 10⁻⁸…10⁻²‖H_spec‖₂), σ ≥ ‖H_ref − H_spec‖₂ exactly; `rayleigh_interval` on H_ref and `_temple` with the code's r = r_stored + σ; V1, V2 and V3 against the exact eigenvalues of H_spec (ρ = λ₂(H_spec) rounded down); adversarial H_ref = H_spec ∓ σ₀I + E with ψ the ground state of H_spec; **negative controls**: V1 without + σ, the V2 radius without σ, V3 without the final − σ | 200 random + 132 adversarial | 0 |

Total: 666 random + 294 adversarial cases, 0 violations; negative control broken 66/66. Run of 2026-12-03 after the
completion of (v) (`--cases 200 --seed 20261203`, `docs/proofs/runs/verify_E-05_2026-12-03.txt`): A–E as before
(200 + 0, 200 + 0, 200 + 198, 66 + 66, 0 + 30), F 200 random + 132 adversarial; total 866 random + 426 adversarial
cases, 0 violations; negative controls broken 66/66 (false gap), 66/66 (V1 without + σ), 66/66 (V2 radius without σ),
66/66 (V3 without − σ).

Run after review round 17 (same options; record named in section 6): part F gains 66 adversarial cases with x in the
span of the two lowest eigenvectors of H_spec (where the Temple bound is an equality for H_spec) and the rank-one shift
E = −c(H_spec − θI)xxᴴ/‖x‖², which keeps the Rayleigh quotient, makes the stored residual (1 − c)r and σ = ‖E‖₂ = cr:
the stored residual understates the residual of H_spec by σ. A new negative control, V3 with r = r_stored and without
the final − σ, is broken in 66/66 of these cases; V3 with r = r_stored and the final − σ kept is not broken (0/66,
reported as informational: to first order in σ the final − σ covers the σ missing from r, so this single edit is not
expected to be detectable). Total 866 random + 492 adversarial cases, 0 violations.

Tests `tests/test_variational.py` cover the 8-site Heisenberg ring (V1 above λ₁, V3 under a declared gap and from a
certificate, the negative controls: false gap hypothesis, orthogonal state, mismatched certificate, tiny norms,
non-Hermitian operator, duplicate CI indices, MPS size limit), the adapters, the declared estimates, the record schema
and the CLI.

## 5 Analytic cross-check

1. *Exact eigenvector.* ψ = v₁ exactly: θ = λ₁, r = 0, V1 gives λ₁ ≤ λ₁ + rounding, V2 the interval [λ₁ − rounding,
   λ₁ + rounding], and Temple λ₁ ≥ λ₁ − 0 for any ρ ∈ (λ₁, λ₂]: the three statements collapse to the S2 enclosure of
   an exact eigenpair, as they must (the 8-site singlet in the tests: width ≈ 10⁻¹³).
2. *Two-level mixture.* ψ = cos a · v₁ + sin a · v₂, ρ = λ₂: θ = c²λ₁ + s²λ₂, r² = c²s²(λ₂ − λ₁)², ρ − θ = c²(λ₂ − λ₁), so
   θ − r²/(ρ − θ) = c²λ₁ + s²λ₂ − s²(λ₂ − λ₁) = λ₁: Temple is attained (part C, 66 cases to 10⁻⁶ of the floating-point
   slack) and cannot be improved without further hypotheses.
3. *Kato–Temple of the code (Theorem 3).* For an isolating interval (α, β) around λ_j, `enclosure.kato_temple` gives
   λ_j ≥ θ − r²/(β − θ): with j = 1 and β = λ₂ (α = −∞) this is Proposition 1 — the S2 sharpening and the variational
   lower bound are the same inequality, the former with β certified by S3, the latter with ρ declared or read from a
   certificate.
4. *First-order perturbation.* For ψ = v₁ + εd (d ⊥ v₁, ‖d‖ = 1): θ − λ₁ = ε²(⟨d, Hd⟩ − λ₁)/(1 + ε²) = O(ε²) while
   r = O(ε), so the Rayleigh excess is second order and the Temple correction r²/(ρ − θ) is second order too: the
   upper and lower bounds close at the same rate, which is what part A/C show (perturbations 10⁻⁸ … 10⁻¹).
5. *A model shift by a multiple of the identity.* H_ref = H_spec − σ₀I and ψ = v₁(H_spec): θ_r = λ₁ − σ₀, r_stored is
   rounding only, and V1 without + σ, V2 with radius r_stored, and (for H_ref = H_spec + σ₀I) V3 without the final − σ
   each exclude λ₁(H_spec) (part F, negative controls). Each of these σ terms is needed. The σ inside r is not needed
   when H_ref is Hermitian (the earlier proof); the direct route uses it, and it enlarges the Temple correction by
   (2r_stored σ + σ²)/(ρ − σ − θ_hi), which the recorded bounds have always contained.

## 6 Status

Status: Verified under D-62 on 2026-12-12; content and mapped functions identical to 3f7d41b (machine check:
docs/proofs/runs/verify_E-05_3f7d41b.txt; independent re-derivation: VERDICTS.md row E-05_variational, GAP at e9d20be;
further re-derivation: docs/proofs/independent/E-05_variational.md, AGREES at 036e388; further re-derivation:
docs/proofs/independent/E-05_variational.md, GAP at 83b6907; further re-derivation:
docs/proofs/independent/E-05_variational.md, AGREES-WITH-REMARKS at 06d6731; further re-derivation:
docs/proofs/independent/E-05_variational.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/E-05_variational.md, AGREES-WITH-REMARKS at 218ff9c; further re-derivation:
docs/proofs/independent/E-05_variational.md, AGREES at 78eb202; further re-derivation:
docs/proofs/independent/E-05_variational.md, AGREES-WITH-REMARKS at 24b72fa; further re-derivation:
docs/proofs/independent/E-05_variational.md, AGREES at d9cce03; further re-derivation:
docs/proofs/independent/E-05_variational.md, GAP at 05b3795; further re-derivation:
docs/proofs/independent/E-05_variational.md, GAP at da00e1e; further re-derivation:
docs/proofs/independent/E-05_variational.md, AGREES-WITH-REMARKS at 3f7d41b; machine-check exceptions: V4 (the
producer's stochastic estimates) is not exercised, since no bound rests on it; the operator check of
`gap_from_certificate` is exercised by tests/test_variational.py (four test cases), not by the script; review: round
17d; rests on: Assumption C of labels_underflow.md at 3f7d41b, Hypothesis H and the model shift (Theorem A4) of
appA_model-shift.md at 3f7d41b, Corollary 5 of cor5_pairing.md at 3f7d41b and Lemmas C, N and V of s4_quantum-numbers.md
at 3f7d41b, for `fp.upper_float`, `fp.mul_up` and the Lemma 5 term; remarks: all resolved except the open conditions;
open conditions: Assumption C for complex data; the no-underflow hypothesis on ψ and H, which the scan checks on the
stored entries only (a product of entries above 2⁻⁹⁰⁰ can still underflow; the relative bounds E_N and E_D of Lemma 3
(i) and the corner quotients of Lemma 3 (iii) are the ones it affects); the gap declared by the producer where V3 is
CERTIFIED_UNDER_HYPOTHESIS). Not a human check. None of these is a re-derivation by an author. The record below keeps
the status labels of D-12 that held when each entry was written.

Derived on 2026-10-30; machine-checked (666 random + 294 adversarial cases, 0 violations; negative
control broken 66/66); independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict GAP, docs/proofs/VERDICTS.md); Sarang's check (D-12): pending.
Correction for complex moduli on 2026-11-18 (end of section 2; UNVERIFIED, D-12).
Completion on 2026-12-03: Lemma 3 (v) proved for H_spec directly, statement r ≥ r_stored + σ, the GAP of the independent
re-derivation (sections 1, 2, 3, 4, 5; UNVERIFIED, D-12); re-derivation of the completion: done 2026-12-08 (written
before the completed proof was read, not a human check; Lemma 3 (v) AGREES for V1, V2 and V3, the GAP resolved;
docs/proofs/independent/E-05_variational.md, last section; run
docs/proofs/runs/adversarial_completions_e04_e05_e07.txt).
Review round 17 (2026-12-08): part F of the verify script gained 66 rank-one shift cases and the negative control that
removes both σ terms (66 of 66, section 4); on review request the author marked the two controls of the completions
script without σ in r informational, with the reason the re-derivation gives.

Review round 17, further re-derivation (2026-12-08): hypothesis H-cdot on the complex inner products of the kernels,
stated after the proof of Lemma 4 and cited in Lemmas 3 and 4 (6d86436; the GAP of the re-derivation at 83b6907 on the
complex constant of `gamma_dot`), re-derived at 06d6731 (AGREES-WITH-REMARKS, the GAP resolved).
