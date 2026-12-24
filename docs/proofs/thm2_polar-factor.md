# Theorem 2 (cluster radius ρ = ‖R‖/√(1 − η)) and the polar factor of a nearly orthonormal matrix

Derivation document in the D-59 format. Notation as in `docs/theory.md`: A is Hermitian n × n with
eigenvalues λ₁ ≤ … ≤ λₙ, ‖·‖ is the spectral norm unless marked F (Frobenius), σ_min the smallest singular value,
u = 2⁻⁵³, γ_m = mu/(1 − mu).

## 1 Statement

**Theorem 2.** Let X ∈ ℂⁿˣᵍ have full column rank, let Λ ∈ ℂᵍˣᵍ be Hermitian with eigenvalues μ₁ ≤ … ≤ μ_g, and let
R := AX − XΛ. Then there are g distinct indices i₁, …, i_g with

    |λ_{i_j} − μ_j| ≤ ‖R‖/σ_min(X)   for j = 1, …, g.

If η := ‖XᴴX − I‖ < 1, then X has full column rank, σ_min(X) ≥ √(1 − η), and the bound holds with

    ρ := ‖R‖/√(1 − η).

For g = n the indices can be taken as i_j = j.

This is a published theorem. Kahan (*Inclusion theorems for clusters of eigenvalues of Hermitian matrices*, Computer
Science Report, University of Toronto, 1967) proved it for orthonormal X and, with a further factor of at most √2, for
general X; Cao, Xie and Li (*A sharp version of Kahan's theorem on clustered eigenvalues*, Linear Algebra Appl. 245
(1996) 147–155) removed the factor. The proof of section 2 is short and complete, so the certificate does not rest on
the reading of either paper. In the implementation Λ = diag(μ₁, …, μ_g) is real and X holds the claimed vectors.

**Polar factor.** Let η < 1, M := (XᴴX)^{1/2} (the Hermitian positive definite square root) and Q̂ := XM⁻¹. Then

- (a) Q̂ is an isometry: Q̂ᴴQ̂ = I;
- (b) the eigenvalues of M lie in [√(1 − η), √(1 + η)], so ‖M⁻¹‖ ≤ (1 − η)^{−1/2} and ‖M − I‖ ≤ δ := 1 − √(1 − η);
- (c) ‖X − Q̂‖ ≤ δ.

Theorem 2 does not use the polar factor; Theorem 6 and Proposition 7 (`docs/proofs/thm6_projector.md`) and the lift of
an observable (`docs/proofs/C-04_correlation_lift.md`) do.

**Remark (what changed).** Until version 3.4.1 the code used the smaller of two other radii: ‖R‖ + (‖A‖ + ‖Λ‖)δ, from
Kahan's theorem for the polar factor, and ‖R‖/√(1 − η) + ‖XᴴR‖/(1 − η) + δ(μ_g − μ₁)/√(1 − η), from Kahan's theorem for
Q̂ᴴAQ̂ and Weyl's inequality (then called Theorem 2′). Both were valid. The first term of the second is ρ, so ρ is never
larger than it. For η > 0, ρ is not larger than the first exactly when ‖R‖ ≤ √(1 − η)(‖A‖ + ‖Λ‖), which holds for every claim with a
residual below that size.

## 2 Proof

**Theorem 2.** Write r := ‖R‖/σ_min(X).

*Step 1 (interval lemma).* For 1 ≤ a ≤ b ≤ g the closed interval [μ_a − r, μ_b + r] contains at least g′ := b − a + 1
eigenvalues of A, counted with multiplicity.

Suppose it contains fewer. Let Z ∈ ℂᵍˣᵍ′ hold orthonormal eigenvectors of Λ for μ_a, …, μ_b, so ΛZ = ZΛ′ with
Λ′ = diag(μ_a, …, μ_b), and put X′ := XZ and R′ := AX′ − X′Λ′ = RZ. Then ‖R′‖ ≤ ‖R‖ and ‖X′z‖ = ‖XZz‖ ≥ σ_min(X)‖z‖ for
every z. Let P be the orthogonal projector onto the span of the eigenvectors of A for its eigenvalues outside the
interval, and N the complement of that span: dim N is the number of eigenvalues inside, less than g′. The range of X′ has
dimension g′, so it holds a nonzero vector orthogonal to N: there is a unit vector v with X′v = PX′v, and

    ‖PX′‖ ≥ ‖PX′v‖ = ‖X′v‖ ≥ σ_min(X) > 0.

Let c := (μ_a + μ_b)/2 and h := (μ_b − μ_a)/2. There are finitely many eigenvalues of A outside the closed interval, so
there is an r′ > r such that each of them has |λ − c| ≥ h + r′ (if there is none, P = 0, which contradicts the last
display). P commutes with A, so

    PR′ = (A − cI)PX′ − PX′(Λ′ − cI).

The columns of PX′ lie in the range of P, hence ‖(A − cI)PX′z‖ ≥ (h + r′)‖PX′z‖ for every z and
‖(A − cI)PX′‖ ≥ (h + r′)‖PX′‖; and ‖PX′(Λ′ − cI)‖ ≤ h‖PX′‖. Therefore

    ‖R‖ ≥ ‖R′‖ ≥ ‖PR′‖ ≥ (h + r′)‖PX′‖ − h‖PX′‖ = r′‖PX′‖ ≥ r′σ_min(X) > r σ_min(X) = ‖R‖,

a contradiction. ∎

*Step 2 (a matching).* Let p_j := max_{1 ≤ l ≤ j} (#{i : λ_i < μ_l − r} + j − l + 1) for j = 1, …, g. The numbers p_j
increase strictly with j, because the term of every l grows by 1. Taking l = j, p_j > #{i : λ_i < μ_j − r}, so
λ_{p_j} ≥ μ_j − r if p_j ≤ n. Let l attain the maximum. By Step 1 for [μ_l − r, μ_j + r] at least j − l + 1 eigenvalues
lie in it, so #{i : λ_i ≤ μ_j + r} ≥ #{i : λ_i < μ_l − r} + j − l + 1 = p_j, that is p_j ≤ n and λ_{p_j} ≤ μ_j + r. So the
indices i_j := p_j are distinct and |λ_{i_j} − μ_j| ≤ r. For g = n a strictly increasing map of {1, …, n} into itself is
the identity. ∎

*Step 3 (the bound with η).* For a unit vector z, |‖Xz‖² − 1| = |zᴴ(XᴴX − I)z| ≤ η, so ‖Xz‖ ≥ √(1 − η) > 0. This gives
the full column rank and σ_min(X) ≥ √(1 − η). ∎

**Polar factor.** The eigenvalues of XᴴX lie in [1 − η, 1 + η] ⊂ (0, 2), so M is defined and invertible with
eigenvalues in [√(1 − η), √(1 + η)], which gives the bound on ‖M⁻¹‖. (a) Q̂ᴴQ̂ = M⁻¹M²M⁻¹ = I. (b) By concavity of the
square root (√(1 − η) + √(1 + η))/2 ≤ 1, so √(1 + η) − 1 ≤ 1 − √(1 − η) and ‖M − I‖ ≤ δ. (c) X − Q̂ = Q̂(M − I), and an
isometry on the left does not change the norm. ∎

**Corollary (uses in the code).** (i) X = V a sector isometry (n × d_s) with ‖VᴴV − I‖ ≤ ι < 1 and Λ = H_s Hermitian:
the eigenvalues of H_s are matched to distinct eigenvalues of H within ‖HV − VH_s‖/√(1 − ι)
(`certify._subspace_shift`). (ii) X = W = [V₁ ⋯ V_m] square and Λ = B = ⊕H_s: the sorted eigenvalues of H and of B
differ by at most ‖HW − WB‖/√(1 − η) (Theorem 8; `sectors.decomposition_shift`). (iii) A shift of the operator: if H is
Hermitian and ‖H − A‖ ≤ σ, then ‖HX − XΛ‖ ≤ ‖R‖ + σ‖X‖ and ‖X‖ ≤ √(1 + η), so ρ + σ√((1 + η)/(1 − η)) is the radius of
the theorem for H (`eigenspace.shifted_cluster_bound`).

## 3 Where the code implements it

`certify_ed/enclosure.py`, function `_cluster_bound` (`up(x) = x (1 + 8u)`, one rounding; `(1 − u)^{k+1}(1 + 8u) ≥ 1` for
k ≤ 6, so `up` of an expression with at most six round-to-nearest operations on upper-bound inputs is ≥ the exact value
of the expression). Every input of the chain is itself an upper bound on the exact quantity it stands for.

| quantity | code | bound it implements | roundings inside `up` |
|---|---|---|---|
| η | `eta = up(fro_upper(G - I) + fro_upper(Eg) + 4 U g)` (exact Gram path) | ‖XᴴX − I‖₂ ≤ ‖XᴴX − I‖_F ≤ ‖fl(G − I)‖_F/(1 − u) + ‖Eg‖_F; `fro_upper(M) ≥ ‖M‖_F (1 + 5u)` covers the diagonal subtraction's rounding; `exact_dot` returns G with entrywise error ≤ Eg | 2 additions |
| η (BLAS path) | `eta = up(fro_upper(G - I) + gamma_dot(n, cplx) * xf2) + gram_additive_term(g, n, cplx) + 2 ULP_MIN` | entrywise error of fl(XᴴX) ≤ γ_dot(n) (|X|ᴴ|X|)_ab + additive underflow term; ‖·‖_F ≤ γ_dot(n) ‖X‖_F² | 1 product, 1 addition; `xf2` = `xf * xf` with `xf = fro_upper(Xg)` carries the slack (1 + 5u)² ≥ 1 + 10u for the rounding of the square and the two roundings of `gamma_dot` |
| ‖R‖ | `Rg_fro = norm2_upper(res.upper[idx])` | ‖R‖₂ ≤ ‖R‖_F = ‖(‖r₁‖, …, ‖r_g‖)‖₂ ≤ ‖(res.upper)‖₂ (each `res.upper[i]` ≥ ‖r_i‖, `docs/proofs/thm1_fp-accounting.md`); `norm2_upper` is an upper bound on the 2-norm of the stored vector (same document, step 4; underflow term `docs/proofs/int05_underflow.md`) | — |
| ρ | `fp.lifted_residual(Rg_fro, eta)` = `up(residual * up(1.0 / math.sqrt(1.0 - eta))) + ULP_MIN` | ‖R‖/√(1 − η) | 3 in the inner `up` (difference, square root, quotient), 1 in the outer; `+ ULP_MIN` covers the absolute error of a subnormal product |

The computed ρ bounds ‖R‖_F, not ‖R‖₂: it exceeds the radius of the theorem by a factor of at most √g and by the
rounding allowances.

`certify._subspace_shift(iso, inv)` returns `lifted_residual(inv, iso)` (Corollary (i); its inputs
`iso ≥ ‖VᴴV − I‖_F`, `inv ≥ ‖HV − VH_s‖_F` come from `sectors.audit_sector`). `sectors.decomposition_shift` returns
`lifted_residual(D, eta)` with η = `norm2_upper([iso_1, …, iso_m, orth × m(m − 1)])` ≥ ‖WᴴW − I‖_F (block Frobenius bound,
m diagonal blocks and m(m − 1) off-diagonal blocks) and D = `norm2_upper([inv_1, …, inv_m])` ≥ ‖HW − WB‖_F (Corollary (ii)).

Rounding direction: every quantity is rounded towards +∞ relative to the exact value it bounds.

## 4 Computational verification

`docs/proofs/verify_thm2_polar-factor.py` (mpmath at 60 decimal digits, 120 when η is within 10⁻⁶ of 1, on the binary64
inputs taken exactly, with a slack of 10⁻⁴⁰ relative to the scale of the data). Per case it checks

- T2: the bottleneck matching distance d* = min over injections of max_j |λ_{i_j} − μ_j| (brute force) is at most
  ‖R‖/σ_min(X);
- S: σ_min(X) ≥ √(1 − η), so ‖R‖/σ_min(X) ≤ ρ;
- L: ‖M⁻¹‖ ≤ (1 − η)^{−1/2}, ‖M − I‖ ≤ δ, ‖X − Q̂‖ ≤ δ, Q̂ᴴQ̂ = I (the polar factor);
- G: Theorem 2 with a Λ that is not diagonal, and with an X of full rank that is far from orthonormal (η ≥ 1);
- C: the code's `eta` ≥ exact η and its radius ≥ ‖R‖/√(1 − η); `_subspace_shift` and `shifted_cluster_bound` ≥ the exact
  values on their inputs.

Random cases: n ∈ [2, 6], g ∈ [1, 4], real or complex A with a planted cluster of spread 0 to 10, X = V_cluster C
+ noise with ‖C − I‖ from 0 to 0.9 and noise from 0 to 0.3, μ exact or perturbed. Adversarial families:
η → 1 (two nearly parallel columns); exactly orthonormal X; Λ far from the spectrum; A = 0; A = cI; square X (g = n), for
which the sorted pairing is checked; large spread of Λ; A and μ scaled by 10^{±40}, 10^{±150}; column scaling; n = g = 1;
and a family that attains the bound (section 5, item (iv)).

Negative controls: the bound without the factor 1/σ_min(X), and nine tenths of the bound, each against the family that attains
it; √(1 + η) in place of 1/√(1 − η) in the formula of the code's radius. Each is detected.

## 5 Analytic cross-check

(i) *One vector.* g = 1: X = x and σ_min(X) = ‖x‖, so the theorem reads |λ − μ| ≤ ‖Ax − μx‖/‖x‖, which is Theorem 1.

(ii) *Orthonormal X.* σ_min(X) = 1: Kahan's theorem, and for Λ = XᴴAX (Ritz values) the classical Rayleigh–Ritz residual
bound.

(iii) *Square X.* For unitary X, XᴴAX − Λ = XᴴR and Weyl's inequality pairs the sorted eigenvalues within ‖R‖; for a
general nonsingular X the theorem says that the eigenvalues of A and of XΛX⁻¹ differ, in sorted order, by at most
‖AX − XΛ‖ ‖X⁻¹‖.

(iv) *The constant is attained.* A = diag(0, d), X = (s, 0)ᵀ with 0 < s ≤ 1 and μ = m with 0 < m < d/2: R = −(sm, 0)ᵀ,
σ_min(X) = s and the distance is m = ‖R‖/σ_min(X). Here 1 − η = s², so ρ is attained as well.

(v) *Invariance.* Replacing (X, Λ) by (XU, UᴴΛU) with unitary U changes neither side; replacing X by tX, t > 0, changes
neither ‖R‖/σ_min(X) nor the matching; adding cI to A and Λ changes nothing.

(vi) *Sharpness of (b).* X = [√(1 − η)] (n = g = 1) gives M = √(1 − η) and ‖M − I‖ = δ.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to d854f86 (machine check:
docs/proofs/runs/verify_thm2_polar-factor_d854f86.txt; independent re-derivation: VERDICTS.md row thm2_polar-factor,
AGREES-WITH-REMARKS at 7244f03; further re-derivation: docs/proofs/independent/thm2_polar-factor.md, AGREES at ab7d1d7;
further re-derivation: docs/proofs/independent/thm2_polar-factor.md, AGREES at d854f86; machine-check exceptions: the
statements on the polar factor have no negative control; review: round 19; rests on: the statements of the derivation
documents that its content names, each of which has this status; remarks: all resolved except the open conditions; open
conditions: Assumption C for complex data (the order of evaluation of the sparse and BLAS kernels, which the library
does not check)). Not a human check.

Derived on 2026-10-30; machine-checked (17 224 (34 448 lemma checks, 5 000 Kahan-block checks) random + 600 (900 lemma checks, 600 Kahan-block checks) adversarial cases, 0 violations); independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict AGREES-WITH-REMARKS, docs/proofs/VERDICTS.md).
