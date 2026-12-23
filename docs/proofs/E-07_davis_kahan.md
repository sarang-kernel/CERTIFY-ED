# E-07, C-12, C-13 Davis–Kahan sin Θ statements: sharper eigenspace bound, approximate-symmetry labels, fidelities

Notation as in `docs/theory.md`: A Hermitian n × n; X (n × g) the claimed vectors of a cluster with claimed
values μ (Λ = diag(μ)), R = AX − XΛ, η = ‖XᴴX − I‖₂ < 1, X = Q̂M the polar decomposition (M = (XᴴX)^{1/2}, Q̂ᴴQ̂ = I),
δ = 1 − √(1−η) ≥ ‖M − I‖₂, ‖M⁻¹‖₂ ≤ (1−η)^{−1/2}, ‖M‖₂ ≤ √(1+η). P is the spectral projector of A onto the g
cluster eigenvalues (certified distinct by Theorem 2, isolated by S3: every other eigenvalue of A lies at
distance ≥ dist from [a, b] = [min μ, max μ]); Q (n × g) an orthonormal basis of range P. H′ := Q̂ᴴAQ̂ (Hermitian,
the Ritz matrix). ‖·‖₂ spectral norm, ‖·‖_F Frobenius, ‖·‖₁ trace norm. sin θ_max := ‖Q̂Q̂ᴴ − P‖₂ = ‖(I − P)Q̂‖₂
(equal-rank projectors).

## 1 Statement

**Lemma 1 (sin Θ, Frobenius form; Davis & Kahan 1970, Stewart & Sun 1990 Thm V.3.4 / Parlett 1998 Thm 11.7.1).**
Let Q̂ be orthonormal (n × g), H′ = Q̂ᴴAQ̂, R′ = AQ̂ − Q̂H′. Let P be the spectral projector of A onto a set of
eigenvalues and suppose every eigenvalue of A *not* in that set lies at distance ≥ δ′ > 0 from every eigenvalue
of H′. Then ‖(I − P)Q̂‖_F ≤ ‖(I − P)R′‖_F/δ′ ≤ ‖R′‖_F/δ′.

**Lemma 1′ (sin Θ, spectral-norm form; Davis & Kahan 1970, the interval case).** With Q̂, H′, R′ and P as in Lemma 1,
suppose the eigenvalues of H′ lie in an interval [α, β] and every eigenvalue of A not in the set of P lies outside
(α − δ′, β + δ′), δ′ > 0. Then ‖(I − P)Q̂‖₂ ≤ ‖(I − P)R′‖₂/δ′ ≤ ‖R′‖₂/δ′.

**Lemma 2 (polar identities).** (i) (I − Q̂Q̂ᴴ)AQ̂ = (I − Q̂Q̂ᴴ)RM⁻¹, hence ‖AQ̂ − Q̂H′‖_F = ‖(I − Q̂Q̂ᴴ)AQ̂‖_F ≤
‖R‖_F/√(1−η). (ii) ‖H′ − Λ‖₂ ≤ w′ := ‖XᴴR‖₂/(1−η) + δ·spread(μ)/√(1−η), spread(μ) = max μ − min μ.

**Proposition 1 (E-07, Davis–Kahan alternative to Theorem 6).** If dist > w′ then

    sin θ_max = ‖Q̂Q̂ᴴ − P‖₂ ≤ s_DK := ‖R‖_F / (√(1−η) (dist − w′)).

Theorem 6's bound s₆ = ρ/(dist − ε) (ρ = ‖R‖ + (‖A‖ + ‖Λ‖)δ, ε the cluster radius; `docs/theory.md` §4 and the
manuscript appendix) remains valid; S4 uses s = min(s₆, s_DK) and records both. Everything downstream of s
(‖XXᴴ − P‖₂ ≤ s + η, Theorem 6 observables, Proposition 7 labels, C-03, C-04, C-13) is unchanged.

*Model shift (S1).* Let the certified operator be A = H_spec, while R_ref := H_refX − XΛ and XᴴR_ref are formed with a
stored H_ref, ‖H_spec − H_ref‖₂ ≤ σ, and let dist be a lower bound on the distance from [a, b] to every eigenvalue of
H_spec other than its g cluster eigenvalues (P their spectral projector). With w′_σ := (‖XᴴR_ref‖₂ + (1+η)σ)/(1−η) +
δ·spread/√(1−η), if dist > w′_σ then

    sin θ_max ≤ s_DK,σ := (‖R_ref‖_F + √(1+η)σ) / (√(1−η) (dist − w′_σ)).

This is the quantity the code computes with a model shift (section 3). The increment √(1+η)σ is a spectral-norm
increment; the proof uses Lemma 1′ (the Frobenius route of Lemma 1 would need √(g(1+η))σ).

**Lemma 3 (alignment).** With U the unitary polar factor of QᴴQ̂ and s ≥ sin θ_max, s < 1: ‖Q̂ − QU‖₂ ≤ s + s².

**Proposition 2 (C-12, approximate symmetry).** Let S be Hermitian with ‖[A, S]‖₂ ≤ c, J = [J_L, J_U] an interval
containing the g cluster eigenvalues (width w = J_U − J_L), and γ₀ the distance from the midpoint of J to every
other eigenvalue of A (γ₀ ≥ sep + w/2 where sep is S4's separation of J from the rest). Let m₁ ≤ … ≤ m_g be the
eigenvalues of the exact compression QᴴSQ and m̂₁ ≤ … ≤ m̂_g those of the Hermitian matrix XᴴSX. Then
(a) for every i there is an eigenvalue q of S with |q − m_i| ≤ (c + ‖S‖₂ w/2)/γ₀;
(b) |m̂_i − m_i| ≤ (2s + 2s² + η)‖S‖₂ for every i;
hence every m̂_i has an eigenvalue of S within D := (2s + 2s² + η)‖S‖₂ + (c + ‖S‖₂w/2)/γ₀ (+ the rounding of the
computed m̂_i). If D is below half the spacing of a declared lattice of eigenvalues of S, the labels snap to it.
The statement is conditional on the recorded hypothesis ‖[A, S]‖₂ ≤ c; the code computes c from the stored
matrices with a rounding bound (Lemma 5). For an exact symmetry (c = rounding only) it recovers Proposition 7's
conclusion with a first-order instead of second-order geometric term.

**Proposition 3 (C-13, overlap of two certified eigenspaces).** For two clusters (P₁, X₁, s₁, η₁), (P₂, X₂, s₂, η₂)
of the same dimension g on the same space, with ‖X_iX_iᴴ − P_i‖₂ ≤ s_i + η_i (Theorem 6),

    |tr(P₁P₂) − tr(X₁X₁ᴴX₂X₂ᴴ)| ≤ g(s₁ + η₁) + g(1 + η₁)(s₂ + η₂),   tr(X₁X₁ᴴX₂X₂ᴴ) = ‖X₁ᴴX₂‖_F².

For g = 1, tr(P₁P₂) = |⟨ψ₁|ψ₂⟩|² is the fidelity of the two exact eigenvectors; for g > 1, tr(P₁P₂)/g ∈ [0, 1] is the
mean overlap of the two subspaces (basis independent).

**Lemma 5 (rounding).** (a) Commutator: for stored H, S and C = fl(fl(HS) − fl(SH)), |C − [H, S]| ≤ γ̇_{w_H+1}|H||S| +
γ̇_{w_S+1}|S||H| entrywise, and ‖[H,S]‖₂ ≤ ‖[H,S]‖_∞ (anti-Hermitian), bounded by the ∞-norm of |C| plus the entrywise
bound; the code returns a value at least this bound for normal products and, since 3.4.0.dev0, the bound of Lemma K of
`docs/proofs/labels_underflow.md` in any range (an additive term for the products that underflow; +∞ for H or S not
exactly Hermitian, a product that is not finite, or n > 2²⁶). (b) Labels: ‖fl(XᴴSX) − XᴴSX‖₂ ≤ γ̇_{w_S+n}‖X‖_F²‖S‖_∞ ≤
γ̇_{w_S+n} g(1+η)‖S‖_∞; eigvalsh's backward error is assumed ≤ 10g²u‖M‖ (LAPACK, recorded as an assumption as in
Proposition 7). (c) Fidelity: with Ĉ = fl(X₁ᴴX₂), e := γ̇_n‖X₁‖_F‖X₂‖_F ≥ ‖Ĉ − X₁ᴴX₂‖_F, |‖Ĉ‖_F² − ‖X₁ᴴX₂‖_F²| ≤
(2‖Ĉ‖_F + e)e, and the floating-point sum of the g² squared moduli adds ≤ γ_{g²+2}‖Ĉ‖_F².

**Complex data (Assumption C).** For complex data the constants γ̇ of `fp.gamma_dot` assume that the sparse and BLAS
kernels form and round each complex product before they add it (Assumption C of `docs/proofs/labels_underflow.md`); the
library does not check the order of evaluation, and a kernel that added the real products of different terms in one
running sum would need √2γ_{2m} for m terms instead.

## 2 Proof

**Lemma 1.** Let Y = (I − P)Q̂. Since A commutes with P, (I − P)R′ = (I − P)AQ̂ − (I − P)Q̂H′ = A_⊥Y − YH′, where A_⊥ is
the restriction of A to range(I − P), with eigenvalues λ_k at distance ≥ δ′ from the eigenvalues h_j of H′. Write
Y in the eigenbases: A_⊥ = Σ_k λ_k u_ku_kᴴ, H′ = Σ_j h_j v_jv_jᴴ; then (A_⊥Y − YH′)_{kj} := u_kᴴ(A_⊥Y − YH′)v_j =
(λ_k − h_j) u_kᴴYv_j, so |u_kᴴYv_j| ≤ |u_kᴴ(I − P)R′v_j|/δ′ for every (k, j), and summing the squares over the
orthonormal bases, ‖Y‖_F ≤ ‖(I − P)R′‖_F/δ′ (the Frobenius norm is unitarily invariant). ‖(I − P)R′‖_F ≤ ‖R′‖_F
because ‖I − P‖₂ ≤ 1. ∎ (This is the Frobenius version of the Davis–Kahan sin Θ theorem; the spectral-norm
version, Lemma 1′, needs the stronger hypothesis that the spectrum of H′ lies in an interval and the rest of the
spectrum of A outside its δ′-neighbourhood, which holds in Proposition 1.)

**Lemma 1′.** Let Y = (I − P)Q̂ and Z := (I − P)R′ = AY − YH′ (as in the proof of Lemma 1, from AP = PA). Put
c = (α + β)/2 and r = (β − α)/2; the eigenvalues of the Hermitian H′ − cI lie in [−r, r], so ‖H′ − cI‖₂ ≤ r. Let B
be the restriction of A − cI to range(I − P). Its eigenvalues λ − c satisfy |λ − c| ≥ r + δ′ > 0 (λ ∉ (α − δ′,
β + δ′)), so B is invertible on range(I − P) with ‖B⁻¹‖₂ ≤ 1/(r + δ′). The columns of Y lie in range(I − P), hence
‖Y‖₂ = ‖B⁻¹(A − cI)Y‖₂ ≤ ‖(A − cI)Y‖₂/(r + δ′). From Z = (A − cI)Y − Y(H′ − cI),
‖Z‖₂ ≥ ‖(A − cI)Y‖₂ − r‖Y‖₂ ≥ (r + δ′)‖Y‖₂ − r‖Y‖₂ = δ′‖Y‖₂. Finally ‖(I − P)R′‖₂ ≤ ‖R′‖₂ because ‖I − P‖₂ ≤ 1. ∎
Equality holds for A = diag(0, d), P = e₀e₀ᵀ, Q̂ = (cos t, sin t)ᵀ (section 5, item 5).

**Lemma 2.** From AX = R + XΛ and X = Q̂M (M nonsingular): AQ̂ = RM⁻¹ + Q̂MΛM⁻¹, so (I − Q̂Q̂ᴴ)AQ̂ = (I − Q̂Q̂ᴴ)RM⁻¹
because (I − Q̂Q̂ᴴ)Q̂ = 0. Also AQ̂ − Q̂H′ = (I − Q̂Q̂ᴴ)AQ̂ (definition of H′). Hence ‖AQ̂ − Q̂H′‖_F ≤ ‖I − Q̂Q̂ᴴ‖₂‖R‖_F‖M⁻¹‖₂ ≤
‖R‖_F/√(1−η): (i). For (ii), Q̂ᴴ = M⁻¹Xᴴ, so H′ − Λ = Q̂ᴴ(RM⁻¹ + Q̂MΛM⁻¹) − Λ = M⁻¹XᴴRM⁻¹ + (MΛM⁻¹ − Λ), and
MΛM⁻¹ − Λ = [M, Λ]M⁻¹ = [M − I, Λ − cI]M⁻¹ for every scalar c; with c the midpoint of the spectrum of Λ,
‖Λ − cI‖₂ = spread/2 and ‖[M − I, Λ − cI]‖₂ ≤ 2‖M − I‖₂‖Λ − cI‖₂ ≤ δ·spread. Thus ‖H′ − Λ‖₂ ≤ ‖XᴴR‖₂/(1−η) +
δ·spread/√(1−η). The eigenvalue bounds for M: the eigenvalues of M² = XᴴX lie in [1−η, 1+η], so those of M lie
in [√(1−η), √(1+η)], ‖M⁻¹‖₂ ≤ (1−η)^{−1/2}, ‖M − I‖₂ ≤ max(1 − √(1−η), √(1+η) − 1) = 1 − √(1−η) = δ (concavity of
√). ∎

**Proposition 1.** By Lemma 2 (ii) and Weyl's inequality, every eigenvalue of H′ lies within w′ of an eigenvalue of
Λ, i.e. in [α, β] := [a − w′, b + w′]. Every eigenvalue of A outside the set of P lies at distance ≥ dist from [a, b],
i.e. outside (a − dist, b + dist) = (α − δ′, β + δ′) with δ′ := dist − w′ > 0. Lemma 1′ with this P, [α, β] and δ′,
then Lemma 2 (i) in the spectral norm (‖(I − Q̂Q̂ᴴ)RM⁻¹‖₂ ≤ ‖R‖₂/√(1−η), the same three factors):
‖(I − P)Q̂‖₂ ≤ ‖AQ̂ − Q̂H′‖₂/δ′ ≤ ‖R‖₂/(√(1−η)(dist − w′)) ≤ ‖R‖_F/(√(1−η)(dist − w′)). (Lemma 1, whose hypothesis is
weaker, gives the same bound for ‖(I − P)Q̂‖_F ≥ ‖(I − P)Q̂‖₂; the first version of this proof used it.) Finally ‖Q̂Q̂ᴴ
− P‖₂ = ‖(I − P)Q̂‖₂ for
projectors of equal rank g (rank P = g because the cluster's g eigenvalues are distinct eigenvalues of A counted
with multiplicity, S2/S3; e.g. Stewart & Sun 1990, Thm I.5.5). The min with s₆: both are upper bounds on the same
quantity, so their minimum is. The code's inputs are upper bounds on ‖R‖_F, ‖XᴴR‖₂, δ, spread and a lower bound
on dist, which can only increase s_DK.

*Model shift.* Apply the above to A = H_spec. Its residual is R = H_specX − XΛ = R_ref + ΔX with Δ = H_spec − H_ref,
‖Δ‖₂ ≤ σ and ‖X‖₂ = ‖M‖₂ ≤ √(1+η), so ‖R‖₂ ≤ ‖R_ref‖₂ + σ√(1+η) ≤ ‖R_ref‖_F + √(1+η)σ, and
‖XᴴR‖₂ ≤ ‖XᴴR_ref‖₂ + ‖X‖₂²σ ≤ ‖XᴴR_ref‖₂ + (1+η)σ; η, δ and spread do not depend on the operator. Hence the w′ of
Lemma 2 (ii) for H_spec is at most w′_σ, its δ′ = dist − w′ is at least dist − w′_σ > 0, and the chain above, which
bounds sin θ_max by ‖R‖₂ rather than ‖R‖_F, gives sin θ_max ≤ s_DK,σ. The spectral norm is what makes the increment
√(1+η)σ enough: the Frobenius chain of Lemma 1 would need ‖R‖_F ≤ ‖R_ref‖_F + ‖ΔX‖_F, and ‖ΔX‖_F can reach
σ‖X‖_F ≈ σ√g (the finding of the independent re-derivation, docs/proofs/VERDICTS.md); in section 4, part G, the
Frobenius norm of (I − P)Q̂ exceeds s_DK,σ in 10 of 100 cases while its spectral norm never does. ∎

**Lemma 3.** Let C = QᴴQ̂ (g × g) with polar factor U (unitary, since C is nonsingular: CᴴC = Q̂ᴴPQ̂ = I − Q̂ᴴ(I−P)Q̂
has eigenvalues in [1 − s², 1] because ‖Q̂ᴴ(I−P)Q̂‖₂ = ‖(I−P)Q̂‖₂² ≤ s² < 1). Q̂ − QU = (I − QQᴴ)Q̂ + Q(C − U).
‖(I − QQᴴ)Q̂‖₂ = ‖(I − P)Q̂‖₂ ≤ s. C − U = U((CᴴC)^{1/2} − I), so ‖C − U‖₂ = ‖(CᴴC)^{1/2} − I‖₂ ≤ 1 − √(1 − s²) ≤ s²
(for t ∈ [0, 1], 1 − √(1−t) ≤ t). Hence ‖Q̂ − QU‖₂ ≤ s + s². ∎

**Proposition 2.** (a) Let y be a unit eigenvector of QᴴSQ with eigenvalue m and φ = Qy ∈ range P, ‖φ‖ = 1. Then PSφ =
QQᴴSQy = mφ, so Sφ − mφ = (I − P)Sφ. Let λ₀ be the midpoint of J; (A − λ₀) restricted to range(I − P) has eigenvalues
of modulus ≥ γ₀, so for any vector v, ‖(I − P)v‖ ≤ ‖(A − λ₀)(I − P)v‖/γ₀ = ‖(I − P)(A − λ₀)v‖/γ₀ ≤ ‖(A − λ₀)v‖/γ₀ (A
commutes with P). With v = Sφ: (A − λ₀)Sφ = S(A − λ₀)φ + [A, S]φ, and ‖(A − λ₀)φ‖ ≤ w/2 since φ is a combination of
eigenvectors with eigenvalues in J. Thus ‖Sφ − mφ‖ ≤ (‖S‖₂w/2 + c)/γ₀, and Theorem 1 (the residual theorem,
`docs/theory.md` §2) applied to the Hermitian S and the unit vector φ gives an eigenvalue of S within that distance of
m. (b) The eigenvalues of QᴴSQ equal those of UᴴQᴴSQU (unitary similarity). By Lemma 3, ‖Q̂ᴴSQ̂ − UᴴQᴴSQU‖₂ ≤ ‖Q̂ᴴS(Q̂
− QU)‖₂ + ‖(Q̂ − QU)ᴴSQU‖₂ ≤ 2‖S‖₂(s + s²) (‖Q̂‖₂ = ‖QU‖₂ = 1), so by Weyl |λ_i(Q̂ᴴSQ̂) − m_i| ≤ 2‖S‖₂(s + s²). Further
XᴴSX = M(Q̂ᴴSQ̂)M with M Hermitian positive definite, so by Ostrowski's theorem (Horn & Johnson Thm 4.5.9) λ_i(XᴴSX) =
θ_iλ_i(Q̂ᴴSQ̂) with θ_i ∈ [1−η, 1+η], whence |λ_i(XᴴSX) − λ_i(Q̂ᴴSQ̂)| ≤ η|λ_i(Q̂ᴴSQ̂)| ≤ η‖S‖₂. Adding: |m̂_i − m_i| ≤
(2s + 2s² + η)‖S‖₂. Lemma 3 needs s < 1; for s ≥ 1 the bound holds without it, since |λ_i(XᴴSX)| ≤ ‖X‖₂²‖S‖₂ ≤ (1 +
η)‖S‖₂ and |m_i| ≤ ‖S‖₂ give |m̂_i − m_i| ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂ (as in the proof of Corollary C12 of
`c12_labels.md`). The computed m̂_i differ from the exact λ_i(XᴴSX) by the rounding of Lemma 5 (b) (Weyl again).
Snapping: if every m̂_i is within D of an eigenvalue of S and D is less than half the minimal spacing of the declared
eigenvalue set, the nearest declared value is that eigenvalue. ∎

**Proposition 3.** tr(P₁P₂) − tr(X₁X₁ᴴX₂X₂ᴴ) = tr((P₁ − X₁X₁ᴴ)P₂) + tr(X₁X₁ᴴ(P₂ − X₂X₂ᴴ)). Hölder: |tr(AB)| ≤ ‖A‖₂‖B‖₁;
‖P₂‖₁ = g (orthogonal projector of rank g), ‖X₁X₁ᴴ‖₁ = tr(X₁ᴴX₁) ≤ g(1+η₁) (positive semidefinite; eigenvalues of
X₁ᴴX₁ in [1−η₁, 1+η₁]); the projector errors are ≤ s_i + η_i (Theorem 6: ‖XXᴴ − P‖₂ ≤ ‖Q̂Q̂ᴴ − P‖₂ + ‖Q̂(M² − I)Q̂ᴴ‖₂ ≤
s + η). tr(X₁X₁ᴴX₂X₂ᴴ) = tr((X₁ᴴX₂)(X₁ᴴX₂)ᴴ) = ‖X₁ᴴX₂‖_F² by cyclicity. For g = 1 and unit ψ_i, tr(ψ₁ψ₁ᴴψ₂ψ₂ᴴ) =
|⟨ψ₁|ψ₂⟩|². 0 ≤ tr(P₁P₂) = ‖P₁P₂‖_F² ≤ ‖P₁‖_F² = g gives the clipping. ∎

**Lemma 5.** (a) Standard model: each entry of fl(HS) is an inner product of ≤ w_H nonzero terms (error ≤
γ̇_{w_H}(|H||S|)_{ij}), likewise fl(SH), and the subtraction adds one rounding ≤ u|fl(HS) − fl(SH)|_{ij} ≤
u((|H||S|)_{ij}(1+γ̇) + (|S||H|)_{ij}(1+γ̇)): together ≤ γ̇_{w_H+1}|H||S| + γ̇_{w_S+1}|S||H| entrywise (γ̇_a + u(1 +
γ̇_a) ≤ γ̇_{a+1}). The computed absolute products underestimate the exact ones by at most a relative γ̇ (non-negative
terms), covered by the factor 1/(1 − γ̇). For anti-Hermitian C, ‖C‖₂ ≤ (‖C‖₁‖C‖_∞)^{1/2} = ‖C‖_∞, and the ∞-norm of
|C_exact| ≤ |C| + E is ≤ ‖|C| + E‖_∞. (b) fl(Xᴴ(SX)): two inner products of ≤ w_S and n terms. For real data their
errors γ_{w_S} and γ_n compose to at most γ_{w_S+n} ((1 + γ_a)(1 + γ_b) ≤ 1 + γ_{a+b}), so the entrywise error is ≤
γ_{w_S+n}(|X|ᵀ|S||X|)_{ij}. For complex data the constant 2γ_{m+4} of `gamma_dot` is an upper bound of √2γ_{m+1} under
Assumption C, and composing the two constants of `gamma_dot` directly would need the index w_S + n + 9 of γ; the count
is therefore made with the constant of Assumption C: √2γ_{w_S+1} and √2γ_{n+1} compose to at most √2γ_{w_S+n+3} ≤
γ̇_{w_S+n}, so the entrywise error is ≤ γ̇_{w_S+n}(|X|ᵀ|S||X|)_{ij} (review round 17b, reviewer C); ‖|X|ᵀ|S||X|‖_F ≤
‖|X|‖_F‖|S|‖₂‖|X|‖_F ≤ ‖X‖_F²‖S‖_∞ (‖|S|‖₂ ≤ ‖|S|‖_∞ = ‖S‖_∞ for Hermitian S); ‖X‖_F² = tr XᴴX ≤ g(1+η). The Hermitian
part adds ≤ u‖M̂‖_F, inside the index shift +4 used by the code: γ_{w_S+n} + u(1 + γ_{w_S+n}) ≤ γ_{w_S+n+4} for real
data, and √2γ_{w_S+n+3} + u(1 + γ_{w_S+n+3}) ≤ 2γ_{w_S+n+8} = γ̇_{w_S+n+4} for complex data. (c) |‖Ĉ‖² − ‖C‖²| = (‖Ĉ‖ +
‖C‖)|‖Ĉ‖ − ‖C‖| ≤ (2‖Ĉ‖ + e)e with ‖C‖ ≤ ‖Ĉ‖ + e and |‖Ĉ‖ − ‖C‖| ≤ ‖Ĉ − C‖_F ≤ e (Higham 2002, eq. (3.5) for the inner
products); the sum of g² squared moduli in floating point has relative error ≤ γ_{g²+1} plus the squaring, ≤ γ_{g²+2}.
∎

## 3 Where the code implements it

`certify_ed/davis_kahan.py`, `certify_ed/eigenspace.py`, `certify_ed/enclosure.py`, `certify_ed/certify.py`
(branch `fix/numerics-3.4`; `certify.py` is cited by function and variable names, not by line numbers, since it
moves with every change):

* Proposition 1: `sin_theta_davis_kahan` (davis_kahan.py 55–80). Inputs from `enclosure._cluster_bound`, which now
  exports its upper bounds `R_fro` (= Rg_fro ≥ ‖R‖_F, a Frobenius sum of the per-column residual bounds), `XR` (≥
  ‖XᴴR‖₂), `delta`, `spread` in its result dict (additive). Model shift σ (S1): lines 64–66 add √(1+η)σ to ‖R‖_F and
  (1+η)σ to ‖XᴴR‖₂, each product formed by `mul_up` from σ and the upward factor `up`(√(1+η)) or `up`(1 + η) and added
  by `add_up` (since review round 17) (the replacement of the operator by the declared model changes R by at most σ‖X‖₂
  ≤ σ√(1+η) and XᴴR by at most σ‖X‖₂² ≤ σ(1+η)). w′ as `w_prime` (`mul_up`, `add_up`, `up`), the gap dist − w′ as `gap`
  (`sub_down`), s_DK as `s` (`mul_up`, `div_up`, `up`); since review round 17 each product and the quotient take one
  step outward, which bounds them also when they are subnormal or underflow, where the relative guard of `up` does not.
  The statement text of the result (since review round 17) names the spectral-norm form of Lemma 1′ with √(1+η)σ when σ
  > 0 and the Frobenius form of Lemma 1 when σ = 0; before that round it named the Frobenius form in both cases
  although the bound with σ > 0 rests on Lemma 1′. The statement enters the eigenspace record (key
  `davis_kahan_record`), so records of runs with σ > 0 change in this text.
  The hook: the S4 loop of `certify.certify`, `dist` (the outward-rounded distance of [a, b] to the other claimed
  enclosures and the window edges — S3's certified window is what makes dist a bound for *every* other eigenvalue),
  `s_dk` and `certify_eigenspace(..., sin_theta_alt=s_dk)`. `eigenspace.certify_eigenspace` (101–123): s₆ at line 109,
  s = min(s₆, s_DK) at 113, `used` at 116; both bounds and the Davis–Kahan record are stored in `sin_theta_bounds` of
  the cluster record. A cluster with s₆ ≥ 1 but s_DK < 1 is now certified (the statement rests on Proposition 1
  alone); every downstream quantity uses s.
* Proposition 2 and Lemma 5 (a), (b): `commutator_bound` (since 3.4.0.dev0 every step upward, with the additive term
  `umin_term(2 w_H w_S (κ + 2))` for the products that underflow and +∞ for H or S not exactly Hermitian, a product
  that is not finite or n > 2²⁶: Lemma K of `docs/proofs/labels_underflow.md`); `approximate_symmetry_label` (199–309)
  with the bound D of `symmetry_label_bound` (137–180): since 3.3.1.dev0 the arguments are converted outward, w is
  bounded above in the numerator and below in γ₀ = sep + w/2, and every operation takes one step outward
  (`docs/proofs/c12_labels.md`, Lemma D); the function also tests S = S^H exactly, refuses a given norm below the
  largest entry component and a commutator bound that is not a non-negative real number, scans S for underflow (Lemma F
  of `docs/proofs/labels_underflow.md`; the cluster vectors are no longer scanned) and checks that the computed M̂ is
  finite, and forms the rounding term with `inf_norm_upper(S)` (Corollary C12 there). `labels_hook` (395–434) is called
  from the S4 loop of `certify.certify` with the matrix the statements refer to (`s4_ref`: the reference built from the
  spec when S1 certified the operator against the spec outside a sector (`declared`) or there is no producer operator,
  else the stored operator used for the bounds; since round 15 it bounds the commutator of `construct.hermitian_part`
  of it), `model_shift` = the ε₃ of S3 (`eps_s3`; since round 15b the term 2σ‖S‖₂ of Corollary C12′ of
  `docs/proofs/labels_underflow.md` when it is positive) and J = [a − ε, b + ε] with exact ends (`J_c`, recorded with ε
  in the cluster record), the interval from which sep is measured; without a stored matrix the record is NOT-CHECKED
  (NEEDS_MATRIX). Records live in `quantum_numbers[name]` with `approximate_symmetry: true` and
  `hypothesis.commutator_bound`.
* Proposition 3 and Lemma 5 (c): `certified_fidelity` (314–348: e at 335, Ĉ's norm 336, rounding 337, projector term
  338, bound 339 with `add_up`; interval clipped to [0, g]); `fidelity_from_certificates` (359–376) reads the stored
  eigenvectors and the S4 cluster records (`sin_theta_bound`, `eta`) of two certificates.

Rounding directions: every bound is rounded up (`up`, `add_up`, index shifts), gaps and γ₀ down (`sub_down`).

**Correction (2026-11-18), complex moduli; UNVERIFIED (D-12).** Lemma 5 (a) uses |H||S| and |C| with exact moduli,
and Lemma 5 (c) the floating-point sum of the squared moduli |Ĉ_ij|² = Re² + Im². The code formed (a) with
`numpy.abs`, whose error is not bounded (`docs/proofs/fp_modulus-up.md`), and (c) as `np.abs(C)**2`. Since 3.3.0.dev0 (a) uses
`fp.abs_up` (≥ the exact moduli, Lemma M there) and (c) forms Re² + Im², as Lemma 5 (c) states; this also settles the
remark of the independent re-derivation on (c) (VERDICTS.md). For real data the computed values are unchanged. No
constant changes.

The per-state interval of Proposition 3 divides the ends by g with one step outward (`div_down`, `div_up`), and the
printed intervals and bounds are rounded outward in decimal (`outward.text_interval`, `outward.text_up`).

The statements and the proof also rely on these functions and module-level constants of the package: `fp.U`,
`fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.div_up`, `fp.fro_upper`, `fp.gamma_dot`, `fp.gamma_dot_up`,
`fp.lower_float`, `fp.max_nnz_per_row`, `fp.mul_up`.

## 4 Computational verification

`docs/proofs/verify_E-07.py` (seed 20261030, mpmath at 50 digits; comparison margin 10⁻⁴⁰, 10⁻¹⁴ where the code's
binary64 output is compared). Run of 2026-10-30:

| part | what is compared | cases | violations |
|---|---|---:|---:|
| A | Lemma 1 on random Hermitian A with a planted cluster and gap, random orthonormal Q̂ rotated towards the complement: ‖(I−P)Q̂‖_F ≤ ‖(I−P)R′‖_F/δ′ with δ′ the exact Ritz-to-rest distance | 60 | 0 |
| B | Lemma 2 (i) and (ii) with exact polar factors, η up to 0.5 | 110 | 0 |
| C | Proposition 1: exact sin θ_max ≤ s_DK (the code's function fed exact ingredients, n ≤ 11, g ≤ 3, rotations 10⁻⁶ … 10⁻¹, η up to 10⁻¹; adversarial: η ≈ 0.3–0.5, a 0.4-rad rotation, g = n − 1, exact eigenvectors); s_DK ≤ the Theorem 6 quotient ρ/(dist − ε*) in 100/100 random cases; **negative control**: dist overstated to 50 (an eigenvalue inside the claimed gap) undercuts sin θ in 20/20 cases | 100 random + 4 adversarial | 0 |
| D | Proposition 2 on random A, S with a planted commutator (S = commuting part + perturbation 10⁻⁶…10⁻¹): every eigenvalue of XᴴSX within D of an eigenvalue of S; Lemma 3 (alignment) on the same cases; the tight case A = diag(0, γ), S = c′σ_x, X = e₀ where the deviation equals c/γ exactly (equality, 20 cases); **negative control**: c halved in the tight case breaks the bound in 20/20 cases | 60 + 60 + 20 | 0 |
| E | Proposition 3 with exact projectors of random subspaces, claimed vectors rotated by up to 0.5 rad and scaled | 79 | 0 |
| F | Lemma 5 (a), (c): the code's commutator bound against the exact ‖[H,S]‖_∞ of random sparse real/complex H, S (scales 10⁻³…10³); the fidelity value against the exact trace, within the rounding term | 60 | 0 |
| G (2026-12-03) | Lemma 1′ on random clusters with the interval hypothesis checked exactly, and its equality case A = diag(0, d), Q̂ = (cos t, sin t)ᵀ (20 cases, equal to 10⁻⁴⁰); Proposition 1 with a model shift: H_spec = H_ref + Δ, ‖Δ‖₂ = σ exactly (each cluster vector coupled to its own complement vector, or a random Hermitian Δ), R and XᴴR from H_ref, P and dist from H_spec, exact sin θ_max ≤ s_DK,σ; **negative controls**: the shift omitted, the shift halved, δ′ measured from the claimed value in the equality case | 100 | 0 |

Total: 553 cases, 0 violations. Run of 2026-12-03 after the completion (seed 20261203,
`docs/proofs/runs/verify_E-07.txt`): A 60, B 116, C 105, D 80 + 60, E 79, F 60, G 100 cases, total 660, 0 violations;
every negative control detected (C 20/20, D 20/20; G: shift omitted 35 cases, halved 22, δ′ from the claimed value
20/20). In part G the Frobenius norm of (I − P)Q̂ exceeds s_DK,σ in 10 cases. Tests `tests/test_davis_kahan.py` (12;
the three added in review round 14 check the interval `certify` passes to the labels, the record for a cluster bound
that is not finite, and the hand-over of `underflow_check`; the two added in review round 17 check the statement for
positive and zero σ and the bound when a product or the quotient underflows): on the 8-site Heisenberg ring both bounds
are recorded and s_DK < s₆ for the singlet and the triplet (used: davis_kahan); the function bounds the exact sin θ on
40 planted matrices and the planted-gap negative control breaks it; approximate-symmetry labels for the exact S^z_total
(c = rounding, 4·10⁻¹⁴), for S^z_total + 10⁻³S^x₀ and with declared allowed values (all snap to the exact labels), the
hypothesis c covers the exact commutator norm, a 0.05 perturbation stays CERTIFIED with every label within D of an
eigenvalue of S, a 0.6 perturbation is INCONCLUSIVE (D ≥ 1/2), no reference matrix → NOT-CHECKED; fidelity of the
ground states at J2 = 0 and 0.1 contains |⟨ψ₁|ψ₂⟩|² (bound < 10⁻¹¹), the triplet subspaces' overlap contains tr(P₁P₂),
shape and missing-vector errors, and 20 planted rotations.

## 5 Analytic cross-check

1. *g = 1, exact normalisation.* η = 0, δ = 0, w′ = |xᴴr| (r the residual, which is orthogonal to x when μ is the
   Rayleigh quotient, so w′ = 0 up to rounding) and s_DK = ‖r‖/dist: the classical sin θ ≤ ‖r‖/gap for a single
   Ritz vector (Parlett 1998, Thm 11.7.1), while s₆ = (‖r‖ + (‖A‖ + |μ|)·0)/(dist − ‖r‖) = ‖r‖/(dist − ‖r‖) ≥ s_DK.
   For the 8-site singlet the run shows s_DK = 1.5·10⁻¹³ against s₆ = 3.7·10⁻¹³ with the same ‖R‖_F; the difference
   comes from the model-shift allowance (Theorem 6 enlarges ρ by 2.5σ, the Lipschitz constant of the S4 block,
   while ‖R‖_F grows by √(1+η)σ ≈ σ) and from the (‖A‖ + ‖Λ‖)δ term of ρ (≈ 10 · 8·10⁻¹⁶). Both are visible in
   `sin_theta_bounds`.
2. *Exact symmetry.* c = 0 (rounding only), so Proposition 2 gives D = (2s + 2s² + η)‖S‖ + ‖S‖w/(2γ₀) + rounding; for
   the singlet (s ≈ 10⁻¹³, w ≈ 10⁻¹³) D ≈ 10⁻¹² and the S^z label 0 snaps (test). Proposition 7 gives the second-order
   term 2s²‖S‖ instead of 2s‖S‖: Proposition 2 is weaker for exact symmetries, as expected from a first-order
   argument, and is the only one available when c > 0.
3. *Tight label case.* A = diag(0, γ), S = c′σ_x: [A, S] = γc′(e₁e₀ᵀ − e₀e₁ᵀ), ‖[A,S]‖₂ = γc′; the exact
   eigenvector e₀ has label 0 and the eigenvalues of S are ±c′: deviation c′ = c/γ exactly, so the bound (a) is
   attained (part D, 20 cases to 10⁻⁴⁰) and cannot be improved without further hypotheses.
4. *Fidelity of identical states.* X₁ = X₂ exact eigenvectors (s = η = 0): F̂ = g, tr(P₁P₂) = g, bound = rounding
   only; for orthogonal subspaces F̂ = 0. The planted-rotation test covers intermediate angles, where
   tr(P₁P₂) − F̂ is first order in the rotations and the bound g(s₁ + η₁) + g(1+η₁)(s₂ + η₂) is first order too.
5. *Equality in Lemma 1′.* A = diag(0, d), Q̂ = (cos t, sin t)ᵀ: H′ = d sin²t, (I − P)R′ = (0, d sin t cos²t)ᵀ and
   δ′ = d − d sin²t = d cos²t, so ‖(I − P)R′‖₂/δ′ = sin t = ‖(I − P)Q̂‖₂ and the constant cannot be improved (part G,
   20 cases). Measuring δ′ from the claimed value 0 (δ′ = d) instead of from the Ritz value undercuts sin t by the
   factor cos²t; this is why Proposition 1 subtracts w′ from dist.
6. *Why the spectral norm.* With each of g cluster vectors coupled by σ to its own complement vector (‖Δ‖₂ = σ), every
   column turns by about σ/dist, so ‖(I − P)Q̂‖₂ ≈ σ/dist and ‖(I − P)Q̂‖_F ≈ √g σ/dist, while s_DK,σ ≈ σ/dist when
   R_ref = 0: the bound holds for the spectral norm and not for the Frobenius norm (part G).

## 6 Status

Status: Verified under D-62 on 2026-12-12; content and mapped functions identical to 24b72fa (machine check:
docs/proofs/runs/verify_E-07_24b72fa.txt; independent re-derivation: VERDICTS.md row E-07_davis_kahan, GAP at 404ced2;
further re-derivation: docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 036e388; further
re-derivation: docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 83b6907; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES at 92e94b3; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 218ff9c; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 24b72fa; machine-check exceptions: Lemma 1, Lemma 2
(i) and (ii), Lemma 3, Proposition 2 (b), Proposition 3 and Lemma 5 (a) and (c) have no negative control, because parts
A, B, D, E and F check true instances only; Lemma 5 (b) is not exercised by the script; review: round 17c; rests on:
Lemma D of c12_labels.md at 24b72fa, Lemmas K and F, Corollary C12′ and Assumption C of labels_underflow.md at 24b72fa,
the model shift (Theorem A4) of appA_model-shift.md at 24b72fa, Theorem 2 of thm2_polar-factor.md at 24b72fa, Theorem 2′
of thm2prime_eps-star.md at 24b72fa, Theorem 6 of docs/theory.md and Proposition 7 of docs/theory.md (neither has a
derivation document) and the growth of the S4 cluster bounds with the model shift (Theorems 2′ and 4 for the operator
used, hypothesis √(1 + η) + δ < 2.5), which has no derivation document; remarks: all resolved except the open
conditions; open conditions: the eigensolver allowance of Lemma 5 (b) (LAPACK); the norm of S given by the caller; a
commutator bound given by the caller, checked for sign and real type only; Assumption C for complex data). Not a human
check. None of these is a re-derivation by an author. The record below keeps the status labels of D-12 that held when
each entry was written.

Derived on 2026-10-30; machine-checked (529 random + 24 adversarial cases, 0 violations; both negative
controls detected 20/20); independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict GAP, docs/proofs/VERDICTS.md); Sarang's check (D-12): pending.
Correction for complex moduli on 2026-11-18 (end of section 3; UNVERIFIED, D-12).
Completion on 2026-12-03: Lemma 1′ and the model shift in Proposition 1, the GAP of the independent re-derivation
(sections 1, 2, 4, 5; UNVERIFIED, D-12); re-derivation of the completion: done 2026-12-08 (written before the completed
proof was read, not a human check; Lemma 1′ AGREES, Proposition 1 with the model shift AGREES-WITH-REMARKS (observations
at subnormal and overflow magnitudes), the GAP resolved; docs/proofs/independent/E-07_davis_kahan.md, last section; run
docs/proofs/runs/adversarial_completions_e04_e05_e07.txt).
Review round 17 (2026-12-08): the statement text of `sin_theta_davis_kahan` names the spectral-norm form of Lemma 1′
when σ > 0 (section 3; `tests/test_davis_kahan.py`); the line numbers of section 3 follow the code (five ranges
of its second and third bullets kept the numbers of the other side of the merge 3cd2d34 until review round 17b).

Review round 17, further re-derivation (2026-12-08): every product and the quotient of Proposition 1 take one step
outward in the code (06d6731, with a test; section 3 at 92e94b3), after the script of the re-derivation at 83b6907
found the bound 0.0 where s_DK lies below the subnormal range; re-derived at 92e94b3 (AGREES).
