# Theorem 6 and Proposition 7 (projector of a certified cluster, observables and quantum numbers)

Derivation document in the D-59 format. Notation as in `docs/theory.md`, sections 3 and 4. ‖·‖ is the spectral norm and
‖·‖₁ the trace norm.

## 1 Statement

**Setting.** A is Hermitian, n × n. X is n × g with η := ‖XᴴX − I‖ < 1. Λ = diag(μ₁, …, μ_g) is real. M := (XᴴX)^{1/2}
and Q̂ := XM⁻¹ is the polar factor of X. ρ ≥ 0 satisfies ‖AQ̂ − Q̂Λ‖ ≤ ρ (Theorem 2, polar-factor lemma,
`docs/proofs/thm2_polar-factor.md`). θ₁ ≤ … ≤ θ_g are the Ritz values, the eigenvalues of H′ := Q̂ᴴAQ̂.

**Hypotheses.**

- (H1) exactly g eigenvalues of A, counted with multiplicity, lie in an interval I, and P is the orthogonal projector onto
  the span of their eigenvectors;
- (H2) every Ritz value lies in I;
- (H3) every eigenvalue of A outside I has distance at least sep > 0 from the interval [θ₁, θ_g];
- (H4) s := ρ/sep < 1.

**Theorem 6.** Under (H1) to (H4),

    ‖Q̂Q̂ᴴ − P‖ ≤ s,   ‖XXᴴ − P‖ ≤ s + η,   |tr(XᴴOX) − tr(PO)| ≤ 2g‖O‖(s + η) for every Hermitian O.

The three bounds hold for every number s < 1 with ‖(I − P)Q̂‖ ≤ s in place of ρ/sep.

**Proposition 7.** Let in addition S be Hermitian with AS = SA, let q₁ ≤ … ≤ q_g be the eigenvalues of S on the range of P
(of UᴴSU for a matrix U with orthonormal columns that span it), and let m₁ ≤ … ≤ m_g be the eigenvalues of XᴴSX. Then

    |m_j − q_j| ≤ 2s²‖S‖ + (η/(1 − η))(1 + η)‖S‖   for j = 1, …, g,

and η/(1 − η) = 2κ + κ² for κ = (1 − η)^{−1/2} − 1. If the q_j belong to a set of real numbers with smallest distance h
and the right side is below h/2, then q_j is the element of the set nearest to m_j.

**Lemma D (the separation from data).** Let b ≥ w := ‖Q̂ᴴ(AQ̂ − Q̂Λ)‖, let a₋ = min μ_j and a₊ = max μ_j, and let every
eigenvalue of A outside I be at most a₋ − dist or at least a₊ + dist with dist > b. Then every Ritz value lies in
[a₋ − b, a₊ + b], and (H3) holds with sep = dist − b.

**Lemma R (rounding of the trace).** Let val be the real part of the trace of fl(Xᴴ fl(OX)) summed in any order, each
entry of the two products formed as a floating-point inner product (for complex data under Assumption C of
`docs/proofs/labels_underflow.md`), w the largest number of stored entries in a row of O, and
S := Σ_ij |X_ij| (|O||X|)_ij. In the model fl(a ∘ b) = (a ∘ b)(1 + δ) + ε with |δ| ≤ u and |ε| ≤ 2⁻¹⁰⁷⁵ (ε = 0 for
additions), if |X_ij| ≤ 2 and |O| has row width w, and if w + n + g + 7 ≤ 2²⁸ and w + 1 + ng ≤ 2⁵⁰,

    |val − Re tr(XᴴOX)| ≤ γ̇_{w+n+g−1} S + 8(w + 1)ng · 2⁻¹⁰⁷⁴,   S ≤ Ŝ/(1 − γ_{w+1+ng}) up to the same additive term,

where Ŝ is the computed value of S from upper moduli, γ_m = mu/(1 − mu), and γ̇_m = γ_m for real and 2γ_{m+4} for complex
data.

**Lemma S (a model shift).** Let H be Hermitian with ‖H − A‖ ≤ σ, let ρ = ‖R‖ + (‖A‖ + ‖Λ‖)δ, R = AX − XΛ, δ = 1 − √(1 − η),
be the bound of Theorem 2 for A (or any upper bound formed with upper bounds of its parts), ε* that of Theorem 2′, ε =
min(ρ, ε*), and l := √((1 + η)/(1 − η)) + (1 + η)/(1 − η). Then ρ + 2.5σ is an upper bound on ‖HQ̂ − Q̂Λ‖, ε + max(3.5, l)σ is
an upper bound on w for H and on the matching distance of Theorems 2 and 2′ for H, and every eigenvalue of H is within σ
of the eigenvalue of A of the same index.

## 2 Proof

**Step 1 (minimal residual).** Put R′ := AQ̂ − Q̂H′. Since Q̂ᴴQ̂ = I, Q̂ᴴR′ = 0. For a g × g matrix K,
AQ̂ − Q̂K = R′ + Q̂(H′ − K), and the two terms have orthogonal ranges, so ‖R′z‖ ≤ ‖(AQ̂ − Q̂K)z‖ for every vector z. With
K = Λ, ‖R′‖ ≤ ρ.

**Step 2 (the angle).** Let Y := (I − P)Q̂. P commutes with A, so AY − YH′ = (I − P)R′. Let c be the midpoint and h the
half-width of [θ₁, θ_g]; then ‖H′ − cI‖ = h. By (H1) the eigenvalues of A on the range of I − P are those outside I, and by
(H3) they have distance at least h + sep from c. (By (H2) the interval [θ₁, θ_g] lies in I, so no such eigenvalue lies
inside it, and the distance from the interval is the distance from its nearer end.) The columns of Y lie in the range of
I − P, hence ‖(A − cI)Yz‖ ≥ (h + sep)‖Yz‖. From (A − cI)Y = (I − P)R′ + Y(H′ − cI),
(h + sep)‖Y‖ ≤ ‖R′‖ + h‖Y‖, so ‖Y‖ ≤ ρ/sep = s. (This is the sin Θ theorem of Davis and Kahan for a spectrum that
surrounds an interval; its constant is 1.)

**Step 3 (projectors of equal rank).** Q̂Q̂ᴴ and P are orthogonal projectors of rank g, by (H1) and Q̂ᴴQ̂ = I. Let U have
orthonormal columns that span the range of P and C := UᴴQ̂, a g × g matrix. From ‖Q̂z‖² = ‖Cz‖² + ‖Yz‖² the singular
values of C satisfy σ_min(C)² = 1 − ‖Y‖². Write E := Q̂Q̂ᴴ − P and split a vector z = Pz + (I − P)z. Since
E = (I − P)Q̂Q̂ᴴ − P(I − Q̂Q̂ᴴ), and the two terms have orthogonal ranges,
‖Ez‖² = ‖(I − P)Q̂Q̂ᴴz‖² + ‖P(I − Q̂Q̂ᴴ)z‖² ≤ ‖Y‖²‖Q̂Q̂ᴴz‖² + ‖P(I − Q̂Q̂ᴴ)‖²‖(I − Q̂Q̂ᴴ)z‖². Here
‖P(I − Q̂Q̂ᴴ)‖² = ‖(I − Q̂Q̂ᴴ)U‖² = 1 − σ_min(Cᴴ)² = 1 − σ_min(C)² = ‖Y‖², because C is square. So
‖Ez‖² ≤ ‖Y‖²‖z‖² and ‖Q̂Q̂ᴴ − P‖ ≤ ‖Y‖ ≤ s.

**Step 4 (stored vectors).** XXᴴ − Q̂Q̂ᴴ = Q̂(M² − I)Q̂ᴴ has norm ‖M² − I‖ = ‖XᴴX − I‖ = η. The triangle inequality gives
the second bound.

**Step 5 (traces).** Z := XXᴴ − P is Hermitian of rank at most 2g, so ‖Z‖₁ ≤ 2g‖Z‖. tr(XᴴOX) = tr(XXᴴO), so
|tr(XᴴOX) − tr(PO)| = |tr(ZO)| ≤ ‖Z‖₁‖O‖ ≤ 2g‖O‖(s + η). Steps 3 to 5 use only ‖Y‖ ≤ s < 1, which gives the last
sentence of the theorem. ∎

**Step 6 (Proposition 7, the exact angle part).** S commutes with A and therefore with P, which is a polynomial in A. So
PS(I − P) = 0 and Q̂ᴴSQ̂ = Q̂ᴴPSPQ̂ + YᴴSY = CᴴŜC + YᴴSY with Ŝ = UᴴSU, whose eigenvalues are the q_j. C is nonsingular,
since σ_min(C)² ≥ 1 − s² > 0, and σ_max(C) ≤ 1. By Ostrowski's theorem (Horn and Johnson, *Matrix Analysis*, 2nd ed.,
Thm. 4.5.9) the j-th eigenvalue of CᴴŜC is ϑ_j q_j with 1 − s² ≤ ϑ_j ≤ 1, which differs from q_j by at most s²‖S‖. The
second term has norm at most ‖Y‖²‖S‖ ≤ s²‖S‖. Weyl's inequality adds the two: the sorted eigenvalues of Q̂ᴴSQ̂ lie within
2s²‖S‖ of the q_j.

**Step 7 (Proposition 7, the stored vectors).** With N := XᴴSX and G := M⁻¹ − I, Q̂ᴴSQ̂ = (I + G)N(I + G) =
N + GN + NG + GNG. The eigenvalues of M lie in [√(1 − η), √(1 + η)], so ‖G‖ ≤ max((1 − η)^{−1/2} − 1, 1 − (1 + η)^{−1/2}).
The first is the larger, because t ↦ t^{−1/2} is convex; so ‖G‖ ≤ κ. ‖N‖ ≤ ‖X‖²‖S‖ ≤ (1 + η)‖S‖. Hence
‖Q̂ᴴSQ̂ − N‖ ≤ (2κ + κ²)(1 + η)‖S‖, and (1 + κ)² = 1/(1 − η) gives 2κ + κ² = η/(1 − η). Weyl's inequality and Step 6 give
the bound. If it is below h/2, every element of the set other than q_j has distance above h/2 from m_j. ∎

**Proof of Lemma D.** H′ − Λ = Q̂ᴴ(AQ̂ − Q̂Λ) is Hermitian of norm w ≤ b. By Weyl's inequality the sorted Ritz values lie
within b of the sorted μ_j, so in [a₋ − b, a₊ + b]. An eigenvalue at most a₋ − dist has distance at least
(a₋ − b) − (a₋ − dist) = dist − b from that interval, and the same holds above. ∎

**Proof of Lemma S.** R_H := HX − XΛ = R + (H − A)X, ‖X‖ ≤ √(1 + η) and ‖H‖ ≤ ‖A‖ + σ, so the bound of Theorem 2 for H is at
most ρ + (√(1 + η) + δ)σ. Both √(1 + η) and δ increase with η < 1, so √(1 + η) + δ < √2 + 1 < 2.5. For Theorem 2′,
‖R_H‖ ≤ ‖R‖ + √(1 + η)σ and ‖XᴴR_H‖ ≤ ‖XᴴR‖ + ‖X‖²σ ≤ ‖XᴴR‖ + (1 + η)σ, so its bound for H is at most ε* + lσ. For numbers
a, b ≥ 0, min(ρ + aσ, ε* + bσ) ≤ min(ρ, ε*) + max(a, b)σ, and 2.5 < 3.5. This bounds the matching distance. For w =
‖Q̂ᴴ(HQ̂ − Q̂Λ)‖ = ‖Q̂ᴴHQ̂ − Λ‖: w ≤ ‖HQ̂ − Q̂Λ‖, which the first bound covers, and by step (ii) of the proof of Theorem 2′ w is at
most the sum of the last two terms of its bound; so w is at most the smaller of the two bounds for H. The last statement
is Weyl's inequality. ∎

**Proof of Lemma R.** *Real data.* Each entry of B := fl(OX) is an inner product of at most w terms:
|B − OX| ≤ γ_w|O||X| + w(1 + γ_w)2⁻¹⁰⁷⁵. Each diagonal entry of fl(XᴴB) is an inner product of n terms, and the trace adds
g numbers with g − 1 roundings. By Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., Lemma 3.3, the
relative factors compose, (1 + γ_w)(1 + γ_n)(1 + γ_{g−1}) ≤ 1 + γ_{w+n+g−1}, which gives the relative part. The additive
errors of the first product are multiplied by |X_ij| ≤ 2 and summed over ng entries, 2wng(1 + γ)2⁻¹⁰⁷⁵, and the second
product adds ng(1 + γ)2⁻¹⁰⁷⁵; together they are below 2(w + 1)ng · 2⁻¹⁰⁷⁴. *Complex data.* Under Assumption C an inner
product of k terms has relative constant √2 γ_{k+1}, and four real products per term underflow independently, which
multiplies the additive part by at most 4. (1 + √2γ_{w+1})(1 + √2γ_{n+1}) − 1 ≤ 2(γ_{w+1} + γ_{n+1} + γ_{w+1}γ_{n+1})
≤ 2γ_{w+n+2}, and with the trace (1 + 2γ_{w+n+2})(1 + γ_{g−1}) − 1 ≤ 2γ_{w+n+g+1} ≤ 2γ_{w+n+g+3} = γ̇_{w+n+g−1}.
*The computed sum.* All terms of Ŝ are non-negative and formed from moduli at least the exact ones. Each passes through at
most w roundings in |O||X|, one product, and at most ng − 1 additions, so Ŝ ≥ (1 − γ_{w+ng})S minus the additive errors,
and γ_{w+ng} ≤ γ_{w+1+ng}. ∎

## 3 Where the code implements it

`certify_ed/eigenspace.py` and the S4 block of `certify_ed/certify.py`, function `certify`.

| quantity | code | direction |
|---|---|---|
| η, ρ, and b = ε ≥ w | `enclosure._cluster_bound` (Theorems 2 and 2′); with a model shift, `shifted_cluster_bounds` (Lemma S), whose at most six roundings `up` covers, and radii enlarged by the shift with `add_up` | ≥ exact |
| (H1), (H2) | S3 is CERTIFIED on a window that holds the cluster interval [JL, JU] strictly inside and no other claimed enclosure meets [JL, JU]; [JL, JU] contains [a₋ − ε, a₊ + ε] and the enclosures of the members. The window holds as many eigenvalues as claimed pairs (S3) and the pairs are matched to distinct eigenvalues in their enclosures (S2), so the matching is a bijection; the g eigenvalues of the members lie in [JL, JU] and all others in enclosures that miss it | outward |
| dist, sep = dist − ε | `dist = min(sub_down(a_, U_below), sub_down(L_above, b_))`, `sep = sub_down(dist, eps)` (Lemma D) | ≤ exact |
| s | `certify_eigenspace`: `up(rho / separation)`, or the smaller bound of `docs/proofs/E-07_davis_kahan.md`, which bounds the same ‖(I − P)Q̂‖; no certificate when neither is below 1 | ≥ exact |
| s + η | `projector_error = up(s + eta)` | ≥ exact |
| Lemma R | `trace_rounding`: `gamma_dot(width + n + g + 2)` times `up(total / (1 - gamma(width + 1 + n * g)))` plus `16 (width + 1) n g ULP_MIN` | ≥ exact |
| 2g‖O‖(s + η) + rounding | `trace_bound`, `certify_observable`, which refuses an O that is not equal to its adjoint, with ‖O‖ ≤ `inf_norm_upper(O)`, or a bound given by the caller that is not below the largest component of an entry; the printed interval is rounded outward in decimal (`outward.text_interval`) | ≥ exact |
| Proposition 7 | `quantum_number_bound`, `certify_quantum_numbers` (evaluation in `docs/proofs/s4_quantum-numbers.md`), the label decision in `_label_decision` (`docs/proofs/labels_underflow.md`) | ≥ exact |

The three spare counts of `gamma_dot(width + n + g + 2)` against the w + n + g − 1 of Lemma R are a relative margin of at
least 3/(w + n + g + 2), which exceeds the few roundings that form the constant, the product and the sum. |X_ij| ≤ 2 holds
because ‖X‖² ≤ 1 + η < 2. S commuting with A is decided exactly before Proposition 7 is used (`commutes_diagonal`,
`commutes_signed_permutation`; `su2.su2_structural` for the declared model, which sums the couplings of a pair as rational numbers. It is used only when S1 is CERTIFIED, so that the cluster is one of that model, and when S²
does not leave the state set, `declared.contributions_leave`, so that the restricted S² has the eigenvalues S(S + 1)).

## 4 Computational verification

`docs/proofs/verify_thm6_projector.py` (mpmath at 60 digits; exact rationals for Lemma R):

- T: random Hermitian A with a planted cluster (real and complex, n ≤ 8, g ≤ 4, also a cluster between two outer groups),
  non-orthonormal X; the three bounds of Theorem 6 with s = ρ/sep, and Lemma D, against the exact projector. Adversarial:
  an equality family in dimension 2, g = 1 and nearly dependent columns.
- Q: Proposition 7 with S a polynomial in a matrix that shares the eigenvectors of A, degenerate levels included.
- R: `certify_observable` on random and adversarial data (large g, cancelling entries, scales down to 2⁻¹⁰⁴⁹): the
  recorded value against the exact rational trace, and the recorded bound against the exact rounding error.
- S: Lemma S for a random Hermitian H − A with ‖H − A‖ = σ, its largest direction aligned with the cluster in half of the
  cases: ‖HQ̂ − Q̂Λ‖ and w against `shifted_cluster_bounds`.
- Negative controls (each evaluates the weakened bound against the true value): the shift omitted; s halved in the equality family; the bound without η for non-orthonormal X; the constant of
  Proposition 7 without its η term; sep measured from the claimed values without b (Lemma D); an O with a rounding error
  that the count w + n + g − 1 allows and a hundredth of it does not.

## 5 Analytic cross-check

(i) *One vector.* For g = 1, η = 0 and a unit vector x with residual r = ‖Ax − μx‖, the theorem is the classical bound
sin ∠(x, eigenvector) ≤ r/gap, and |⟨x|O|x⟩ − ⟨v|O|v⟩| ≤ 2‖O‖ sin ∠.
(ii) *Equality.* For A = diag(0, d), x = (cos t, sin t), Q̂ = x and K = θ = d sin²t the residual is d sin t cos t, the
distance of the second eigenvalue from θ is d cos²t, and the quotient is tan t ≥ sin t; it is attained to first order as
t → 0.
(iii) *Exact eigenvectors in a rotated basis.* For X = Q̂V with a unitary V, ρ may be positive although s = 0 is the truth,
when the μ_j differ; the bound E-07 removes this term. tr(XᴴOX) does not depend on V, which a single expectation value does.
(iv) *Quantum numbers.* The angle enters Proposition 7 in second order, because S has no matrix elements between the range
of P and its complement; for S = I the exact answer q_j = 1 and m_j an eigenvalue of XᴴX show that the η term is needed.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to ab7d1d7 (machine check:
docs/proofs/runs/verify_thm6_projector_ab7d1d7.txt; independent re-derivation: VERDICTS.md row thm6_projector, AGREES
at bb87e0a; further re-derivation: docs/proofs/independent/thm6_projector.md, ERROR at 9941aa8; further re-derivation:
docs/proofs/independent/thm6_projector.md, AGREES at ab7d1d7; machine-check exceptions: the matching distance of Lemma
S is not measured by the script; review: round 18; rests on: the statements of the derivation documents that its
content names, each of which has this status; remarks: all resolved except the open conditions; open conditions: the
eigensolver allowance (LAPACK); Assumption C for complex data (the order of evaluation of the sparse and BLAS kernels,
which the library does not check)). Not a human check.

Derived on 2026-12-22 from the statements of `docs/theory.md`, section 4, which gave no proof.
