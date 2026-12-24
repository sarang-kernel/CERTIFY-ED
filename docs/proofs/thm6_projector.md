# Theorem 6 and Proposition 7 (projector of a certified cluster, observables and quantum numbers)

Derivation document in the D-59 format. Notation as in `docs/theory.md`, sections 3 and 4. ‖·‖ is the spectral norm and
‖·‖₁ the trace norm.

## 1 Statement

**Setting.** A is Hermitian, n × n. X is n × g with η := ‖XᴴX − I‖ < 1. Λ = diag(μ₁, …, μ_g) is real, R := AX − XΛ and
ρ := ‖R‖/√(1 − η), the radius of Theorem 2 (`docs/proofs/thm2_polar-factor.md`). M := (XᴴX)^{1/2} and Q̂ := XM⁻¹ is the
polar factor of X, for which Q̂ᴴQ̂ = I and ‖M⁻¹‖ ≤ (1 − η)^{−1/2} (same document). a₋ := min μ_j and a₊ := max μ_j.

**Hypotheses.** P is the orthogonal projector onto the span of the eigenvectors of g eigenvalues of A, counted with
multiplicity (the *cluster*), and

- (H1) every other eigenvalue of A has distance at least dist > 0 from the interval [a₋, a₊];
- (H2) s := ρ/dist < 1.

**Theorem 6.** Under (H1) and (H2),

    ‖Q̂Q̂ᴴ − P‖ ≤ s,   ‖XXᴴ − P‖ ≤ s + η,   |tr(XᴴOX) − tr(PO)| ≤ 2g‖O‖(s + η) for every Hermitian O.

The three bounds hold for every number s < 1 with ‖(I − P)Q̂‖ ≤ s in place of ρ/dist. (Nothing is assumed about the
distance of the cluster's own eigenvalues from [a₋, a₊]; in the code they lie within ρ of it.)

**Proposition 7.** Let in addition S be Hermitian with AS = SA, let q₁ ≤ … ≤ q_g be the eigenvalues of S on the range of P
(of UᴴSU for a matrix U with orthonormal columns that span it), and let m₁ ≤ … ≤ m_g be the eigenvalues of XᴴSX. Then

    |m_j − q_j| ≤ 2s²‖S‖ + (η/(1 − η))(1 + η)‖S‖   for j = 1, …, g,

and η/(1 − η) = 2κ + κ² for κ = (1 − η)^{−1/2} − 1. If the q_j belong to a set of real numbers with smallest distance h
and the right side is below h/2, then q_j is the element of the set nearest to m_j.

**Lemma R (rounding of the trace).** Let val be the real part of the trace of fl(Xᴴ fl(OX)) summed in any order, each
entry of the two products formed as a floating-point inner product (for complex data under Assumption C of
`docs/proofs/labels_underflow.md`), w the largest number of stored entries in a row of O, and
S := Σ_ij |X_ij| (|O||X|)_ij. In the model fl(a ∘ b) = (a ∘ b)(1 + δ) + ε with |δ| ≤ u and |ε| ≤ 2⁻¹⁰⁷⁵ (ε = 0 for
additions), if |X_ij| ≤ 2 and |O| has row width w, and if w + n + g + 7 ≤ 2²⁸ and w + 1 + ng ≤ 2⁵⁰,

    |val − Re tr(XᴴOX)| ≤ γ̇_{w+n+g−1} S + 8(w + 1)ng · 2⁻¹⁰⁷⁴,   S ≤ Ŝ/(1 − γ_{w+1+ng}) up to the same additive term,

where Ŝ is the computed value of S from upper moduli, γ_m = mu/(1 − mu), and γ̇_m = γ_m for real and 2γ_{m+4} for complex
data.

**Lemma S (a model shift).** Let H be Hermitian with ‖H − A‖ ≤ σ, and let ρ_A be an upper bound on ‖R‖/√(1 − η) for A.
Then ρ_H := ρ_A + σ√((1 + η)/(1 − η)) is an upper bound on ‖HX − XΛ‖/√(1 − η), so Theorem 2 and Theorem 6 hold for H with
ρ_H, and every eigenvalue of H is within σ of the eigenvalue of A of the same index.

## 2 Proof

**Step 1 (the claimed vectors).** Let Y₀ := (I − P)X. P commutes with A, so AY₀ − Y₀Λ = (I − P)R. Let c be the midpoint and
h the half-width of [a₋, a₊]; then ‖Λ − cI‖ = h. The eigenvalues of A on the range of I − P are those outside the cluster,
and by (H1) they have distance at least h + dist from c. The columns of Y₀ lie in the range of I − P, hence
‖(A − cI)Y₀z‖ ≥ (h + dist)‖Y₀z‖ for every z. From (A − cI)Y₀ = (I − P)R + Y₀(Λ − cI),
(h + dist)‖Y₀‖ ≤ ‖R‖ + h‖Y₀‖, so ‖Y₀‖ ≤ ‖R‖/dist. (This is the sin Θ theorem of Davis and Kahan for a spectrum that
surrounds an interval; its constant is 1. X need not be orthonormal.)

**Step 2 (the polar factor).** Y := (I − P)Q̂ = Y₀M⁻¹, so ‖Y‖ ≤ ‖Y₀‖‖M⁻¹‖ ≤ ‖R‖/(dist √(1 − η)) = ρ/dist = s.

**Step 3 (projectors of equal rank).** Q̂Q̂ᴴ and P are orthogonal projectors of rank g, by the definition of P and Q̂ᴴQ̂ = I. Let U have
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

**Proof of Lemma S.** HX − XΛ = R + (H − A)X and ‖X‖ ≤ √(1 + η), so ‖HX − XΛ‖ ≤ ‖R‖ + σ√(1 + η); divide by √(1 − η). The
last statement is Weyl's inequality. ∎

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
| η, ρ | `enclosure._cluster_bound` (Theorem 2); with a model shift, `shifted_cluster_bound` (Lemma S), whose six roundings `up` covers and whose product may be subnormal (+ ULP_MIN), and radii enlarged by the shift with `add_up` | ≥ exact |
| the cluster and (H1) | S3 is CERTIFIED on a window that holds the interval [JL, JU] strictly inside, and no other claimed enclosure meets [JL, JU]; [JL, JU] contains [a₋ − ρ, a₊ + ρ] and the enclosures of the members. The window holds as many eigenvalues as claimed pairs (S3) and the pairs are matched to distinct eigenvalues in their enclosures (S2), so the matching is a bijection; the g eigenvalues of the members lie in [JL, JU] and all others in enclosures that miss it, or outside the window | outward |
| dist | `dist = min(sub_down(a_, U_below), sub_down(L_above, b_))` with `U_below` the largest upper end of the enclosures below and the lower window edge, `L_above` the smallest lower end above and the upper edge | ≤ exact |
| s | `certify_eigenspace`: `up(rho / distance) + ULP_MIN`; no certificate when it is not below 1 | ≥ exact |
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
  non-orthonormal X; the three bounds of Theorem 6 with s = ρ/dist against the exact projector, for perturbed claimed values.
  Adversarial: the equality family of section 5 (ii), g = 1 and nearly dependent columns.
- Q: Proposition 7 with S a polynomial in a matrix that shares the eigenvectors of A, degenerate levels included.
- R: `certify_observable` on random and adversarial data (large g, cancelling entries, scales down to 2⁻¹⁰⁴⁹): the
  recorded value against the exact rational trace, and the recorded bound against the exact rounding error.
- S: Lemma S for a random Hermitian H − A with ‖H − A‖ = σ, its largest direction aligned with the cluster in half of the
  cases: ‖HX − XΛ‖/√(1 − η) against `shifted_cluster_bound`.
- Negative controls (each evaluates the weakened bound against the true value): the shift omitted; s halved in the equality family; ρ without the factor 1/√(1 − η) for a
  short vector; the bound without η for non-orthonormal X; the constant of Proposition 7 without its η term; an O with a
  rounding error that the count w + n + g − 1 allows and the count without g − 1 does not.

## 5 Analytic cross-check

(i) *One vector.* For g = 1, η = 0 and a unit vector x with residual r = ‖Ax − μx‖, the theorem is the classical bound
sin ∠(x, eigenvector) ≤ r/gap, and |⟨x|O|x⟩ − ⟨v|O|v⟩| ≤ 2‖O‖ sin ∠.
(ii) *Equality.* For A = diag(0, d), x = (cos t, sin t) and the claimed value μ = 0 the residual norm is d sin t, the
distance of the second eigenvalue from μ is d, and the quotient is sin t, the true value. With r·x in place of x,
0 < r < 1, ‖R‖ = r d sin t and 1 − η = r², so the factor 1/√(1 − η) is attained as well.
(iii) *Exact eigenvectors in a rotated basis.* For X = Q̂V with a unitary V, ρ may be positive although s = 0 is the truth,
when the μ_j differ, since R = Q̂(V(VᴴΛ₀V) − VΛ) then need not vanish. tr(XᴴOX) does not depend on V, which a single expectation value does.
(iv) *Quantum numbers.* The angle enters Proposition 7 in second order, because S has no matrix elements between the range
of P and its complement; for S = I the exact answer q_j = 1 and m_j an eigenvalue of XᴴX show that the η term is needed.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to d854f86 (machine check:
docs/proofs/runs/verify_thm6_projector_d854f86.txt; independent re-derivation: VERDICTS.md row thm6_projector, AGREES
at bb87e0a; further re-derivation: docs/proofs/independent/thm6_projector.md, ERROR at 9941aa8; further re-derivation:
docs/proofs/independent/thm6_projector.md, AGREES at ab7d1d7; further re-derivation:
docs/proofs/independent/thm6_projector.md, GAP at 63d4826; further re-derivation:
docs/proofs/independent/thm6_projector.md, AGREES at d854f86; machine-check exceptions: the matching distance of Lemma
S is not measured by the script; review: round 19; rests on: the statements of the derivation documents that its
content names, each of which has this status; remarks: all resolved except the open conditions; open conditions: the
eigensolver allowance (LAPACK); Assumption C for complex data (the order of evaluation of the sparse and BLAS kernels,
which the library does not check)). Not a human check.

Derived on 2026-12-22 from the statements of `docs/theory.md`, section 4, which gave no proof.
