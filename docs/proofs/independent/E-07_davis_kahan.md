# Independent re-derivation: E-07 / C-12 / C-13 (Davis–Kahan sin Θ, approximate-symmetry labels, fidelities)

Not a human check. Written from sections 1 and 3 of `docs/proofs/E-07_davis_kahan.md` only (section 2 read afterwards;
comparison at the end). Notation as there. Classical facts: Davis–Kahan sin Θ theorem (Davis & Kahan 1970; Stewart & Sun
1990 Thm V.3.6: if the spectrum of H′ lies in [α, β] and the eigenvalues of A outside the set lie outside (α − δ′, β +
δ′), then ‖(I − P)Q̂‖ ≤ ‖R′‖/δ′ in every unitarily invariant norm; the Frobenius form needs only pointwise separation);
Weyl; Ostrowski (Horn & Johnson Thm 4.5.9); the residual theorem (Parlett Thm 4.5.1: a unit v with ‖Sv − mv‖ ≤ r has an
eigenvalue of S within r of m); Hölder |tr(AB)| ≤ ‖A‖₁‖B‖₂; ‖P₁ − P₂‖₂ = ‖(I − P₂)P₁‖₂ for equal-rank orthogonal
projectors (Stewart & Sun Thm I.5.5).

## Proofs

**Lemma 1.** Write A = A₁ ⊕ A₂ on range P ⊕ range(I − P). Multiply R′ = AQ̂ − Q̂H′ by (I − P): (I − P)R′ = A₂Y − YH′ with
Y := (I − P)Q̂ (A commutes with P). In eigenbases of A₂ (eigenvalues α_i) and H′ (eigenvalues h_j) this reads
Y_ij(α_i − h_j) = ((I − P)R′)_ij with |α_i − h_j| ≥ δ′, so ‖Y‖_F ≤ ‖(I − P)R′‖_F/δ′ ≤ ‖R′‖_F/δ′ (unitary invariance of
‖·‖_F; ‖(I − P)R′‖_F ≤ ‖R′‖_F). ∎ (Pointwise separation suffices for the Frobenius norm; the 2-norm version needs
the interval hypothesis, which Proposition 1's setting also provides — used below for the model shift.)

**Lemma 2.** (i) R = AQ̂M − Q̂MΛ and (I − Q̂Q̂ᴴ)Q̂ = 0 give (I − Q̂Q̂ᴴ)R = (I − Q̂Q̂ᴴ)AQ̂M, i.e. (I − Q̂Q̂ᴴ)AQ̂ = (I − Q̂Q̂ᴴ)RM⁻¹;
AQ̂ − Q̂H′ = (I − Q̂Q̂ᴴ)AQ̂, so ‖R′‖_F ≤ ‖R‖_F‖M⁻¹‖₂ ≤ ‖R‖_F/√(1−η). (ii) Q̂ᴴAX = Q̂ᴴR + Q̂ᴴXΛ, i.e. H′M = Q̂ᴴR + MΛ, so
H′ = Q̂ᴴRM⁻¹ + MΛM⁻¹ and H′ − Λ = M⁻¹XᴴRM⁻¹ + [M − I, Λ − ζI]M⁻¹ for any scalar ζ (Q̂ᴴ = M⁻¹Xᴴ; [M, Λ] = [M − I, Λ − ζI]).
With ζ the midpoint of [min μ, max μ]: ‖[M − I, Λ − ζI]‖₂ ≤ 2δ·spread/2, hence ‖H′ − Λ‖₂ ≤ ‖XᴴR‖₂/(1−η) +
δ·spread/√(1−η) = w′. ∎

**Proposition 1.** H′ and Λ are Hermitian g × g with ‖H′ − Λ‖₂ ≤ w′, so (Weyl) every eigenvalue of H′ lies in
[min μ − w′, max μ + w′]; every eigenvalue of A outside the cluster is at distance ≥ dist from [min μ, max μ], hence
≥ dist − w′ =: δ′ > 0 from every eigenvalue of H′ (and outside the interval's δ′-neighbourhood). Lemma 1 with
Lemma 2 (i): ‖(I − P)Q̂‖_F ≤ ‖R‖_F/(√(1−η)(dist − w′)). Since rank P = g = rank Q̂Q̂ᴴ, sin θ_max = ‖Q̂Q̂ᴴ − P‖₂ =
‖(I − P)Q̂‖₂ ≤ ‖(I − P)Q̂‖_F. ∎
*Model shift.* The statement is about H_spec = A + Δ, ‖Δ‖₂ ≤ σ, while R, XᴴR are computed for A. R_spec = R + ΔX,
XᴴR_spec = XᴴR + XᴴΔX, so ‖XᴴR_spec‖₂ ≤ ‖XᴴR‖₂ + (1+η)σ (as the code adds), but ‖ΔX‖_F ≤ σ‖X‖_F ≤ σ√(g(1+η)) — the
Frobenius increment is √g times the σ√(1+η) that section 3 states (that is a 2-norm bound). The code's bound is
nevertheless valid: use the 2-norm sin Θ theorem (interval separation holds as shown), ‖R′_spec‖₂ =
‖(I − Q̂Q̂ᴴ)(A + Δ)Q̂‖₂ ≤ ‖R‖₂/√(1−η) + σ ≤ (‖R‖_F + σ√(1+η))/√(1−η), with δ′ computed from the shifted w′. So
sin θ_max ≤ (‖R‖_F + σ√(1+η))/(√(1−η)(dist − w′_spec)) holds, by a different route than the document's.

**Lemma 3.** C := QᴴQ̂ = UK, K = (CᴴC)^{1/2} ⪰ 0, singular values of C = cos θ_i ≥ cos θ_max ≥ √(1 − s²).
Q̂ − QU = (I − P)Q̂ + Q(C − U) = (I − P)Q̂ + QU(K − I); ‖(I − P)Q̂‖₂ = sin θ_max ≤ s and ‖K − I‖₂ = 1 − cos θ_max ≤
1 − √(1 − s²) ≤ s². ∎

**Proposition 2.** (a) Let y be a unit eigenvector of QᴴSQ, QᴴSQy = m y, v := Qy (unit, in range P). PSv = Q(QᴴSQ)y =
mv, so Sv − mv = (I − P)Sv. Put A′ := A − ζI (ζ the midpoint of J): A′ maps range P to itself with ‖A′v‖ ≤ w/2 (its
eigenvalues there lie in [−w/2, w/2]) and on range(I − P) its eigenvalues have modulus ≥ γ₀. Then
(I − P)[A′, S]v = (I − P)A′Sv − (I − P)SA′v = A′(I − P)Sv − (I − P)SA′v, so γ₀‖(I − P)Sv‖ ≤ ‖A′(I − P)Sv‖ ≤ c + ‖S‖₂w/2,
and the residual theorem gives an eigenvalue q of S with |q − m| ≤ (c + ‖S‖₂w/2)/γ₀. (b) XᴴSX = M(Q̂ᴴSQ̂)M with M ≻ 0,
spectrum in [√(1−η), √(1+η)]: Ostrowski gives |λ_i(XᴴSX) − λ_i(Q̂ᴴSQ̂)| ≤ η|λ_i(Q̂ᴴSQ̂)| ≤ η‖S‖₂ for each sorted
index. With E := Q̂ − QU (Lemma 3), Q̂ᴴSQ̂ − Uᴴ(QᴴSQ)U = Q̂ᴴSE + EᴴSQU, of norm ≤ 2(s + s²)‖S‖₂, and Uᴴ(QᴴSQ)U has the
eigenvalues m_i; Weyl gives |λ_i(Q̂ᴴSQ̂) − m_i| ≤ 2(s + s²)‖S‖₂. Together |m̂_i − m_i| ≤ (2s + 2s² + η)‖S‖₂. ∎
*γ₀ in the code.* γ₀ = sep + w/2 bounds the midpoint distance only if J = [a − ε, b + ε] with ε the quantity
subtracted in sep = dist − ε (dist measured from [a, b] = [min μ, max μ]). The code's J also contains the members'
S2 enclosures μ_i ± (rad_i + σ); for S4 clusters these radii are the cluster radius ε (S2 'cluster' method) and
ε is enlarged by lip·σ ≥ 3.5σ > σ, so J = [a − ε, b + ε] and γ₀ is correct. A direct γ₀ = min(ζ − U_below, L_above − ζ)
would not depend on this coincidence (remark).

**Proposition 3.** tr(P₁P₂) − tr(X₁X₁ᴴX₂X₂ᴴ) = tr((P₁ − X₁X₁ᴴ)P₂) + tr(X₁X₁ᴴ(P₂ − X₂X₂ᴴ)); Hölder with ‖P₂‖₁ = g and
‖X₁X₁ᴴ‖₁ = tr(X₁ᴴX₁) = Σ m_i² ≤ g(1+η₁) gives the two terms. tr(X₁X₁ᴴX₂X₂ᴴ) = tr((X₁ᴴX₂)(X₁ᴴX₂)ᴴ) = ‖X₁ᴴX₂‖_F²;
0 ≤ tr(P₁P₂) = ‖P₁P₂‖_F² ≤ g. ∎

**Lemma 5.** (a) |fl(HS) − HS| ≤ γ̇_{w_H}|H||S| entrywise (rows of H have ≤ w_H nonzeros; complex via Higham's
constants as in my C-04 note), the subtraction adds a relative u: total ≤ γ̇_{w_H+1}|H||S| + γ̇_{w_S+1}|S||H|
(γ_a + u + uγ_a ≤ γ_{a+1}; for the complex constant 2γ_{a+4} + u(1 + 2γ_{a+4}) ≤ 2γ_{a+5}). [H, S] is anti-Hermitian
for Hermitian H, S, hence normal: ‖·‖₂ = ρ ≤ ‖·‖_∞ ≤ ‖|C| + E‖_∞. (b) fl(Xᴴ(SX)): |·− XᴴSX| ≤ γ̇_{w_S+n}|X|ᵀ|S||X|
(two stages, Higham constants), ‖|X|ᵀ|S||X|‖₂ ≤ ‖X‖_F²‖|S|‖₂ ≤ ‖X‖_F²‖S‖_∞ (|S| symmetric), ‖X‖_F² ≤ g(1+η); the
Hermitian-part rounding adds u relative. (c) |Ĉ − X₁ᴴX₂| ≤ γ̇_n|X₁|ᵀ|X₂| entrywise, ‖·‖_F ≤ γ̇_n‖X₁‖_F‖X₂‖_F = e;
|‖Ĉ‖² − ‖C‖²| = (‖Ĉ‖ + ‖C‖)|‖Ĉ‖ − ‖C‖| ≤ (2‖Ĉ‖_F + e)e; summing g² squared moduli each formed as re² + im² (two
products, one addition) and accumulated: relative ≤ (1+u)²(1+γ_{g²−1}) − 1 ≤ γ_{g²+1} ≤ γ_{g²+2}. ∎
*Remark.* The code forms the squared moduli as `np.abs(C) ** 2` (a `hypot` followed by a square); if the
platform's `hypot` is only faithfully rounded (≤ 1 ulp, i.e. up to 2u relative), the per-term error is up to
(1+2u)²(1+u) − 1 ≈ 5u against the 3u that γ_{g²+2} leaves beyond the summation — a formal shortfall of ~2u on a
term that is itself ~u‖Ĉ‖²; `C.real**2 + C.imag**2` matches the lemma exactly.

## Code (current files)

* `sin_theta_davis_kahan` (davis_kahan.py 47–67): inputs from `enclosure._cluster_bound` 486–513 (`R_fro` = Rg_fro,
  the 2-norm of the vector of per-column residual upper bounds ≥ ‖R‖_F; `XR` ≥ ‖XᴴR‖₂ (Theorem 2′ accounting,
  checked in my thm2prime note); `delta` = up(1 − √(1−η)) + 4u; `spread` rounded up). Shift 56–58 (`add_up`, `up`),
  inv_sqrt/inv 59–60 (`up`, three roundings each), w′ 61 (`up`, four roundings), gap 62 (`sub_down`), s 65 (`up`).
  Hook: certify.py 1326–1338: `dist` from [a_, b_] to the outward ends of the other enclosures / window edges
  (S3's complete window makes every other eigenvalue lie there), `sub_down`; `sep = dist − eps` (1331);
  `certify_eigenspace(..., sin_theta_alt=s_dk)` (1338) → eigenspace.py 90–112: s₆ = up(ρ/sep), s = min, both
  recorded; `projector_error = up(s + η)`.
* `commutator_bound` 72–92: as Lemma 5 (a) with the absolute products' underestimation undone by up(1/(1 − γ̇));
  `inf_norm_upper(|C| + E)`, `up`. The reference H is `Href` (spec matrix) or the stored operator (certify.py 1372) —
  for a stored operator that is Hermitian only up to rounding the anti-Hermiticity of the exact commutator, and
  hence ‖·‖₂ ≤ ‖·‖_∞, holds only up to that rounding (remark).
* `approximate_symmetry_label` 95–163: M symmetrised (112), rounding 121–122 (γ̇_{w_S+n+4}·‖S‖_∞(1+η)g(1+4u) +
  10g²u‖S‖(1+η), the eigvalsh assumption recorded in the basis text), w rounded up (124), γ₀ = sep + w/2 rounded
  down (125), geom/sym with `up` (130–131), D by `add_up` (132); snapping requires D < half spacing (144–148).
* `certified_fidelity` 168–201: e (188; two products, covered by the (1+4u) of 190), cf = fro_upper(Ĉ) (189), rnd
  (190, `up`), proj (191, `up`), bound `add_up` (192), interval clipped to [0, g] with `sub_down`/`add_up`
  (193–194). `fidelity_from_certificates` 212–229 reads `sin_theta_bound`, `eta` of CERTIFIED S4 clusters.
* Section 3's line numbers are those of `track/new-statements`; the current ones are given above.

### Comparison with section 2 (read after the above)

Lemmas 1–3, Propositions 1–3 and Lemma 5 agree with my derivations step by step (same eigenbasis argument for
Lemma 1, same polar identities, the same commutator trick for Proposition 2 (a), Ostrowski + alignment for (b),
Hölder for Proposition 3).

**GAP (model shift in Proposition 1).** Section 2 does not treat the model shift; section 3 justifies the code's
increments by "R changes by at most σ‖X‖₂ ≤ σ√(1+η)". For the *Frobenius* norm used by Lemma 1 the increment is
‖ΔX‖_F ≤ σ‖X‖_F ≤ σ√(g(1+η)) — larger by √g for g ≥ 2, so the written route does not prove the implemented bound.
The bound is nevertheless valid: the 2-norm sin Θ theorem applies (the spectrum of H′_spec lies in
[a − w′, b + w′] and the other eigenvalues outside its (dist − w′)-neighbourhood — exactly the interval hypothesis
section 2 says "is not used"), and ‖R′_spec‖₂ ≤ ‖R‖_F/√(1−η) + σ ≤ (‖R‖_F + σ√(1+η))/√(1−η). My adversarial run
includes the Frobenius worst case (ΔX = σY with Y orthonormal, g up to 4): 67 cases, 0 violations. Correction:
proof text only (add the 2-norm argument, or change the Frobenius increment to σ√(g(1+η)) — the latter would
loosen s_DK and is not needed).

**Remarks.** (1) `certified_fidelity` forms the squared moduli as `np.abs(C) ** 2`; Lemma 5 (c)'s γ_{g²+2} assumes
re² + im² (a faithfully rounded `hypot` can cost ~2u more per term) — a formal shortfall on a term of relative size
u; `C.real**2 + C.imag**2` matches the lemma. (2) γ₀ = sep + w/2 is the midpoint distance only because the code's J
equals [a − ε, b + ε] (the members' S2 radii are the cluster radius and ε carries ≥ 3.5σ ≥ σ); a direct
γ₀ = min(ζ − U_below, L_above − ζ) would not rest on that. (3) The two-stage complex rounding constant γ̇_{w_S+n} in
Lemma 5 (b) needs the Higham-constant composition (my C-04 note); the code's index shift +4 covers it. (4) For a
stored reference operator that is Hermitian only up to rounding, the anti-Hermiticity of the exact commutator —
and ‖·‖₂ ≤ ‖·‖_∞ — holds up to that rounding. (5) Section 3 line numbers are those of `track/new-statements`.

**Verdict: GAP** (model-shift increment of ‖R‖_F in Proposition 1 not justified as written; the implemented bound
holds by the 2-norm sin Θ theorem; no certified bound affected).

### Runs

* `python docs/proofs/verify_E-07.py 11` (positional seed; fixed sizes): A 60, B 114, C 104 (+ negative control
  20/20), D 60 + 20 tight + 60 alignment (+ negative control 20/20), E 79, F 60; TOTAL 557 cases, 0 violations (49 s).
* `python docs/proofs/independent/adversarial_E-07_davis_kahan.py --cases 100 --seed 83`: Proposition 1 90 cases
  (10 skipped: η ≥ 1 or Ritz values not separated) + 67 model-shift cases with ‖ΔX‖_F = σ√g, Lemma 3 100 (s up to
  ~1, g = n − 1), Proposition 2 97 (c from 0 to 1e-2·‖S‖, w = 0 and w > 0) + `approximate_symmetry_label` end to end
  97, Proposition 3 / `certified_fidelity` 99 (identical, orthogonal and generic subspaces, g ≤ 3), Lemma 5 (a)
  `commutator_bound` 100 (±1 and 1 + 2⁻⁵² entries, scales 10^±30, diagonal S); 0 violations (79 s). Two oracle
  defects fixed on the way (binary64-orthonormal planted bases; mp roundoff of an exactly zero angle) — test
  artefacts.

## Re-derivation of the completion (2026-12-08)

Not a human check. Written from the current statement and the code of branch docs/d62-proofs only; the author's
completed proof not read; the comparison follows below once written.

### Proofs

**Lemma 1′ (sin Θ, spectral-norm form).** Hypotheses: A Hermitian n × n, Q̂ (n × g) with Q̂ᴴQ̂ = I,
H′ = Q̂ᴴAQ̂, R′ = AQ̂ − Q̂H′, P the spectral projector of A onto a set S of its eigenvalues (with its full
multiplicity), eigenvalues of H′ ⊆ [α, β], and every eigenvalue of A not in S outside (α − δ′, β + δ′), δ′ > 0.
Write A = PAP + (I−P)A(I−P) (P commutes with A). Set Y := (I − P)Q̂. Then
(I − P)R′ = (I − P)AQ̂ − (I − P)Q̂H′ = A₂Y − YH′ with A₂ := (I − P)A(I − P) restricted to range(I − P).
So Y satisfies the Sylvester equation A₂Y − YH′ = (I − P)R′. The spectrum of A₂ (on range(I−P)) is the set of
eigenvalues of A not in S, hence disjoint from [α, β] and at distance ≥ δ′ from it; the spectrum of H′ lies in
[α, β]. Both A₂ and H′ are Hermitian, so by the Davis–Kahan sin Θ theorem in the form "spectrum of A₂ separated
from an interval containing the spectrum of H′ by δ′" (equivalently: the Sylvester operator T(Y) = A₂Y − YH′ has
‖T⁻¹‖₂ ≤ 1/δ′ when the spectra are separated by δ′ and *one of the two is contained in an interval disjoint from
a δ′-neighbourhood of the other*), ‖Y‖₂ ≤ ‖(I − P)R′‖₂/δ′. The interval hypothesis is what makes the 2-norm
version hold with the plain separation δ′; it is needed (the unrestricted 2-norm Sylvester bound costs a factor
π/2). Finally ‖(I − P)R′‖₂ ≤ ‖I − P‖₂‖R′‖₂ = ‖R′‖₂ since I − P is an orthogonal projector. **Verified as stated.**
Remark: the chain uses ‖(I−P)Q̂‖₂ = sin θ_max, which holds because P and Q̂Q̂ᴴ have equal rank g (stated in the
notation).

**Proposition 1 (no model shift).** From Lemma 2 (i), with R′ = AQ̂ − Q̂H′ = (I − Q̂Q̂ᴴ)AQ̂, one has
‖R′‖_F ≤ ‖R‖_F/√(1−η) and ‖R′‖₂ ≤ ‖R‖₂/√(1−η) ≤ ‖R‖_F/√(1−η) by the same identity (I − Q̂Q̂ᴴ)RM⁻¹ and
‖M⁻¹‖₂ ≤ (1−η)^{−1/2}. By Lemma 2 (ii) the eigenvalues of H′ lie within w′ of those of Λ, hence in
[a − w′, b + w′] with [a, b] = [min μ, max μ]. Every other eigenvalue of A is at distance ≥ dist from [a, b],
hence outside (a − w′ − δ′, b + w′ + δ′) with δ′ := dist − w′ > 0. Lemma 1′ (with α = a − w′, β = b + w′) gives
sin θ_max ≤ ‖R′‖₂/(dist − w′) ≤ ‖R‖_F/(√(1−η)(dist − w′)). **Verified as stated**, and the Frobenius route
(Lemma 1) gives the same constant here since ‖R′‖_F ≤ ‖R‖_F/√(1−η) directly; both routes agree without a shift.

**Proposition 1, model shift (S1).** Hypotheses: A := H_spec Hermitian, ‖H_spec − H_ref‖₂ ≤ σ, R_ref := H_refX − XΛ,
η = ‖XᴴX − I‖₂ < 1, dist a lower bound on the distance from [a, b] to the non-cluster eigenvalues of H_spec,
P the spectral projector of H_spec onto the g cluster eigenvalues. Put Δ := H_spec − H_ref, ‖Δ‖₂ ≤ σ, and
R := H_specX − XΛ = R_ref + ΔX. Then
  ‖XᴴR‖₂ ≤ ‖XᴴR_ref‖₂ + ‖XᴴΔX‖₂ ≤ ‖XᴴR_ref‖₂ + ‖X‖₂²σ ≤ ‖XᴴR_ref‖₂ + (1+η)σ,
since ‖X‖₂² = ‖XᴴX‖₂ ≤ 1 + η. Hence Lemma 2 (ii) gives ‖H′ − Λ‖₂ ≤ w′_σ as stated.
For the numerator, the earlier finding is the point. The Frobenius route needs
‖R‖_F ≤ ‖R_ref‖_F + ‖ΔX‖_F, and ‖ΔX‖_F ≤ ‖Δ‖₂‖X‖_F ≤ σ√(g(1+η)) only — the stated increment √(1+η)σ is a
**2-norm** increment: ‖ΔX‖₂ ≤ σ‖X‖₂ ≤ σ√(1+η). So the statement's numerator ‖R_ref‖_F + √(1+η)σ is *not* an
upper bound on ‖R‖_F in general. The statement now says this explicitly and routes the proof through Lemma 1′:
with R′ = (I − Q̂Q̂ᴴ)AQ̂ = (I − Q̂Q̂ᴴ)RM⁻¹,
  ‖R′‖₂ ≤ ‖R‖₂/√(1−η) ≤ (‖R_ref‖₂ + ‖ΔX‖₂)/√(1−η) ≤ (‖R_ref‖_F + √(1+η)σ)/√(1−η),
using ‖R_ref‖₂ ≤ ‖R_ref‖_F. The interval hypothesis of Lemma 1′ holds with [α, β] = [a − w′_σ, b + w′_σ] and
δ′ = dist − w′_σ > 0, exactly as in the unshifted case. Hence sin θ_max ≤ s_DK,σ. **Verified as stated**, with the
essential hypothesis that the numerator is used as a *2-norm* bound; the parenthetical in the statement names it.
The earlier GAP is therefore resolved at the level of the statement: the inequality is true, the route is Lemma 1′,
and the Frobenius alternative would need √(g(1+η))σ — which the statement now says.

**Monotonicity (needed for the code).** The code is fed upper bounds R_fro ≥ ‖R_ref‖_F, XR ≥ ‖XᴴR_ref‖₂,
delta ≥ δ, spread ≥ spread(μ) and a lower bound dist. s_DK,σ is nondecreasing in R_fro, XR, delta, spread and σ and
nonincreasing in dist on the region gap > 0, so substituting the bounds for the exact quantities only increases the
result. This is the hypothesis that makes the code's use of enclosures legitimate; it is not stated but is needed.

### Code

`davis_kahan.py`: refusal on η ∉ [0,1) or dist ≤ 0 at lines 57–58 (Lemma 1′ needs η < 1 for M⁻¹ and δ′ > 0).
Model-shift increments at lines 60–61: `R_fro ← add_up(R_fro, up(√(1+η)·σ))` is the 2-norm increment √(1+η)σ of
the statement, each operation rounded up (`up` after the floating √, then `add_up`); `XR ← add_up(XR, up((1+η)σ))`
is the (1+η)σ of w′_σ. Note `math.sqrt(1+η)` is computed in binary64: fl(1+η) ≥ 1+η is not guaranteed, but
`up(·)` after the product moves the result one ulp up, which covers the ≤ 2u relative error of fl(√(fl(1+η)))·σ —
a one-ulp guard against a ≤ 2u relative deficit is sufficient at these magnitudes. Lines 62–63: `inv_sqrt =
up(1/√(1−η))` and `inv = up(1/(1−η))` are rounded up (both appear only in upward-rounded products). Line 64:
`w_prime = up(XR·inv + delta·spread·inv_sqrt)`; the inner products and the sum are plain binary64 with a single
outward guard at the end — three roundings of relative u each are not covered by one `up` in the worst case, but
the terms are already upper bounds and `up` adds one ulp; this is **slack-dependent, see Findings**. Line 65:
`gap = sub_down(dist, w_prime)` rounds the separation down (safe). Line 66–67: refusal when gap ≤ 0, matching the
hypothesis dist > w′_σ. Line 68: `s = up(R_fro·inv_sqrt/gap)`, numerator and division rounded up with one guard —
same remark as line 64.

`certify.py` S4: lines 1659–1663 form `dist` from the outward endpoints of the other claimed pairs
(`hi_o`, `lo_o`) and the window, with `sub_down`, so `dist` is a lower bound on the distance from [a_, b_] to the
other *claimed* eigenvalues; line 1654 refuses when the cluster interval clashes with another pair or the window
edge, which is what makes `dist` a bound on the distance to *all* other eigenvalues of A (S3 completeness supplies
the rest). Line 1669–1670 passes `model_shift=eps_s3`, the S1 model shift, so the increments of lines 60–61 apply
with σ = eps_s3. Line 1671 feeds the result to `certify_eigenspace` as `sin_theta_alt`, which takes min with the
Theorem 6 bound — both proven, so the minimum is valid.

### Comparison with section 2 (read after the above)

**Lemma 1′.** The author proves it by shift-and-invert rather than by citing a Sylvester-operator norm. With
c = (α + β)/2, r = (β − α)/2 and B the restriction of A − cI to range(I − P): ‖H′ − cI‖₂ ≤ r, every eigenvalue
λ − c of B has |λ − c| ≥ r + δ′, so ‖B⁻¹‖₂ ≤ 1/(r + δ′) and ‖(A − cI)Y‖₂ ≥ (r + δ′)‖Y‖₂; from
Z = (A − cI)Y − Y(H′ − cI), ‖Z‖₂ ≥ (r + δ′)‖Y‖₂ − r‖Y‖₂ = δ′‖Y‖₂. Same constant, same hypotheses. This route is
better than mine: it *derives* the role of the interval hypothesis (it is what makes r cancel) instead of invoking
a named theorem in the form that already contains it. My proof is correct but imports more than it needs.

**Lemma 1 (Frobenius).** The author's entrywise argument in the two eigenbases gives
|u_kᴴYv_j| ≤ |u_kᴴ(I − P)R′v_j|/δ′ and sums the squares. I had not written Lemma 1 separately; the author's
bracketed note — that the Frobenius version needs only separation, the spectral version needs the interval — is
exactly the distinction my Lemma 1′ remark made, and the two agree on which hypothesis buys what.

**Lemma 2.** The author's (ii) goes through MΛM⁻¹ − Λ = [M − I, Λ − cI]M⁻¹ with c the spectral midpoint of Λ,
giving ‖[M − I, Λ − cI]‖₂ ≤ 2δ·spread/2 = δ·spread and hence w′ = ‖XᴴR‖₂/(1−η) + δ·spread/√(1−η). I had used
Lemma 2 as given; the commutator step with the midpoint shift is where the spread/2 becomes spread, and it is
correct. ‖M − I‖₂ ≤ 1 − √(1−η) = δ by concavity of √ is the step I had not checked and it holds.

**Proposition 1, model shift.** Full agreement on the substance and on the constants. The author routes
sin θ_max through ‖R‖₂ exactly as my re-derivation does, names √(1+η)σ as a *spectral*-norm increment, and states
that the Frobenius chain would need ‖ΔX‖_F ≈ σ√g. The author credits this point to the independent re-derivation
and reports (section 4, part G) that ‖(I − P)Q̂‖_F exceeds s_DK,σ in 10 of 100 cases while ‖(I − P)Q̂‖₂ never does
— an empirical confirmation that the Frobenius route is not merely unproven but false. My earlier GAP and the
author's resolution coincide.

**Equal ranks.** The author cites Stewart & Sun 1990, Thm I.5.5 for ‖Q̂Q̂ᴴ − P‖₂ = ‖(I − P)Q̂‖₂ at equal rank g, and
justifies rank P = g from S2/S3. That is the citation my notation remark was missing.

**Not addressed by section 2.** The author's proof is of the mathematics only; it says nothing about the binary64
guards at lines 60, 64 and 68. Findings 1–2 are therefore neither confirmed nor contradicted by section 2 and
stand as written.

### Runs

Scale 1, seed 20261208, certify_ed 3.3.1.dev0. E-07 section: **checked 110, observations 76, violations 0,
script errors 0**. The 76 observations are cases outside the hypotheses (η ∉ [0,1), dist ≤ 0 or gap ≤ 0 refusals),
reported and not counted against the statement. No input inside the hypotheses produced s_DK,σ below the exact
sin θ_max computed in exact rational arithmetic with the mpmath margin.

Negative control **e07_no_increment** (the √(1+η)σ increment of line 60 removed): **detected 12 of 110**. The
control fires, so the increment is load-bearing: on 12 of the sampled cases the bound without it falls below the
exact sin θ_max. On the other 98 the inequality has slack (σ small relative to dist − w′, or sin θ_max well below
the bound), so non-detection there is informational, not a defect of the control.

The run does not exercise findings 1–2: the ≤ ~2u relative shortfall of the one-ulp guards is below the margin at
which the script's exact comparison can separate it from the slack of the surrounding inequalities, and no
dyadic search in the script targets a binade top for the line-64 sum. Those findings remain analytic.

### Findings

1. **Withdrawn.** Findings 1 of the previous revision read `up` as `nextafter(x, ∞)`, a one-ulp guard. The code is
`fp.py:232–234`, `up(x) = float(x) * _GUARD + 0.0` with `_GUARD = 1.0 + 8*U` (`fp.py:35`): a *relative* guard of
8u, not one ulp. With that definition line 64 is covered with room. `w_prime = up(XR*inv + delta*spread*inv_sqrt)`
involves three binary64 operations before the guard — two products and a sum — so the computed argument is at
least exact·(1−u)³ > exact·(1 − 3u). Multiplying by (1 + 8u) and allowing one further rounding for `up`'s own
multiplication gives at least exact·(1 − 3u)(1 + 8u)(1 − u) > exact·(1 + 3u) > exact. The guard carries ≈ 4u of
spare relative margin after covering all four roundings. Line 68, `s = up(R_fro*inv_sqrt/gap)`, has two operations
before the guard: at least exact·(1−u)²(1+8u)(1−u) > exact·(1 + 4u). Both are upper bounds as required, and the
earlier claim of a ≤ ~2u shortfall in w′ and s is void. **none.**
2. **Withdrawn.** Likewise `math.sqrt(1 + eta)` at line 60. fl(1+η) is deficient by at most a relative u; the
correctly-rounded square root of that value is deficient by at most a further relative u (the square root of a
factor (1−u) is (1−u/2) plus the ≤ u of its own rounding); the product by σ costs at most u more; the enclosing
`up` then supplies (1 + 8u) less one rounding. Total: at least exact·(1−u)³(1+8u)(1−u) > exact. The previous
"≤ 2.5u relative deficit against a one-ulp guard" was computed against the wrong definition of `up`. **none.**
3. **Where the argument needs the normal range.** Findings 1–2 above are proofs in the standard model
fl(a ∘ b) = (a ∘ b)(1 + δ), |δ| ≤ u, which holds only when no operand and no result is subnormal. Every step of
lines 60–68 is a multiplication, a division or a sum of non-negative quantities, so the hypothesis needed is: the
products XR·inv, delta·spread·inv_sqrt, R_fro·inv_sqrt, their sum, the quotient by gap, and the final products by
`_GUARD` all lie in the normal range, i.e. at or above 2⁻¹⁰²². In the subnormal range the error of an operation is
absolute (≤ 2⁻¹⁰⁷⁵), not relative, and a *multiplicative* guard cannot repair an absolute deficit — indeed
`x * (1 + 8u)` rounds back to `x` for every subnormal x below 2⁻¹⁰²²·2⁻⁵⁰, so `up` is then the identity.
**Exact instance of the guard as a no-op** (inside the stated hypotheses, which bound no magnitudes): η = 0,
delta = 0, so inv = up(1.0) = 1 + 2⁻⁵⁰ and XR = 2⁻¹⁰⁷⁴ (the least positive subnormal). The exact product is
2⁻¹⁰⁷⁴(1 + 2⁻⁵⁰), which rounds to 2⁻¹⁰⁷⁴; the sum with 0 is 2⁻¹⁰⁷⁴; and up(2⁻¹⁰⁷⁴) = fl(2⁻¹⁰⁷⁴(1 + 2⁻⁵⁰)) =
2⁻¹⁰⁷⁴. So w′ = 2⁻¹⁰⁷⁴ < XR·inv exactly. The deficit is 2⁻¹¹²⁴ and is absorbed by `gap = sub_down(dist, w_prime)`
unless dist is itself at that scale, so this does not by itself exhibit an s below sin θ_max; it shows that the
proof of findings 1–2 does not extend to subnormal intermediates and that the code has no refusal for them.
**Edge observation**, not a violation; the run (110 cases, 0 violations) did not sample this scale.
4. **Overflow at the top of the range.** `float(x) * _GUARD` overflows to +∞ for x > DBL_MAX/(1 + 8u). The result
is still an upper bound (+∞ bounds everything) and line 65's `sub_down(dist, inf)` then gives −∞, so line 66
refuses. Outward and safe, but the refusal is reached by a non-finite intermediate rather than by a test.
**Observation.**
5. **No check that `delta`, `spread`, `R_fro`, `XR` are nonnegative and finite.** Unchanged. Lines 57–58 exclude
only η ∉ [0,1) and dist ≤ 0; a negative `delta` or `spread` would make `w_prime` and `s` too small. Note that
`up`'s docstring at `fp.py:233` states the contract — "for a non-negative computed quantity" — and a multiplicative
guard is outward only for x ≥ 0: for x < 0, `x*(1 + 8u)` moves *down*. Inside the stated hypotheses these inputs
are upper bounds on non-negative quantities, so this is an input-contract observation, not a violation. The run's
76 observations include this class.
6. **The Frobenius/2-norm point.** Resolved and confirmed. My construction (A = H_ref = 0, X = Q = I_g, Δ = σI_g,
‖ΔX‖_F = σ√g > σ) and the author's section 4 part G (10 of 100 cases with ‖(I − P)Q̂‖_F > s_DK,σ) agree: the
Frobenius route is false for g > 1, the 2-norm route of Lemma 1′ is what carries the stated constant.
**No counterexample to the stated bound.**
7. **γ₀ = sep + w/2 and `np.abs(C)**2` (earlier remarks).** Outside this scope; unchanged. **none.**

### Verdict

- Lemma 1′ — **AGREES**. The author's shift-and-invert proof is the sharper route to the same constant; my
  Sylvester-operator argument imports a theorem that already contains the interval hypothesis.
- Proposition 1 (no shift) — **AGREES**.
- Proposition 1, model shift (√(1+η)σ and w′_σ) — **AGREES-WITH-REMARKS**: the bound holds by the 2-norm route of
  Lemma 1′ with the stated constants; both derivations name the Frobenius obstruction and section 4 exhibits it.
  Earlier finding **RESOLVED**; control e07_no_increment detects the increment as load-bearing (12 of 110).
- Code mapping (`sin_theta_davis_kahan`, S4) — **AGREES**: with `up(x) = x*(1 + 8u)` (`fp.py:35`, 232–234) every
  bound of lines 60–68 is rounded outward with ≈ 4u of spare margin, for intermediates in the normal range; the
  earlier findings 1–2 rested on misreading `up` as a one-ulp guard and are withdrawn. Remaining items are
  observations at the edges of the format (findings 3–5): subnormal intermediates, where the multiplicative guard
  is the identity and no refusal exists; overflow to +∞, which is outward; and the absent sign check, for which
  `up` itself is outward only on non-negative inputs.

**Verdict: the model-shift Proposition 1 is established with the stated constants by the Lemma 1′ route; the earlier
GAP is RESOLVED; the code's outward rounding is correct in the normal range, with edge observations at subnormal
and overflow magnitudes (findings 3–4).**
UNVERIFIED (D-12)

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**Changed part 1: the statement text returned by `sin_theta_davis_kahan` (σ > 0: spectral-norm form of Lemma 1′ with
√(1+η)σ; σ = 0: Frobenius form of Lemma 1).** The claim to be checked is that the text the function returns names a
statement that the returned number satisfies, that is, that the text is a true description of the bound, not merely a
label. Two cases.

*Case σ = 0 (`model_shift` not > 0).* The returned text is "‖Q̂Q̂ᴴ − P‖₂ ≤ ‖R‖_F/(√(1−η)(dist − w′)) (Davis–Kahan
sin Θ, Frobenius form)". The inputs are upper bounds R_fro ≥ ‖R‖_F, XR ≥ ‖XᴴR‖₂, delta ≥ 1 − √(1−η), spread ≥
max μ − min μ, and dist a lower bound on the distance of [min μ, max μ] to the other eigenvalues of A, with 0 ≤ η < 1
and dist > 0 (the guard at line 60). Lemma 2 (ii) gives ‖H′ − Λ‖₂ ≤ w′ = ‖XᴴR‖₂/(1−η) + δ·spread/√(1−η); since the
eigenvalues of H′ and of Λ are the Ritz values resp. the μ_c, Weyl's inequality gives that every eigenvalue of H′ lies
within w′ of [min μ, max μ], hence every eigenvalue of A outside the cluster is at distance ≥ dist − w′ from every
eigenvalue of H′. With the hypothesis dist > w′ (the guard at line 69 on the outward-rounded gap) Lemma 1 applies with
δ′ := dist − w′ and gives ‖(I − P)Q̂‖_F ≤ ‖R′‖_F/δ′, and Lemma 2 (i) gives ‖R′‖_F ≤ ‖R‖_F/√(1−η). Finally
‖Q̂Q̂ᴴ − P‖₂ = ‖(I − P)Q̂‖₂ ≤ ‖(I − P)Q̂‖_F for an orthonormal Q̂ of the same dimension g as P (the standard CS/sin Θ
identity ‖Q̂Q̂ᴴ − P‖₂ = sin θ_max, with both ranges of dimension g). So the text is exactly Proposition 1, whose route
is the Frobenius Lemma 1. The naming is correct and unchanged from 036e388; the number returned is unchanged.

*Case σ > 0.* The returned text is "‖Q̂Q̂ᴴ − P‖₂ ≤ (‖R‖_F + √(1+η)σ)/(√(1−η)(dist − w′)) with the model shift σ
(Davis–Kahan sin Θ, spectral-norm form, Lemma 1′)". Here R and XᴴR are formed with the stored H_ref, ‖H_spec − H_ref‖₂
≤ σ, and A = H_spec is certified. Write R_ref = H_refX − XΛ and R = H_specX − XΛ. Then R − R_ref = (H_spec − H_ref)X,
so ‖R − R_ref‖₂ ≤ σ‖X‖₂ ≤ σ√(1+η) (‖X‖₂² = λ_max(XᴴX) ≤ 1 + η by the hypothesis η ≥ ‖XᴴX − I‖₂), and
‖XᴴR − XᴴR_ref‖₂ ≤ σ‖X‖₂² ≤ σ(1+η). The code adds these two increments at lines 63–64. The second increment feeds
w′ and is a spectral-norm statement throughout, so it is sound for both routes. The first increment is a
**spectral-norm** increment: it bounds ‖R − R_ref‖₂, not ‖R − R_ref‖_F. Hence after line 63 the quantity R_fro is an
upper bound on ‖R_ref‖_F + √(1+η)σ, which bounds ‖R‖₂ (since ‖R‖₂ ≤ ‖R_ref‖₂ + ‖R − R_ref‖₂ ≤ ‖R_ref‖_F + √(1+η)σ)
but need **not** bound ‖R‖_F: the Frobenius route would need ‖R − R_ref‖_F ≤ σ‖X‖_F ≤ √(g(1+η))σ. So the Frobenius
chain of Lemma 1 is not available, and the statement must rest on Lemma 1′, which needs only the spectral norm of the
residual: ‖(I − P)Q̂‖₂ ≤ ‖R′‖₂/δ′ ≤ ‖R‖₂/(√(1−η)δ′) by Lemma 2 (i) in its spectral-norm form (‖(I − Q̂Q̂ᴴ)AQ̂‖₂ =
‖(I − Q̂Q̂ᴴ)RM⁻¹‖₂ ≤ ‖R‖₂/√(1−η), since ‖M⁻¹‖₂ ≤ (1−η)^(−1/2) for M the Hermitian polar factor with
‖M² − I‖₂ ≤ η < 1). The interval hypothesis of Lemma 1′ holds with [α, β] = [min μ − w′_σ, max μ + w′_σ] ⊇ spec(H′)
(Lemma 2 (ii) with the shifted w′) and every other eigenvalue of H_spec outside (α − δ′, β + δ′) for
δ′ := dist − w′_σ > 0, dist being measured from [min μ, max μ]: an eigenvalue λ of H_spec outside the cluster has
|λ − μ| ≥ dist for every μ ∈ [min μ, max μ], hence λ ∉ (min μ − dist, max μ + dist) ⊇ (α − δ′, β + δ′) exactly when
dist ≥ w′_σ + δ′, which is the definition of δ′. So Lemma 1′ applies and the returned text is true. Therefore the new
wording for σ > 0 is the correct naming, and the old wording ("Frobenius form" for both cases) named a route that does
not support the bound as computed. The **number** returned is unchanged by this change; what changes is only the
recorded justification. Hypotheses needed and stated: 0 ≤ η < 1, dist > 0, dist > w′_σ, ‖XᴴX − I‖₂ ≤ η (so that
‖X‖₂ ≤ √(1+η)), ‖H_spec − H_ref‖₂ ≤ σ, P the spectral projector of H_spec onto its g cluster eigenvalues, dist a lower
bound on the distance from [min μ, max μ] to **every** other eigenvalue of H_spec (the certified-window hypothesis of
S3, recorded in section 3 at certify.py line 1663), and g = rank P = number of columns of Q̂.

*One hypothesis not stated in the function's docstring.* The docstring (lines 55–59) still says "s_DK = (‖R‖_F /
√(1−η)) / (dist − w′)" and describes R_fro as "≥ ‖R‖_F" without mentioning that for σ > 0 the enlarged R_fro is a
spectral-norm bound only. The result text (lines 73–74) now says this, and the section-3 paragraph says it; the
docstring does not. This is a wording gap in the docstring, not in the statement or in the returned text.

**Changed part 2: the section-3 paragraph describing the statement text.** It says the text "names the spectral-norm
form of Lemma 1′ with √(1+η)σ when σ > 0 and the Frobenius form of Lemma 1 when σ = 0; before that round it named the
Frobenius form in both cases although the bound with σ > 0 rests on Lemma 1′". Both halves agree with the code at
83b6907 and at 036e388 as given (lines 72–76 against the single-text return at 036e388). The paragraph also records
that the statement enters the eigenspace record under `davis_kahan_record` (eigenspace.py line 117), so records of runs
with σ > 0 change in this text only; nothing numeric changes. I confirm that the only difference between the two
versions of the function is the construction of `stmt` and the two-branch `if model_shift > 0` at lines 72–76: the
inputs, the guards (60, 69), the increments (63–64), `inv_sqrt`, `inv`, `w_prime`, `gap`, `s` and `residual_term` are
character-identical.

**Changed part 3: the functions and constants newly named in the code mapping.** Each is checked for the property the
statements assume.

*`fp.U = 2^-53` (line 34).* The unit roundoff of binary64 with round to nearest: for a result whose exact value is
normal, fl(a op b) = (a op b)(1 + δ) with |δ| ≤ u = 2^-53 (the spacing of F near 1 is 2^-52 and rounding to nearest
halves it). The value is a power of two, hence exact. Used throughout E-07 wherever γ-constants or the guard appear.
**Direction:** a constant, no direction. Agrees.

*`fp._GUARD = 1.0 + 8*U` (line 35).* 8u = 2^-50, so 1 + 8u is exactly representable (it needs 51 significant bits).
`up(x) = float(x)*_GUARD + 0.0` (line 232) therefore multiplies by the exact number 1 + 8u and rounds once: the
returned value is ≥ x(1 + 8u)(1 − u) ≥ x(1 + 6u) for x ≥ 0 and small u, so `up` absorbs up to six round-to-nearest
operations of relative error u each on a non-negative quantity ((1+u)^6 ≤ 1 + 6.0001u < 1 + 8u(1 − u) for u = 2^-53).
Used in E-07 at davis_kahan.py 63, 64, 65, 66, 67, 71, 77 and in `_cluster_bound`. **Direction: upward.** Agrees, with
the standing caveat that `up` is relative only: it covers no underflow (an exact product that is subnormal has an
absolute error up to 2^-1075 that no relative factor covers), which is why the statements that need it carry explicit
ULP_MIN terms. E-07's own lines carry none; see Findings.

*`fp.ULP_MIN = 2^-1074` (line 44).* The smallest positive binary64 number, equal to 2u_min with u_min = 2^-1075 the
largest absolute rounding error of an operation whose exact result is subnormal. Exact, a power of two. **Direction:**
used as an additive outward term. Agrees.

*`fp.UNDERFLOW_THRESHOLD = 2^-900` (line 52).* The threshold of `underflow_scan`; a nonzero entry below it triggers
UNDERFLOW_RISK. 2^-900 is exact. Its role in E-07 is through `approximate_symmetry_label`'s INT-01 scan (section 3,
Proposition 2). Its only required property is that products of two scanned quantities stay normal: for |a|, |b| ≥
2^-900 the exact product has magnitude ≥ 2^-1800, which is **not** normal. So the constant does not by itself
guarantee no underflow in a product; it guarantees it only when one factor is bounded below by about 2^-122
(2^-900 · 2^-122 = 2^-1022). This is a property of how the scan is used, not of the constant; see Findings.
**Direction:** a threshold used to refuse (INCONCLUSIVE), which is the safe side. Agrees-with-remarks.

*`fp.div_up(a, b)` (164–166) = `np.nextafter(np.divide(a, b), np.inf)`.* By Lemma N, the binary64 quotient ẑ of
a/b (b ≠ 0) satisfies pred(ẑ) ≤ a/b ≤ succ(ẑ); hence succ(ẑ) ≥ a/b, so `div_up` is an upper bound on the exact
quotient, including subnormal and underflowing results (nextafter from 0 gives 2^-1074 > 0 ≥ … only if a/b ≥ 0; for
a/b exactly 0 the result 2^-1074 is still ≥ 0) and overflowing ones (nextafter(+∞, +∞) = +∞). **Direction: upward.**
Agrees. Note: for a negative exact quotient `div_up` is still an upper bound (one step toward +∞ from a faithfully
rounded value is ≥ the exact value), which is what "upper bound" means; it is not a bound on the modulus.

*`fp.mul_up(a, b)` (154–156) = `np.nextafter(np.multiply(a, b), np.inf)`.* The same argument with the product.
**Direction: upward.** Agrees.

*`fp.gamma_dot(n, c)` (103–111).* Returns γ_n for real arithmetic and 2γ_{n+4} for complex arithmetic, with
γ_m = mu/(1 − mu) computed by `gamma` in floating point (two roundings: the product mu, which is exact when m is a
power of two but in general rounds, and the quotient). It is the *nominal* constant, **not** rounded outward.
`_cluster_bound` uses it at line 617 and then multiplies at 624–628 and 648 inside `up(...)`, which must therefore
absorb `gamma_dot`'s own two roundings as well as the arithmetic. The statements of E-07 do not use `gamma_dot`
directly; they use the exported `R_fro`, `XR`, `delta`, `spread` whose outward rounding is the business of
thm2′/`_cluster_bound`. **Direction: to nearest** (a nominal constant). Agrees-with-remarks: a statement that needs
an upper bound on γ must use `gamma_dot_up`, not `gamma_dot`; E-07 does not need it directly.

*`fp.gamma_dot_up(n, c)` (114–123).* ν = mu with m = n or n + 4; the product m·U is **exact** whenever m·2^-53 is
representable, which holds for every integer m with m < 2^53 and m a product of a small integer by a power of two —
more carefully: m·2^-53 is exact for every integer m whose significand fits in 53 bits, i.e. every m < 2^53, since
scaling by a power of two is exact in the normal range and m·2^-53 ≥ 2^-53·1 is normal. The guard at 120–121 refuses
ν ≥ 1/2. Then `sub_down(1.0, ν)` ≤ 1 − ν (Lemma N downward) and `div_up(ν, ·)` ≥ ν/(that) ≥ ν/(1 − ν) = γ_m, since
dividing by a smaller positive denominator increases the quotient and both steps round outward. Doubling for complex
is exact (multiplication by 2). So `gamma_dot_up(n, c)` ≥ γ_n resp. 2γ_{n+4} = the exact constant of `gamma_dot`.
**Direction: upward.** Agrees. (This is Lemma G of s4_quantum-numbers; the same proof.)

*`fp.lower_float(x)` (215–229).* Returns (f, ok) with f the greatest binary64 number ≤ x, as −`upper_float`(−x) with
−x formed exactly. The negation is exact for every input type it accepts: a Python float negates exactly; a NumPy
integer is first converted to a Python int (line 226–227), so the negation of the least int64 does not overflow; a
Decimal is negated by `copy_negate`, which is a sign flip and uses no context; a Fraction negates exactly. Given
`upper_float`(−x) ≥ −x with the sign ok, −`upper_float`(−x) ≤ x, and minimality transfers because negation is a
bijection of F. The `+ 0.0` at line 229 turns −0.0 into +0.0 and leaves every other value unchanged (IEEE: −0.0 + 0.0
= +0.0 under round to nearest), which the docstring states. The documented edge values are consistent with
`upper_float`: `upper_float` returns (+∞, True) above Ω and (−Ω, True) below −Ω (line 196 and line 205), so
`lower_float` returns (−∞, True) below −Ω and (Ω, True) above Ω, as documented. **Direction: downward.** Agrees.
E-07 uses it through `symmetry_label_bound`'s outward conversion of its arguments (γ₀ and w down/up as section 3
describes).

*`fp.fro_upper(A)` (480–487).* Returns `norm2_upper` of the ravelled stored values, which is an upper bound on the
exact 2-norm of that vector, i.e. on ‖A‖_F, provided the stored values are exactly the entries of A. For a sparse A
with repeated entries the values stored are not the entries; the code therefore first takes `summed(...)` (485–486),
so the returned bound is the Frobenius norm of the **summed** matrix, which is the matrix every other step of the
call sees (precision.summed's contract). Narrower floating data are widened exactly first (`binary64`) and only then
summed, which is the right order: summing in a narrow precision would round in that precision. The docstring's
example (two stored entries 1 at one position: √2 against 2) correctly identifies that the stored-value norm can be
*smaller* than the true norm, so summing is the safe direction. Values past `nnz` and DIA padding are not read
(`_stored_values`). **Direction: upward** (through `norm2_upper`, which carries (1 + γ_{n+2})(1 + 8u) and an additive
underflow term). Agrees. E-07 uses it only through `_cluster_bound` (lines 622, 626, 636 via `norm2_upper`, 648),
whose outward rounding is thm2′'s business; the exported `R_fro`, `XR` are therefore upper bounds as
`sin_theta_davis_kahan` assumes.

*`fp.max_nnz_per_row(A)` (511–515).* For sparse A, converts to CSR and returns max(diff(indptr)), the largest number
of **stored** entries in a row, 0 for a matrix with no rows; for dense A, the number of columns. In both cases this is
≥ the number of nonzero terms in any inner product of a row of A with a vector, which is what every γ_w constant
counts. **Direction: upward** (an over-count is safe; a stored explicit zero inflates w, which only loosens the
bound). Agrees, with one remark: for a sparse A with **repeated** entries the CSR conversion inside `max_nnz_per_row`
does **not** sum them, so the count can exceed the count for the summed matrix. That is still an over-count, hence
safe. If A were taken as CSR with duplicates the count is the stored count, again ≥ the summed count.

### Code

`certify_ed/davis_kahan.py` at 83b6907, `sin_theta_davis_kahan`:

* guard 0 ≤ η < 1 and dist > 0: lines 60–61 (returns `{"bound": None, ...}`; no bound claimed).
* model-shift increments, σ > 0: line 63 `R_fro = add_up(R_fro, up(sqrt(1+eta)*model_shift))` — the inner
  `math.sqrt` is correctly rounded, so `sqrt(1+eta)` ≥ √(1+η)(1 − u)² (two roundings: the sum 1+η and the root);
  `up` (≥ ·(1 + 6u)) covers both, and `add_up` covers the addition. Line 64 `XR = add_up(XR, up((1+eta)*model_shift))`
  — one rounding for 1+η, one for the product, both covered by `up`, the addition by `add_up`. Upward throughout.
* `inv_sqrt = up(1.0/math.sqrt(1.0 - eta))` line 65: three roundings (1 − η exact by Sterbenz for η ∈ [1/2, 1] and
  one rounding otherwise, the root, the reciprocal), covered by `up`. ≥ (1−η)^(−1/2). Upward.
* `inv = up(1.0/(1.0 - eta))` line 66: two roundings, covered. ≥ (1−η)^(−1). Upward.
* `w_prime = up(XR*inv + delta*spread*inv_sqrt)` line 67: four roundings inside (two products in the second term, one
  product in the first, one addition), covered by `up`'s six. Upward.
* `gap = sub_down(dist, w_prime)` line 68: Lemma N downward, ≤ dist − w′. Then line 69 refuses gap ≤ 0, so the
  division at 71 has a positive denominator that is a **lower** bound on dist − w′ — the safe direction for a
  quotient whose numerator is an upper bound.
* `s = up(R_fro*inv_sqrt/gap)` line 71: two roundings (product, quotient), covered by `up`. Upward.
* the statement text: lines 72–76 (the change), returned at line 78 under key `"statement"`.
* `residual_term = up(R_fro*inv_sqrt)` line 77: one rounding, covered. Upward (informational).

Inputs: `enclosure._cluster_bound` exports `R_fro` (line 636 `norm2_upper` of the per-column Theorem-1 bounds, line
663), `XR` (line 648, `XR_bound`, line 663), `delta` (lines 633–634, line 664), `spread` (line 653, line 664), each as
an outward-rounded upper bound; the record's `rec` (658–659) stores a nan as +∞, which is the safe direction for an
upper bound and makes the guards at lines 60/69 of `sin_theta_davis_kahan` fire (`dist > 0` is false against nan;
`gap > 0` false). Hook: certify.py 1663 (`dist`), 1669 (`s_dk`), 1670 (`eps_s3` as `model_shift`), 1671
(`sin_theta_alt`); `eigenspace.certify_eigenspace` 106 (s₆), 110 (min), 113 (`used`), 117 (`davis_kahan_record`).

Newly named helpers, by line: `fp.U` 34, `fp._GUARD` 35, `fp.ULP_MIN` 44, `fp.UNDERFLOW_THRESHOLD` 52,
`fp.gamma_dot` 103–111, `fp.gamma_dot_up` 114–123, `fp.mul_up` 154–156, `fp.div_up` 164–166, `fp.lower_float`
215–229, `fp.fro_upper` 480–487, `fp.max_nnz_per_row` 511–515. The ones E-07's own lines call are `up` (through
`_GUARD`, `U`), `add_up`, `sub_down`; the rest enter through `_cluster_bound`, `symmetry_label_bound`,
`commutator_bound` and `certified_fidelity` as section 3 describes.

### Findings

**F1 (remark, wording).** The docstring of `sin_theta_davis_kahan` (lines 55–59) describes `R_fro` as "≥ ‖R‖_F" with
no qualification, and states the formula with ‖R‖_F, while for σ > 0 the enlarged `R_fro` bounds only ‖R‖₂ (the
increment √(1+η)σ is a spectral-norm increment, as the result text at 73–74 and section 3 now say). A reader who
takes the docstring as the specification would conclude that the Frobenius route is available for σ > 0, which it is
not. The bound is correct; only the docstring lags the result text. Exact instance: g = 2, η = 0, X = I₂,
H_ref = 0, Λ = 0, H_spec = σI₂ with σ = 1. Then R_ref = 0, R = σX, ‖R‖_F = √2·σ, while the code's enlarged
`R_fro` = 0 + √(1+0)·1 = 1 < √2 = ‖R‖_F. So `R_fro` is **not** an upper bound on ‖R‖_F here, though it is one on
‖R‖₂ = 1. This is exactly the discrepancy the change documents, and the returned bound is still valid because the
text now names Lemma 1′. No violation.

**F2 (remark, absent underflow term).** `sin_theta_davis_kahan`'s lines 63–67, 71 and 77 use `up` and `add_up`/
`sub_down` only; they carry no additive ULP_MIN term, unlike `_cluster_bound` (which adds ULP_MIN at 628, 641, 649,
654). `up` is purely relative, so a product whose exact value is subnormal is not covered by it: at line 63,
`up(math.sqrt(1 + eta) * model_shift)` with model_shift = 2^-1074 and η = 0 computes √1·2^-1074 = 2^-1074 exactly
(no error), and `up` returns 2^-1074·(1 + 8u) rounded, which is 2^-1073 (the next binary64 number up) — safe. At
line 67, `delta * spread * inv_sqrt` with delta = 2^-1074, spread = 2^-1074 gives an exact product 0 (underflow to
zero), and `up(XR*inv + 0)` then omits a quantity that can be as large as 2^-2148, far below 2^-1074 — but the true
w′ exceeds the computed w′ by at most that amount, which **shrinks** gap by less than one ulp of any positive gap
(gap > 0 is required, so gap ≥ 2^-1074, and a deficit of 2^-2148 in w′ makes gap too large by at most 2^-2148; the
subsequent `sub_down` at line 68 steps down by a full ulp of `gap`, which is ≥ 2^-1074 when gap is subnormal and
≥ gap·2^-53 otherwise, and 2^-2148 is below either). So no counterexample is produced here; the absence of an explicit
ULP_MIN is slack covered by `sub_down`'s step. I record it as a remark because the argument is not stated in the
document and relies on `sub_down`'s step dominating the omitted subnormal products. **No counterexample found.**

**F3 (remark, `UNDERFLOW_THRESHOLD` does not by itself exclude underflow in products).** As proved above, two
quantities each ≥ 2^-900 have an exact product ≥ 2^-1800, which is below the smallest normal 2^-1022; the INT-01 scan
with threshold 2^-900 therefore does not establish that |H||S| or XᴴSX forms no subnormal product. Exact instance:
S = diag(2^-900, 0) and a cluster vector x with x₁ = 2^-900; the scan finds no entry below 2^-900, yet the product
S₁₁·x₁ = 2^-1800 underflows to 0. The statements of E-07 that depend on this (Proposition 2 through
`symmetry_label_bound`, Lemma 5 (b)) carry their own treatment per `docs/proofs/c12_labels.md` Lemma D and
Corollary C12, which I have not been given; within what I was given, the constant's contract (a threshold used to
refuse) is met and the direction (refusal) is safe. Reported as an observation on the constant, not a violation of
the changed statement.

**F4 (remark, `gamma_dot` is to nearest).** `fp.gamma_dot` (103–111) computes mu/(1 − mu) with two roundings to
nearest and is therefore **not** an upper bound on γ_m: for m = 3 and u = 2^-53, ν = 3·2^-53 is exact,
1 − ν is exact (Sterbenz), and the quotient ν/(1 − ν) rounds to nearest, which can be below the exact γ₃. Exact
instance: m = 2^52 + 1 — then ν = m·2^-53 = 0.5 + 2^-53 ≥ 1/2 and `gamma` raises, so take m = 3·2^50: ν = 3·2^-3 =
0.375 exact, 1 − ν = 0.625 exact, and 0.375/0.625 = 0.6 is not a binary64 number, so the quotient rounds; the
rounding is to nearest and in half the cases downward. The callers (`_cluster_bound` 624–628, 648) wrap the product
in `up`, whose 8u covers it; `gamma_dot_up` exists for the places that need the bound itself. **No violation inside
the hypotheses**; the remark is that the code mapping lists `gamma_dot` among the functions the statements "rely on",
and the reliance is only via a caller that rounds outward afterwards.

**F5 (nothing found against the changed statement).** Searching for an input inside the hypotheses (0 ≤ η < 1,
dist > 0, σ ≥ 0, the inputs upper bounds, dist a lower bound on the distance from [min μ, max μ] to every other
eigenvalue of H_spec) for which the returned text is false: none. For σ = 0 the Frobenius route is complete; for
σ > 0 the spectral route is complete, and the number is unchanged between the two versions, so no run's numeric
output changes. **none.**

### Verdict

Changed part 1 (statement text of `sin_theta_davis_kahan`, σ > 0 spectral form / σ = 0 Frobenius form): AGREES — the
new wording is the correct naming; the old wording named a route that does not support the bound for σ > 0.
Changed part 2 (the section-3 paragraph describing the statement text): AGREES-WITH-REMARKS — accurate as to the code
and to the previous version; the function docstring (lines 55–59) still states the Frobenius form for both cases (F1).
Changed part 3a (`fp.U`, `fp._GUARD`, `fp.ULP_MIN`): AGREES.
Changed part 3b (`fp.UNDERFLOW_THRESHOLD`): AGREES-WITH-REMARKS — the threshold is exact and refusal is the safe
direction, but it does not by itself exclude subnormal products (F3).
Changed part 3c (`fp.div_up`, `fp.mul_up`): AGREES — one step toward +∞ from a faithfully rounded result.
Changed part 3d (`fp.gamma_dot`): AGREES-WITH-REMARKS — nominal, rounded to nearest; upper bounds need
`gamma_dot_up` or an enclosing `up` (F4).
Changed part 3e (`fp.gamma_dot_up`): AGREES — ν exact, denominator down, quotient up.
Changed part 3f (`fp.lower_float`): AGREES — exact negation per type, `+ 0.0` normalises −0.0, edges consistent with
`upper_float`.
Changed part 3g (`fp.fro_upper`): AGREES — summed first, widened before summing, `norm2_upper` upward.
Changed part 3h (`fp.max_nnz_per_row`): AGREES-WITH-REMARKS — an over-count for an unsummed sparse matrix, which is
the safe direction.
**Verdict: AGREES-WITH-REMARKS.**

## Further re-derivation of the changes at 6d86436 and 06d6731 (content and mapped functions at 92e94b3)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**Changed part 1: the arithmetic of `sin_theta_davis_kahan` (lines 63–64, 67, 71, 77) now takes one step outward per
product and per quotient.** The defect this repairs is the one this leg's script exhibited: `up(x) = float(x)·_GUARD
+ 0.0` is a purely **relative** guard, and a relative guard bounds nothing when the operation it is meant to cover
has an exact result that is subnormal or underflows. Concretely, if an exact product p satisfies
0 < p < 2⁻¹⁰⁷⁴/2, then fl(p) = 0 under round to nearest, and `up(0) = 0·(1 + 8u) + 0.0 = 0 < p`: the computed value
is **below** the exact one and no relative factor can repair it, because the deficit is the whole quantity. The same
holds for a subnormal result, where the absolute rounding error can be up to 2⁻¹⁰⁷⁵ while the relative error is
unbounded (the significand has fewer than 53 bits).

I now prove the new lines bound their exact quantities, with no hypothesis on magnitude.

*Lemma N, as I need it.* For finite binary64 a, b and an exact result z ∈ {a+b, a−b, a·b, a/b (b ≠ 0)}, round to
nearest returns a ẑ ∈ F that is one of the two members of F adjacent to z (faithful rounding), **including** when z
is subnormal or underflows: gradual underflow is required, and model (M-RN) of this document's section 1 states it.
Hence succ(ẑ) ≥ z and pred(ẑ) ≤ z. Therefore `mul_up(a,b) = nextafter(fl(a·b), +∞) ≥ a·b`, `div_up(a,b) ≥ a/b`,
`add_up(a,b) ≥ a+b`, `sub_down(a,b) ≤ a−b`, each **unconditionally on magnitude**. This is the property `up` lacks.
In the underflow case the point is sharp: fl(p) = 0 and succ(0) = 2⁻¹⁰⁷⁴ ≥ p whenever p ≤ 2⁻¹⁰⁷⁴, which covers every
p that underflows.

*Line 63, σ > 0.* `R_fro = add_up(R_fro, mul_up(up(math.sqrt(1 + eta)), model_shift))`. Inside out: `math.sqrt` is
correctly rounded (hypothesis of section 1), and 1 + η rounds once, so `math.sqrt(1+eta)` ≥ √(1+η)(1−u)². The
argument 1 + η ≥ 1 is normal and ≥ 1, so no underflow arises here and the **relative** guard `up` is legitimate on
it: `up(math.sqrt(1+eta))` ≥ √(1+η)(1−u)²(1+8u)(1−u) ≥ √(1+η) for u = 2⁻⁵³, since (1−u)³(1+8u) > 1. Write
c := `up(math.sqrt(1+eta))` ≥ √(1+η). Then `mul_up(c, model_shift)` ≥ c·σ ≥ √(1+η)σ by Lemma N, **whatever the
magnitude of σ** — in particular for σ subnormal, where the old `up(math.sqrt(1+eta)*model_shift)` failed; see
Findings (E1). Finally `add_up` gives ≥ R_fro + √(1+η)σ. **Upward, unconditionally.**

*Line 64, σ > 0.* `XR = add_up(XR, mul_up(up(1 + eta), model_shift))`. `up(1+eta)` ≥ (1+η)(1−u)(1+8u)(1−u) ≥ 1+η
(again a normal argument ≥ 1), and `mul_up` with σ gives ≥ (1+η)σ unconditionally. **Upward.**

*Lines 65–66.* Unchanged: `inv_sqrt = up(1.0/math.sqrt(1.0 - eta))` and `inv = up(1.0/(1.0 - eta))`. Both arguments
are ≥ 1 (since 0 ≤ η < 1), so both exact results are ≥ 1, normal, and the relative guard is sound: three roundings
for `inv_sqrt` (1−η, the root, the reciprocal), two for `inv`, against `up`'s six. `inv_sqrt` ≥ (1−η)^(−1/2),
`inv` ≥ (1−η)^(−1). No underflow is possible here, so leaving these as `up` is correct, not an oversight.

*Line 67.* `w_prime = up(add_up(mul_up(XR, inv), mul_up(mul_up(delta, spread), inv_sqrt)))`. Each of the three
products and the sum now steps outward: `mul_up(XR, inv)` ≥ XR·inv ≥ ‖XᴴR‖₂/(1−η); `mul_up(delta, spread)` ≥
δ·spread even when that product underflows (the case the old `delta*spread*inv_sqrt` lost: with δ = spread =
2⁻¹⁰⁷⁴ the exact product is 2⁻²¹⁴⁸, fl gives 0, and `up(0) = 0`); then `mul_up(·, inv_sqrt)` ≥ δ·spread/√(1−η);
`add_up` ≥ the sum. The outer `up` is now **pure slack** on a quantity already bounded — which is the right place for
it, since w′ enters a subtraction and extra slack in w′ only shrinks the gap, i.e. enlarges s_DK. **Upward.**

*Line 68.* `gap = sub_down(dist, w_prime)` ≤ dist − w′ by Lemma N, and line 69 refuses gap ≤ 0. So the denominator
at line 71 is a positive **lower** bound on the exact gap — the safe direction for a quotient with a non-negative
numerator.

*Line 71.* `s = up(div_up(mul_up(R_fro, inv_sqrt), gap))`. `mul_up(R_fro, inv_sqrt)` ≥ R_fro·inv_sqrt ≥
‖R‖/√(1−η) unconditionally (the old `R_fro * inv_sqrt` lost this when the product underflowed: R_fro = 2⁻¹⁰⁷⁴,
inv_sqrt just above 1 gives an exact product strictly between 2⁻¹⁰⁷⁴ and 2⁻¹⁰⁷³ that rounds to nearest **down** to
2⁻¹⁰⁷⁴ — a deficit, then `up` cannot repair it). `div_up(·, gap)` ≥ that quotient, again unconditionally, and in
particular when the quotient itself is subnormal: if the exact quotient is 3·2⁻¹⁰⁷⁵, fl gives 2⁻¹⁰⁷⁴ (ties to even)
and `div_up` steps to 2⁻¹⁰⁷³ ≥ 3·2⁻¹⁰⁷⁵. ✓ The outer `up` is slack. **Upward, unconditionally.** This is the line the
five reported violations struck.

*Line 77.* `residual_term = up(mul_up(R_fro, inv_sqrt))` ≥ R_fro·inv_sqrt, same argument. Informational, but now
sound at every magnitude.

*What the change does not alter.* The guards (60, 69), the statement texts (72–76), the returned keys and the
numerical values in the normal range: for arguments where no exact result is subnormal, `mul_up`/`div_up` return at
most one ulp above what the old expression returned before `up`, and `up`'s 8u exceeds one ulp's 2u relative, so the
new value is within a few ulps of the old. No certificate in the normal range changes materially; the clusters whose
records change are exactly those with subnormal or underflowing intermediates.

*Hypotheses used.* 0 ≤ η < 1 and dist > 0 (guard 60); dist > w′ (guard 69); R_fro ≥ ‖R‖ (Frobenius for σ = 0,
spectral for σ > 0 — see the previous section), XR ≥ ‖XᴴR‖₂, delta ≥ 1 − √(1−η), spread ≥ max μ − min μ, dist a
lower bound on the distance from [min μ, max μ] to every other eigenvalue of the certified operator; gradual
underflow and round to nearest (M-RN); `math.sqrt` correctly rounded. Nothing on magnitude.

**Changed part 2: the section-3 paragraph.** It names the helpers at lines 67, 68 and 71 and gives the reason —
"each product and the quotient take one step outward, which bounds them also when they are subnormal or underflow,
where the relative guard of `up` does not". Checking the clauses against 06d6731: line 67 contains `mul_up` (three
times), `add_up` and `up` ✓; line 68 is `sub_down` ✓; line 71 contains `mul_up`, `div_up` and `up` ✓. The reason
clause is exactly the justification above and names the right defect of `up` (relative, not absolute). At 06d6731
the paragraph omitted lines 63–64, which also changed; that omission is addressed at 92e94b3 and is treated in the
Addendum below. **The paragraph is accurate.**

**Steps that use the changed part.** Everything downstream consumes only the returned `bound`. `certify.py` 1669
computes `s_dk` and 1671 passes it as `sin_theta_alt`; `eigenspace.certify_eigenspace` takes s = min(s₆, s_DK) at
line 110 and records `used` at 113. Since the change can only **raise** s_DK (every step moved outward or stayed
equal), the minimum at 110 can only rise or stay equal, hence every downstream quantity that is monotone increasing
in s — ‖XXᴴ − P‖₂ ≤ s + η, the Theorem 6 observable bounds, the Proposition 7 label margins, C-03, C-04, C-13 —
remains valid with no further argument. A cluster that was certified before remains certified unless s crosses 1,
which can happen only where s_DK was previously **unsound** (below the exact value) and is now correct; losing such a
certificate is the intended effect. **No downstream statement needs re-proof beyond monotonicity.**

### Addendum (content and mapped functions at 92e94b3)

Commit 92e94b3 records the change at lines 63–64 in the section-3 paragraph, which was the subject of remark E3 of
this section at 06d6731. The new clause reads: "lines 63–64 add √(1+η)σ to ‖R‖_F and (1+η)σ to ‖XᴴR‖₂, each product
formed by `mul_up` from σ and the upward factor `up`(√(1+η)) or `up`(1 + η) and added by `add_up` (since review
round 17)".

Checking it against the code at those lines. Line 63 is
`R_fro = float(add_up(R_fro, mul_up(up(math.sqrt(1 + eta)), model_shift)))`: the product is indeed formed by
`mul_up` from `model_shift` (σ) and the factor `up(math.sqrt(1 + eta))`, and the result is added by `add_up`. ✓
Line 64 is `XR = float(add_up(XR, mul_up(up(1 + eta), model_shift)))`: the factor is `up(1 + eta)`, the product
`mul_up`, the addition `add_up`. ✓ The clause's description "the upward factor `up`(√(1+η)) or `up`(1 + η)" is
correct in both the identity of the factor and its direction: as proved above, both arguments are normal and ≥ 1, so
the relative guard `up` is legitimate there and yields a factor ≥ √(1+η) resp. ≥ 1 + η, which is what `mul_up` then
multiplies by σ. The phrase "each product formed by `mul_up`" is the load-bearing one, since that is precisely the
step that carries the bound when σ is subnormal (instance E1 below).

The clause is placed before the parenthesis giving the mathematical justification (σ‖X‖₂ ≤ σ√(1+η) and
σ‖X‖₂² ≤ σ(1+η)), so the paragraph now states, in order, what the lines add, how they compute it, and why the
increments are the right ones. Nothing else in the paragraph changed, and the rest of this section's reading of it
stands.

**Remark E3 of this section is discharged**: the record of which lines changed is now complete, and the overall
verdict moves from AGREES-WITH-REMARKS to AGREES. No bound, constant or returned value is affected by 92e94b3 —
the commit edits the document's section 3 only.

### Findings

**E1 (the defect that was repaired — exact instance in the old code).** Take η = 1/2 (binary64 exact), σ = 2⁻¹⁰⁷⁴,
R_fro = 0, XR = 0, delta = 0, spread = 0, dist = 1. The exact increment to ‖R‖ is √(1+η)σ = √(3/2)·2⁻¹⁰⁷⁴ =
1.2247448713915890…·2⁻¹⁰⁷⁴, strictly between 2⁻¹⁰⁷⁴ and 2⁻¹⁰⁷³. Old line 63: `math.sqrt(1.5)` =
1.224744871391589049…, the product with 2⁻¹⁰⁷⁴ rounds to nearest to 2⁻¹⁰⁷⁴ (the two neighbours are 2⁻¹⁰⁷⁴ and
2·2⁻¹⁰⁷⁴, and 1.2247… is nearer the former), then `up` multiplies by 1 + 2⁻⁵⁰ and rounds back to 2⁻¹⁰⁷⁴;
`add_up(0, 2⁻¹⁰⁷⁴)` = 2⁻¹⁰⁷⁴. So old R_fro = 2⁻¹⁰⁷⁴ **< √(1+η)σ = 1.2247…·2⁻¹⁰⁷⁴**: the enlarged residual bound is
below the quantity it must dominate, and with inv_sqrt = `up(1/√0.5)` ≥ √2 and gap = 1 the returned bound is below
the exact s_DK. New line 63: `up(math.sqrt(1.5))` ≥ √1.5, and `mul_up(that, 2⁻¹⁰⁷⁴)` = nextafter(fl(1.2247…·2⁻¹⁰⁷⁴),
+∞) = nextafter(2⁻¹⁰⁷⁴, +∞) = 2·2⁻¹⁰⁷⁴ ≥ 1.2247…·2⁻¹⁰⁷⁴. ✓ Repaired.

**E2 (the underflowing-product instance — exact).** Take η = 0, R_fro = 0, XR = 0, delta = 2⁻¹⁰⁷⁴, spread =
2⁻¹⁰⁷⁴, dist = 1, σ = 0. Exact δ·spread·(1−η)^(−1/2) = 2⁻²¹⁴⁸, a positive quantity. Old line 67: `delta * spread`
= fl(2⁻²¹⁴⁸) = **0** (far below 2⁻¹⁰⁷⁵, half the smallest subnormal), so the second term vanished and `up(0 + 0)` =
0, giving w′ = 0 < the exact w′ = 2⁻²¹⁴⁸. New line 67: `mul_up(delta, spread)` = nextafter(0, +∞) = 2⁻¹⁰⁷⁴ ≥
2⁻²¹⁴⁸, then `mul_up(2⁻¹⁰⁷⁴, inv_sqrt)` ≥ 2⁻¹⁰⁷⁴, `add_up` ≥ that. ✓ Repaired. The new w′ overshoots by a factor
2¹⁰⁷⁴ here; that is harmless (w′ enters `sub_down(dist, w_prime)`, and a larger w′ only shrinks the gap and so
enlarges s_DK), and it is the price of a one-step-outward rule carrying no magnitude hypothesis.

**E3 (discharged at 92e94b3).** The section-3 paragraph at 06d6731 listed the helpers at lines 67, 68 and 71 but not
the `mul_up` introduced at lines 63–64, although those are part of the same commit and are where instance E1 bites.
At 92e94b3 the paragraph records them, with the factor, the product and the addition each named, and this leg has
checked the clause against both lines. Counterexample: none (no bound was affected at any point).

**E4 (remark, `up` retained where it cannot fail).** Lines 65–66 keep the bare `up` on `1.0/math.sqrt(1.0-eta)` and
`1.0/(1.0-eta)`. This is sound because both exact results are ≥ 1 and hence normal, so the relative guard applies;
there is no η ∈ [0,1) making either argument subnormal (1 − η ≥ 2⁻⁵³ for η ≤ 1 − 2⁻⁵³ in binary64). Retaining `up`
there rather than mechanically converting every line is correct and keeps the bound tighter. Counterexample: none.

**E5 (the new code, searched for a failure).** I looked for inputs inside the hypotheses where the new lines give a
value below the exact quantity: subnormal R_fro, XR, delta, spread, σ in every combination; η at 0, at 1−2⁻⁵³, and
at values where 1−η would be subnormal (impossible, as in E4); dist one ulp above w′; products that overflow (then
the result is +∞, a valid upper bound, and `sub_down(dist, +∞)` = −∞ ≤ 0 triggers the refusal at 69).
Counterexample: none.

### Verdict

Changed part 1 (products and the quotient at lines 63–64, 67, 71, 77 take one step outward with `mul_up`/`div_up`/
`add_up`): AGREES — Lemma N gives each step unconditionally on magnitude, which is exactly what the purely relative
`up` could not give for subnormal or underflowing exact results; instances E1 and E2 show the old lines failing and
the new lines holding.
Changed part 2 (the section-3 paragraph naming the helpers and the reason): AGREES — accurate for lines 67, 68 and 71
and correct as to why `up` alone did not suffice; at 92e94b3 the clause for lines 63–64 is present and checked
against the code, discharging remark E3.
Steps that use it (certify.py 1669/1671, `certify_eigenspace` 106/110/113 and every downstream user of s): AGREES —
the change is monotone upward in s_DK, so s = min(s₆, s_DK) can only rise and every bound monotone in s is
preserved with no further argument.
**Verdict: AGREES — the arithmetic is outward at every product and quotient, unconditionally on magnitude, the five
reported failures are repaired, and at 92e94b3 the section-3 paragraph records every changed line, including the
`mul_up` at 63–64 that carries the bound when σ is subnormal.**
