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
