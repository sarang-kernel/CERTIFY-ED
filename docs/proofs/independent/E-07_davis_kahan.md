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

## Further re-derivation of the merged changes: certify.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, for E-07, only the twelve changed module-level items of `certify_ed/certify.py` between
1e0fff0 and 3cd2d34, and every statement or step of E-07 that uses them. E-07's section 3 names `certify.py`
as a file ("`certify_ed/certify.py` (branch `fix/numerics-3.4`; `certify.py` is cited by function and variable
names, not by line numbers, since it moves with every change)"), so every function and constant in it counts as
mapped.

### Items E-07 uses

E-07's section 1 is Lemma 1, Lemma 1′, Lemma 2, Proposition 1 (with its *Model shift (S1)* paragraph), Lemma 3,
Proposition 2 (C-12), Proposition 3 (C-13) and Lemma 5. The quantity σ of the model-shift paragraph is the only
one produced by a changed item:

* `_builder_shift` — σ, through S1's `model_shift_bound`, entering w′_σ = (‖XᴴR_ref‖₂ + (1+η)σ)/(1−η) +
  δ·spread/√(1−η) and s_DK,σ = (‖R_ref‖_F + √(1+η)σ)/(√(1−η)(dist − w′_σ)).
* `_certify` — through `eps_s3`, the shift the S4 loop uses, and through the new `labels_hook(...,
  model_shift=eps_s3)` call and the `s4_ref` / `_declared_model_crosses` block, which touch Proposition 2's
  commutator hypothesis ‖[A, S]‖₂ ≤ c.
* `check_model_fidelity` / `_check_model_fidelity` — which decide whether S1 is CERTIFIED and what σ is.

`_NORMAL_MIN` and `_builder_underflow_terms` enter σ's value. The remaining six —
`Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_declared_drop`, `_declared_model_crosses` (for the Lemmas
and Propositions other than 2), `_pair_record`, `_spec_not_hermitian` — are used by no statement of E-07,
with `_declared_model_crosses` and `_spec_not_hermitian` entering only Proposition 2's dispatch, treated below.

## Proofs

**σ in Proposition 1's model-shift paragraph.** The paragraph's hypothesis is "‖H_spec − H_ref‖₂ ≤ σ". The step
E-07 needs is that the σ `certify` supplies satisfies it. The changed `_builder_shift` supplies exactly that
(its docstring's first clause, Lemma A1′/A3′ of Appendix A, cited), with the following directional checks:

* The new early return `0.0` for `all(c == 0 …)` is exact: every contribution of the build is a product with a
  binary64-zero factor, hence exactly 0, so H_ref = H_spec = 0 and ‖H_spec − H_ref‖₂ = 0 ≤ 0. The hypothesis
  holds with equality.
* The first branch is bit-identical to 3.3.1 except for `math.inf if math.isnan(val) else val`. A nan σ bounds
  nothing; mapping it to +inf makes the hypothesis ‖H_spec − H_ref‖₂ ≤ σ hold vacuously and makes w′_σ = +inf,
  so `dist > w′_σ` is False and Proposition 1 states nothing. This is the safe direction and is a strict
  improvement: at 1e0fff0 a nan σ would have entered w′_σ and s_DK,σ, and the comparison `dist > w′_σ` with a
  nan is False in Python as well, so the conclusion was withheld there too — but a nan recorded as a bound is
  worse than +inf, and the S2/S4 records would have carried it.
* The second branch gives γ_W/(1 − γ_W)·√(row + X)·√(col + X) + E with every operation upward:
  `g_up = div_up(nu, 1 − nu)` ≥ γ_W (nu = width·U exact, 1 − nu exact);
  `G = div_up(g_up, sub_down(1.0, g_up))` ≥ γ_W/(1 − γ_W) (denominator rounded down);
  `s_r = nextafter(√(add_up(row, X)), inf)` ≥ √(row + X), likewise `s_c`;
  `add_up(mul_up(G, mul_up(s_r, s_c)), E)` ≥ the product plus E. A nan is mapped to +inf.
* The guard between the branches uses `mul_down` on both slack terms, so it under-states the admissible slack
  and pushes a borderline case into the explicitly additive branch. Safe.

So σ remains an upper bound on ‖H_spec − H_ref‖₂, and the arithmetic of w′_σ and s_DK,σ in
`sin_theta_davis_kahan` and `enclosure._cluster_bound` is untouched by the diff. The increments (1+η)σ and
√(1+η)σ, and the division by √(1−η)(dist − w′_σ), keep their constants. Proposition 1 with the model shift
holds with the same constants.

*The strengthened post-condition.* The new docstring adds "and on ‖hermitian_part(H_ref) − H_spec‖₂". E-07's
R_ref := H_refX − XΛ and XᴴR_ref are formed with the stored H_ref, and the paragraph's hypothesis is stated
for H_ref, so E-07 needs only the first clause. The second is extra. One remark: `_check_model_fidelity`'s
sector branch replaces `H_full_ref` by `hermitian_part(H_full_ref)` before the audit, and the comment "the
builder shift covers the symmetrisation" is now backed by the function's own stated post-condition rather than
by the caller's argument. For the full-space (non-sector) path `_certify` uses `Href` as built; where it takes
a Hermitian part, the same clause applies.

**Proposition 1's `dist`, and the new `eps_s3` branches.** E-07's Proposition 1 is evaluated inside S4's
cluster loop, whose dispatch `_certify` changed. The new

    elif not math.isfinite(eps_s3):
        statements.append(_stmt("S4.eigenspaces", "INCONCLUSIVE", "the model shift of S1 is not finite: no
                                separation or projector bound is stated for the declared model", …,
                                reason_code="NONFINITE_BOUND"))

withholds the whole loop when the shift is not finite. Previously such a run reached `sin_theta_davis_kahan`
with `eps_s3 = +inf`, so `dist` (a lower bound on the distance from [a, b] to the other eigenvalues of H_spec,
which is formed by subtracting the shift) would be −inf and w′_σ = +inf; the test `dist > w′_σ` is False, so
s_DK was not formed, but the record still carried the cluster with non-finite separation fields. Withholding
is the conservative direction and does not weaken any E-07 bound.

Likewise the new `elif nonfinite and X is not None and opts.eigenspaces != "none"` branch (S4 NOT_CHECKED with
NOT_APPLICABLE) and the corrected `no_vectors` computation only change which NOT_CHECKED reason code is
recorded for a claim with non-finite values; in both the old and the new code the loop does not run, so
Proposition 1, Lemma 3 and Proposition 3 are not evaluated. No constant changes.

**Proposition 2 (C-12) and the changed label dispatch.** Proposition 2's conclusion is conditional on the
recorded hypothesis ‖[A, S]‖₂ ≤ c, where A is the operator the statement refers to. Three changes bear on it.

*(a) `s4_ref` replaces `comm_op`/`ref`.* At 1e0fff0, both the exact-symmetry commutation test and
`labels_hook` used `Href if Href is not None else (op if is_matrix(op) else None)` — the reference built from
the spec when one exists, else the producer's matrix. At 3cd2d34,

    declared = spec is not None and s1_status == "CERTIFIED" and audit is None
    if declared or claim.operator is None:
        s4_ref = Href if Href is not None else (op if is_matrix(op) else None)
    else:
        s4_ref = op if is_matrix(op) else None

So when S1 certified the operator against the spec outside a sector (`declared`), or when the producer gave no
operator, the reference built from the spec is used, as before; otherwise the producer's matrix is used where
previously `Href` would have been preferred. The change matters for E-07's Proposition 2 because A there is
"the operator the statement refers to": with a producer matrix that S1 did *not* certify against the spec
(S1 not CERTIFIED, or a sector audit present), the statements S2–S4 concern the producer's matrix, so
measuring the commutator on it is the correct choice; measuring it on `Href` would have bounded
‖[H_spec_build, S]‖, not ‖[A, S]‖. The new dispatch therefore brings the matrix used into agreement with the
A of Proposition 2. The `commutation_checked_on` field is updated accordingly
(`"reference matrix built from the spec" if comm_op is not None and comm_op is Href else …`), so the record
names the matrix actually used.

*(b) `_declared_model_crosses`.* When `declared` and `commutes_diagonal(s4_ref, sdiag)` is True, the new code
additionally requires `not crosses[name][0]`, i.e. that the *declared model* — not merely its build — commutes
with diag(sdiag). For n ≤ `opts.exact_max_dim` this is decided on `checker.exact_matrix` (exact couplings and
amplitudes, contributions summed exactly, zero entries dropped); above it on
`construct.contributions_cross` (a single nonzero monomial contribution joining two values of S). This
strengthens the hypothesis under which an exact quantum-number label is CERTIFIED: at 1e0fff0 a build in which
a term that crosses S is lost to rounding or underflow would pass `commutes_diagonal` and the label would be
CERTIFIED although [H_spec, S] ≠ 0. E-07's Proposition 2 is about an approximate symmetry with a recorded c,
so this change does not alter Proposition 2's statement; it alters the exact-symmetry path of
`certify_quantum_numbers`, which E-07's Proposition 2 explicitly contrasts with ("For an exact symmetry
(c = rounding only) it recovers Proposition 7's conclusion"). The remark for E-07 is that the exact path is now
strictly harder to certify, so the contrast sentence remains true and its exact branch is sounder.
The docstring's justification "H = D K D^{-1} with D positive diagonal, so an entry of H is zero exactly when
that of K is" is a statement of `checker.exact_matrix`'s construction and is not re-derived here; what matters
for E-07 is only the direction: a label is CERTIFIED in strictly fewer cases.

*(c) `labels_hook(..., model_shift=eps_s3)`.* The comment states "when `declared`, the clusters are those of
the declared model, within eps_s3 of the Hermitian part of s4_ref: labels_hook adds the term 2 eps_s3 ‖S‖₂ to
the commutator bound (Corollary C12′; a model shift that is not a non-negative number is taken there as +inf)".
This is exactly the term `c12_labels.md`'s Corollary C12 names ("plus the term 2σ‖S‖₂ when S1 adds a model
shift σ > 0, Corollary C12′ there, since round 15b"). For E-07's Proposition 2 the hypothesis is ‖[A, S]‖₂ ≤ c
with A the certified operator. With a model shift σ, the commutator measured on the stored reference satisfies
‖[H_spec, S]‖₂ ≤ ‖[H_ref, S]‖₂ + ‖[H_spec − H_ref, S]‖₂ ≤ ‖[H_ref, S]‖₂ + 2‖H_spec − H_ref‖₂‖S‖₂ ≤
c_measured + 2σ‖S‖₂, by ‖[E, S]‖₂ = ‖ES − SE‖₂ ≤ 2‖E‖₂‖S‖₂. So the added term is exactly what is needed and the
constant 2 is correct and not improvable by this route (take E = S with ‖S‖₂ = 1 and a second matrix for which
ES and SE have opposite signs — the factor 2 is attained in the limit). Proposition 2's conclusion is then
stated for A = H_spec with the recorded c = c_measured + 2σ‖S‖₂. The constant of Proposition 2 itself —
D = (2s + 2s² + η)‖S‖₂ + (c + ‖S‖₂w/2)/γ₀ — is unchanged; only the c that is fed into it is widened, which
widens D, the safe direction.
A model shift that is not a non-negative number is taken as +inf by `labels_hook`, giving c = +inf and
D = +inf: true but vacuous, and the C-12 record is then INCONCLUSIVE by `c12_labels.md`'s Lemma D (bound +inf).
Conservative.

**Lemma 1, Lemma 1′, Lemma 2, Lemma 3, Proposition 3, Lemma 5.** These are matrix statements and rounding
lemmas evaluated in `davis_kahan.py`, `eigenspace.py` and `enclosure.py`; none of the twelve changed items
appears in them. Lemma 5's γ̇ terms use `fp.gamma_dot`, unchanged. Proposition 3's
|tr(P₁P₂) − tr(X₁X₁ᴴX₂X₂ᴴ)| ≤ g(s₁+η₁) + g(1+η₁)(s₂+η₂) uses only the two clusters' s and η. No constant
changes.

**`_spec_not_hermitian` and E-07's hypotheses.** E-07's Lemmas 1 and 1′ require A Hermitian (spectral projector
P, eigenvalues of A), and the model-shift paragraph requires H_spec Hermitian. At 1e0fff0 nothing tested it; at
3cd2d34 `_check_model_fidelity` makes S1 FAILED when the declared model is not Hermitian (on the two paths that
run the test). A FAILED S1 leaves `model_shift = 0.0` in `_certify` and the statements then "refer to the
operator used" (the wrapper's docstring), i.e. to the producer's matrix or to the build — for which S2–S4 take
the Hermitian part. So E-07's Hermiticity hypothesis is now either tested (declared model) or supplied by
`hermitian_part` (operator used). Strengthening, no constant change.

## Findings

**F1 (the commutator matrix now matches the A of Proposition 2).** At 1e0fff0, `comm_op` and `labels_hook`'s
`ref` preferred `Href` whenever a reference was built, even when S1 had not certified the producer's matrix
against the spec, so Proposition 2's recorded hypothesis ‖[A, S]‖₂ ≤ c was measured on a matrix different from
the A the S4 statements concern.
Exact instance of the old behaviour: a two-site spin-1/2 claim with a producer operator `op` that differs from
the spec build in one entry by more than `product_tolerance`, so S1 is FAILED but S2–S4 still run on `op`
(the statements then refer to `op`). At 1e0fff0 `comm_op = Href` and the commutator was measured on the spec
build; the label record said "reference matrix built from the spec" while the cluster bounds concerned `op`.
At 3cd2d34, `declared` is False (S1 not CERTIFIED) and `claim.operator` is not None, so
`s4_ref = op` and the commutator is measured on `op`, which is the A of Proposition 2.

**F2 (the exact-symmetry path is strictly harder to certify, by `_declared_model_crosses`).** When `declared`,
a label is CERTIFIED only if the declared model — on the exact matrix up to `exact_max_dim`, else on single
contributions — does not join two values of S. E-07's Proposition 2 contrasts the approximate case with "an
exact symmetry (c = rounding only)"; that exact branch is now sounder.
Exact instance of the old behaviour: a spin-1/2 two-site spec with terms `'xx'` and `'yy'` whose couplings are
chosen so that the ΔS^z = ±2 parts cancel exactly in the declared model (the standard S^x S^x + S^y S^y
combination), while a third term of magnitude 2⁻¹⁰⁷⁴·κ joins two S^z values and underflows to 0 in the build.
At 1e0fff0 `commutes_diagonal(Href, sdiag)` is True and the label is CERTIFIED although [H_spec, S^z] ≠ 0. At
3cd2d34 the n ≤ `exact_max_dim` path forms `checker.exact_matrix`, finds `s[ex.rows] != s[ex.cols]` at that
entry, and records the note "the matrix tested (commutation_checked_on) commutes with S, but the declared
model in exact arithmetic has a nonzero entry between two different values of S (lost in the build, by
rounding or underflow), so [H, S] = 0 does not hold for the declared model", with `okc = False`.

**F3 (the 2σ‖S‖₂ term, and the constant 2).** The new `model_shift=eps_s3` argument makes `labels_hook` widen
the commutator bound by 2σ‖S‖₂. The inequality ‖[E, S]‖₂ ≤ 2‖E‖₂‖S‖₂ is tight in the worst case, so the
constant 2 cannot be lowered by this route. Proposition 2's own constants are unchanged and D is widened, the
safe direction.
Counterexample: none.

**F4 (a non-finite shift now withholds S4 instead of running it).** The new `elif not math.isfinite(eps_s3)`
branch makes S4 INCONCLUSIVE with NONFINITE_BOUND; previously the loop ran with an infinite shift and
Proposition 1's conclusion was withheld only by the test `dist > w′_σ` being False, while the cluster record
still carried non-finite separation fields.
Exact instance of the old behaviour: the two-site spin-1/2 spec with term `'zz'` and coupling 2¹⁰²³;
`_builder_shift`'s `row*col` overflows and the 3.3.1 formula returns +inf. At 1e0fff0 S1 stayed CERTIFIED,
`model_shift = inf`, `eps_s3 = inf`, and the S4 loop ran. At 3cd2d34 S1 is INCONCLUSIVE (the wrapper) and S4 is
INCONCLUSIVE with NONFINITE_BOUND.

**F5 (the nan guard of `_builder_shift`).** Both branches now return +inf for a nan. A nan σ bounds nothing;
+inf does (vacuously). This removes a nan from the recorded `model_shift_bound`, from w′_σ and from s_DK,σ.
Exact instance of the old behaviour: a spec for which `row` overflows to +inf while `col` is 0 (a letter whose
only nonzero amplitude is a huge value in one shift direction, with no amplitude reachable in the other, so
that one directional sum is 0 and the other overflows). Then `row*col = inf*0 = nan` and the 3.3.1 formula
returns nan at 1e0fff0.

**F6 (six changed items used by no E-07 statement).** `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`,
`_declared_drop`, `_pair_record`, `_NORMAL_MIN` and `_builder_underflow_terms` (the last two only inside σ)
appear in no statement of E-07; `_spec_not_hermitian` and `_declared_model_crosses` enter only the dispatch
(F2, and the Hermiticity remark above), not a constant of a statement.
Counterexample: none.

## Verdict

* `_builder_shift` (σ of Proposition 1's model-shift paragraph): **AGREES** — upper bound on
  ‖H_spec − H_ref‖₂ in every branch, upward rounding throughout, guard tested with downward-rounded slack,
  exact all-zero return, nan mapped to +inf; w′_σ and s_DK,σ keep their constants.
* `_certify` (the S4 dispatch, `s4_ref`, `labels_hook(model_shift=eps_s3)`): **AGREES-WITH-REMARKS** — the
  commutator is now measured on the matrix the S4 statements concern (F1), the 2σ‖S‖₂ widening is exactly the
  term Proposition 2's hypothesis needs with the tight constant 2 (F3), and a non-finite shift withholds S4
  (F4); no constant of Proposition 2 or Proposition 1 changes.
* `check_model_fidelity`, `_check_model_fidelity`: **AGREES** — the wrapper only converts a CERTIFIED S1 with a
  non-finite shift into INCONCLUSIVE; the body is moved verbatim apart from the Hermiticity gate, which
  strengthens the hypothesis of Lemmas 1 and 1′.
* `_declared_model_crosses`, `_spec_not_hermitian`: **AGREES-WITH-REMARKS** — used only by the dispatch; both
  make a CERTIFIED outcome strictly harder (F2), which E-07's statements do not contradict.
* `_NORMAL_MIN`, `_builder_underflow_terms` (inside σ): **AGREES**.
* `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_declared_drop`, `_pair_record`: **AGREES** — used by no
  statement and no step of E-07.

**Verdict: AGREES-WITH-REMARKS — σ keeps its meaning and direction in every branch, Propositions 1, 2 and 3
keep their constants, and the changed dispatch brings the matrix of Proposition 2's commutator hypothesis into
agreement with the A of the S4 statements while widening c by the tight 2σ‖S‖₂.**

## Further re-derivation of the merged changes: the label code (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the changed passages of section 3 of E-07 (the code mapping) and the changed code they map to,
namely `davis_kahan.commutator_bound`, `davis_kahan.labels_hook`, `davis_kahan.approximate_symmetry_label` and
`davis_kahan._infinite_commutator_reason`, read against the cited statement of `docs/proofs/labels_underflow.md`
(Lemmas X, A, I, K, F, Corollaries S4′ and C12′, Assumption C), which is taken as given and not re-derived. The
statements of section 1 of E-07 are unchanged by the diff; what changed is which function realises Lemma 5 (a) and
(b) and under which hypotheses, so the re-derivation below is of the mapping and of the code, and of the use of the
cited results.

### Proofs

**Proposition 1 mapping (lines 55–80 of davis_kahan.py, model-shift lines 64–66).** The diff changes only line
numbers, the branch name, the removal of the parenthetical "(the value passed is `eps_s3`, certify.py line 1670 at
8a60887)" and the replacement of absolute `certify.py` line numbers by function and variable names (`w_prime`,
`gap`, `s`, `s_dk`, `J_c`, "the S4 loop of `certify.certify`"). No constant, no rounding direction and no hypothesis
of Proposition 1 or of its model-shift variant changes. The statement of the mapping, that each of the two
increments is formed by `mul_up` of σ with `up`(√(1+η)) resp. `up`(1+η) and added by `add_up`, and that w′ uses
`mul_up`, `add_up`, `up`, the gap `sub_down` and s_DK `mul_up`, `div_up`, `up`, is unchanged text; this leg
therefore has nothing to re-derive here beyond the observation that citing `certify.py` by name rather than by line
is a documentation choice that cannot weaken a bound. The mapping remains checkable only to the extent that the
named variables exist with those roles; that is a code-identity claim, not a mathematical one.

**Lemma 5 (a) now realised by Lemma K (the `commutator_bound` entry of section 3).** The changed bullet asserts:
`commutator_bound` takes every step upward, adds `umin_term(2 w_H w_S (κ + 2))` for the products that underflow,
and returns +∞ for H or S not exactly Hermitian or for a product that is not finite, citing Lemma K. Read against
the cited wording of Lemma K, the assertion is a faithful summary of its hypotheses and its conclusion, with one
qualification: Lemma K also returns +∞ for n > 2²⁶ (`fp.GUARD_RANGE_MAX`), and the changed bullet of E-07 does not
name that case. The code does implement it (`guard_range_findings` in `commutator_bound`), and the omission in the
bullet is an incompleteness of the mapping text, not of a bound: an unnamed extra refusal can only make the
returned value larger (+∞), never smaller. So the bullet is sound but incomplete as a description.

The substantive point for E-07 is that Lemma 5 (a) as stated in section 1 is now *not* the statement the code
realises. Lemma 5 (a) states the entrywise inequality |C − [H, S]| ≤ γ̇_{w_H+1}|H||S| + γ̇_{w_S+1}|S||H| and
"bounded by the ∞-norm of |C| plus the entrywise bound". That is a relative-error statement; in the subnormal range
it is false (the cited preamble of `labels_underflow.md` says so explicitly, and Lemma K exists for that reason).
The code at 3cd2d34 computes the strictly larger quantity of Lemma K: k_H = div_up(γ̄_{w_H+1}, sub_down(1, γ̄′_{w_H}))
rather than γ̇_{w_H+1}, and the additive t_u. Hence what the code returns is an upper bound on what Lemma 5 (a)'s
expression would give whenever that expression is itself valid, and is valid also where Lemma 5 (a) is not. No
bound is weakened. But section 1 of E-07 was not edited: Lemma 5 (a) still reads as the statement with γ̇ alone and
with no additive term and no Hermiticity or guard-range refusal, while section 3 now points at Lemma K. The
document is therefore internally inconsistent in the direction of *understating* what the code does; a reader who
takes Lemma 5 (a) at face value and the mapping at face value will attribute to `commutator_bound` a bound that is
smaller than the one it computes. This is a documentation gap, not an unsound bound.

Checking the code against Lemma K line by line (the mapping claim of the bullet):

- H, S are widened and summed exactly (`binary64`, `summed`) and converted to CSR before any arithmetic, so the
  stored matrices of Lemma K are the ones used.
- w_H, w_S are the largest stored-entry counts per row, clamped below by 1 (`max(..., 1)`), which matters for an
  empty or all-zero row pattern; Lemma K's constants are monotone increasing in w, so raising w to 1 cannot lower
  the bound. For w = 0 the exact γ̄₁ ≥ γ̄₀ = 0, so the clamp is upward and safe.
- k_H = `div_up(gamma_dot_up(wH + 1, cplx), sub_down(1.0, gamma_dot_up(wH, False)))` matches Lemma K's k_H =
  `div_up`(γ̄_{w_H+1}, `sub_down`(1, γ̄′_{w_H})) exactly, including the real flag `False` in the denominator (γ̄′ is
  the real constant in Lemma K's wording). By Lemma N the quotient is an upper bound on the exact quotient of the
  two computed binary64 arguments; by Lemma G the numerator is at least the exact γ_{w_H+1} (or 2γ_{w_H+5}) and the
  denominator is at most the exact 1 − γ_{w_H}, so k_H is at least the exact ratio. One hypothesis is needed and is
  not enforced in the code: `sub_down(1, γ̄′_{w_H})` must be positive. Lemma K's standing hypothesis w_H ≤ 2²⁶ with
  u = 2⁻⁵³ gives γ̄′_{w_H} ≲ 2²⁶·2⁻⁵³ ≪ 1, so the denominator is positive whenever the guard-range refusal has not
  fired; since the guard-range test precedes the use of k_H in the returned value (the early return happens before
  `E1.data, E2.data = mul_up(...)`), the hypothesis is in fact enforced by the n ≤ 2²⁶ check, provided w ≤ n. For a
  CSR matrix w ≤ number of columns = n, so it is. This closes the step.
- aH = `abs_up(H)`, aS = `abs_up(S)` are entrywise ≥ |H|, |S| by Lemma M (cited), so E1 = fl(aH·aS) and E2 =
  fl(aS·aH) are the fl(|H|↑|S|↑), fl(|S|↑|H|↑) of Lemma K.
- The refusal test `not (herm and not gr and all finite C.data and all finite E1.data and all finite E2.data)`
  returns the dict with bound +∞. Lemma K lists exactly these causes (+∞ when H or S is not exactly Hermitian, n >
  2²⁶, or a stored entry of fl(HS) − fl(SH), fl(|H|↑|S|↑) or fl(|S|↑|H|↑) is not finite). The code tests
  `np.isfinite` on `C.data`, `E1.data`, `E2.data`, which are the *stored* entries; that is what Lemma K says
  ("a stored entry ... is not finite"). Agreement.
- `E1.data, E2.data = mul_up(E1.data, kH), mul_up(E2.data, kS)`: the products by k one step up, as Lemma K says.
  `mul_up` is Lemma N upward on each entry.
- `E = (E1 + E2).tocsr(); E.data = np.nextafter(E.data, np.inf)`: the sum of the two parts one step up. The
  justification needs that each stored entry of E1 + E2 is the sum of at most two non-negative binary64 numbers, so
  one `nextafter` upward bounds the exact sum (Lemma N as a one-step bound). For CSR addition SciPy sums the
  matching stored entries; an entry present in only one operand is copied exactly, and `nextafter` on it is still
  an upper bound. Agreement, with the remark that `nextafter` upward of an exact value is a strict over-estimate,
  which is slack, not error.
- `W = (abs_up(C) + E).tocsr(); W.data = np.nextafter(W.data, np.inf)`: the sum with the moduli of C one step up, as
  Lemma K says. Here an entry of `abs_up(C)` may be present where E has none and vice versa; the one-step-up
  argument is the same.
- `t_u = umin_term(2 * wH * wS * (8 if cplx else 3))`: κ + 2 with κ = 6 (complex) resp. 1 (real) gives 8 resp. 3,
  matching Lemma K's `umin_term`(2 w_H w_S (κ + 2)) with the κ of the cited model (κ = 6 complex, 1 real). The
  argument `2 * wH * wS * 8` is a Python int, exact; `umin_term` converts it upward by Lemma A. Agreement.
- `total = float(add_up(float(inf_norm_upper(W)), t_u))` and the return of `total if isfinite else inf`: Lemma K
  says c = `add_up`(`inf_norm_upper`(W), t_u). `inf_norm_upper(W)` ≥ ‖W‖_∞ in any range by Lemma I (cited; its
  hypothesis w ≤ 2²⁶ is met under the guard-range check). `add_up` is upward by Lemma N. Mapping the +∞ of an
  overflowed sum to +∞ is the safe direction. Agreement.
- The chain to the conclusion: ‖HS − SH‖_∞ ≤ ‖W‖_∞ needs that W is entrywise ≥ |[H, S]|, which is Lemma K's
  content and is not re-derived here; ‖·‖₂ ≤ ‖·‖_∞ for an anti-Hermitian matrix needs H, S exactly Hermitian, which
  the code tests by `_is_hermitian` on both. Agreement.

One hypothesis of Lemma K that the code does **not** enforce: Lemma K requires "stored matrices with finite entries
(after `precision.summed`)". If an *input* entry of H or S is already ±∞ or nan, `summed` and `binary64` carry it
through; then `C.data` or `E1.data` will contain a non-finite value and the refusal fires — except in one case: if
H or S contains a nan, `_is_hermitian` compares H against H^H and a nan compares unequal to itself, so `herm` is
False and the refusal fires as well. So the non-finite-input case is covered by the existing tests, not by a
separate check; this is adequate but is a reliance on a side effect rather than an explicit guard.

**Lemma 5 (b) now realised under Lemma F (the `approximate_symmetry_label` entry of section 3).** The changed
bullet says the function "scans S for underflow (Lemma F ...; the cluster vectors are no longer scanned) and checks
that the computed M̂ is finite". Both claims are realised:

- `uf = underflow_scan([(name, S)]) if underflow_check and not (refused or gr) else []` — S only, the cluster
  vectors removed from the scan list. Corollary C12′ (cited) states precisely that the hypothesis on the formation
  of M̂ is replaced by Lemma F's hypothesis on S, "checked by the scan of S alone and the finiteness of M̂". The
  change is exactly what the cited corollary licenses. Whether the scan "flags at least every nonzero S whose
  components are all below 2⁻⁹⁰⁰" (Corollary S4′'s requirement, which applies verbatim to the C-12 path) is a
  property of `fp.underflow_scan`, outside the diff and outside this leg; the cited corollary asserts it.
- `finite_M = bool(np.all(np.isfinite(M)))` after the product and the Hermitian symmetrisation, both inside
  `np.errstate(over="ignore", invalid="ignore")`. Suppressing the warnings does not change the values; the test is
  on the values. The branch `elif not finite_M: INCONCLUSIVE` precedes every branch that could produce a label.
  `est` is set to all-nan when M̂ is not finite and `rec["estimates"]` to None, so no estimate derived from a
  non-finite M̂ is recorded or used. Agreement with the cited hypothesis "let M̂ be finite (both functions check
  it: a record with a non-finite M̂ is INCONCLUSIVE)".
- A new guard-range branch `gr = guard_range_findings(n=n, ...)` with status INCONCLUSIVE and reason code
  FP_GUARD_RANGE. Lemma F's hypotheses include n ≤ 2²⁶ and g < 2²⁴; the code tests n only. Lemma F's own wording
  says "g < 2²⁴ is not used", so the missing g test is harmless under the cited lemma. The n test is new and is in
  the safe direction (it can only produce INCONCLUSIVE where the previous code produced a label).

**Ordering of the branches.** The order is: refused (Hermitian / norm / commutator-bound refusals) → gr → uf →
not finite_M → not finite c_up → not t['valid'] or γ₀ ≤ 0 → the bound branches. Every branch that can yield
CERTIFIED or CERTIFIED-INTERVALS lies after all of these. In particular the new branch `elif not math.isfinite(c_up):
INCONCLUSIVE` closes a path that previously ran on with c_up = +∞: with c = +∞ the symmetry term (c + S w/2)/γ₀ is
+∞ and D = +∞, so `symmetry_label_bound` would have returned a non-finite bound and the record would have been
INCONCLUSIVE anyway via the existing "bound is not finite" handling. The new branch therefore changes the *reason*
text, not the status; it cannot turn an INCONCLUSIVE into a CERTIFIED. Safe, and an improvement in diagnostics.

**`_infinite_commutator_reason`.** Pure diagnostics: it returns a string and reads only `c_record`. It touches no
numeric quantity and no status except that the caller may add `reason_code = "FP_GUARD_RANGE"` when the commutator
record carries `guard_range`. A reason code cannot widen a label. Two remarks on its logic (neither a soundness
issue): the branch `isinstance(c_record.get("model_shift"), dict) and math.isfinite(c_record.get("bound", math.inf))`
is reached only when `c_record["bound"]` is finite, which is exactly when `commutator_bound` succeeded and the
model-shift addition made c infinite; and if `c_record` is the dict returned by the refusal path its `"bound"` is
+∞ and `"hermitian"` is False or `"guard_range"` present, so one of the earlier branches fires. The fall-through
"a product or the sum is not finite" is then the only remaining case. Consistent.

**`labels_hook` and the model-shift term (Corollary C12′).** Three changes.

(i) `cb = commutator_bound(hermitian_part(H_ref), Sm)` instead of `commutator_bound(H_ref, Sm)`. Corollary C12′
states that the commutator bound c that `labels_hook` passes must be a bound on ‖[A, S]‖₂ for A =
`construct.hermitian_part`(H_ref). The code now computes exactly that. Note that this is not slack but a necessary
repair: `commutator_bound` refuses a non-Hermitian H with +∞, so before the change a non-exactly-Hermitian H_ref
gave c = +∞ and hence INCONCLUSIVE; now it gives a finite bound on the commutator with the symmetrised matrix,
which is the matrix the statements refer to. The change widens the set of cases that reach a label, and its
soundness rests entirely on the cited claim that A = hermitian_part(H_ref) is the matrix `certify` certifies. This
leg cannot verify that claim from the material given (it is a property of `certify`, cited by name only); it is
recorded below as an open condition.

(ii) σ = `upper_float(model_shift, nonnegative=True)[0]`, +∞ for a value that is not a non-negative real number, as
Corollary C12′ requires ("a σ that is not a non-negative real number is taken as +∞"). By Lemma C this σ is the
least binary64 number ≥ the exact model shift, so σ ≥ the true shift. Upward is the safe direction here, since σ
enters a bound additively with a positive coefficient.

(iii) When σ > 0: `s_up = max(float(inf_norm_upper(Sm)), float(inf_norm_upper(Sm.conj().T.tocsr())))`, `term = 0.0
if s_up == 0 else float(mul_up(2.0 * sigma, s_up))`, `c = float(add_up(c, term))`. Corollary C12′ specifies c′ = c
⊕↑ (2σ ⊗↑ s̄) with s̄ = max(`inf_norm_upper`(S), `inf_norm_upper`(S^H)). The code matches, with these steps to
check:

- s̄ ≥ ‖S‖₂. By Lemma I, `inf_norm_upper`(S) ≥ ‖S‖_∞ and `inf_norm_upper`(S^H) ≥ ‖S^H‖_∞ = ‖S‖₁. Then ‖S‖₂ ≤
  √(‖S‖₁‖S‖_∞) ≤ max(‖S‖₁, ‖S‖_∞) ≤ s̄. Valid for any matrix; no Hermiticity needed. The docstring's "||S||_2 <=
  max(||S||_1, ||S||_inf)" is this step.
- ‖[H, S]‖₂ ≤ ‖[A, S]‖₂ + 2σ‖S‖₂ with ‖H − A‖₂ ≤ σ: [H, S] − [A, S] = [H − A, S], and ‖[H − A, S]‖₂ ≤ 2‖H −
  A‖₂‖S‖₂ ≤ 2σ‖S‖₂ by submultiplicativity and the triangle inequality. Elementary and valid in any range (the
  spectral norm is exact mathematics here, not floating point). This is the content Corollary C12′ cites, and this
  leg re-derives it in one line; it holds unconditionally for the exact matrices.
- `2.0 * sigma`: the docstring says "2 sigma exact or +inf". Doubling a binary64 number is exact unless it
  overflows, in which case it is +∞ under round-to-nearest (for σ > Ω/2). Either way 2.0*σ ≥ 2σ exactly. Then
  `mul_up` is upward (Lemma N) and `add_up` is upward (Lemma N). So c′ ≥ c + 2σ s̄ ≥ ‖[A,S]‖₂ + 2σ‖S‖₂ ≥
  ‖[H,S]‖₂, provided c ≥ ‖[A,S]‖₂, which is Lemma K.
- The guard `term = 0.0 if s_up == 0 else ...` : when S = 0 (so s_up = 0) the exact term 2σ·0 = 0, and setting term
  = 0.0 avoids nan from ∞·0 when σ = +∞. With S = 0 the exact commutator is 0 and c ≥ 0, so c′ = c is a valid
  bound. Safe. When s_up > 0 and σ = +∞, `mul_up(inf, s_up)` = +∞ and c′ = +∞ — which the new INCONCLUSIVE branch
  in `approximate_symmetry_label` then reports. Safe.
- `cb = dict(cb, model_shift={...})`: the term is recorded on its own, as Corollary C12′ requires
  (`hypothesis.record.model_shift`). Note the field here is on the *commutator* record `cb`, which
  `approximate_symmetry_label` stores as `c_record`; whether that lands at `hypothesis.record.model_shift` in the
  final record is a matter of how `approximate_symmetry_label` nests `c_record`, which the diff does not show.
  Recorded as a mapping remark, not a bound issue.
- With σ = 0 the branch is skipped and c is passed unchanged, as Corollary C12′ says ("With σ = 0 it passes c").
  The test is `if sigma > 0`, and σ = `upper_float(0.0)[0]` = 0.0, so σ = 0 exactly skips. A negative model_shift
  gives σ = +∞ (refused by `nonnegative=True`), hence > 0, hence the term fires and c′ = +∞ — the safe direction
  for an argument the statement calls invalid.

**What the changed mapping does not cover.** Corollary C12′ attaches to the model-shift path a further hypothesis
that has no derivation document: that S4 grows its cluster bounds with the model shift under √(1 + η) + δ < 2.5,
"which `certify` does not test". The changed E-07 bullet says `model_shift` = `eps_s3` and names Corollary C12′,
but does not repeat that this case rests on an untested hypothesis. Since the hypothesis lies in `certify` and not
in the functions E-07 maps, this is an omission of a cross-reference rather than a defect of the mapping; it is
listed below as an open condition because a reader of E-07 alone would not learn of it.

### Findings

**F1 — Lemma 5 (a) in section 1 no longer describes the code that section 3 maps to it.** Section 1's Lemma 5 (a)
states the entrywise bound γ̇_{w_H+1}|H||S| + γ̇_{w_S+1}|S||H| with no additive term, no Hermiticity refusal and no
guard range; the code at 3cd2d34 computes k_H ≥ γ̇_{w_H+1}/(1 − γ_{w_H}) times the *computed* absolute products,
plus `umin_term(2 w_H w_S (κ + 2))`, and refuses three further cases. The computed value is larger, so no bound
fails; but the document as it stands does not state what the code computes. Exact instance: H = S = [[2⁻¹⁰⁶⁰]]
(1×1, real). Then w_H = w_S = 1, [H, S] = 0, C = 0, fl(|H||S|) = fl(2⁻²¹²⁰) = 0 (it underflows to zero), so Lemma 5
(a)'s expression gives ‖|C|‖_∞ + ‖E‖_∞ = 0, while the code returns t_u = `umin_term(2·1·1·3)` =
ldexp(6, −1075) + 2⁻¹⁰⁷⁴ = 6·2⁻¹⁰⁷⁵ + 2·2⁻¹⁰⁷⁵ = 8·2⁻¹⁰⁷⁵ = 2⁻¹⁰⁷². Here the exact commutator is 0 and both are
valid, but the two differ, which exhibits that the mapping text and the statement denote different quantities. The
same inputs with H = [[2⁻¹⁰⁶⁰]], S = [[0, 2⁻¹⁰⁶⁰], [2⁻¹⁰⁶⁰, 0]] (2×2, H padded by a zero row/column) keep [H, S] =
0 but make every absolute product underflow to 0, so Lemma 5 (a)'s bound is 0 while the exact statement needed is
the one with the additive term. No value is below the exact quantity in these instances; the finding is that
section 1 was not updated with section 3.

**F2 — the changed bullet omits the guard-range refusal of Lemma K.** The bullet lists "+∞ for H or S not exactly
Hermitian or a product that is not finite" but not "or n > 2²⁶". Counterexample to the *text*, not to a bound:
any H, S of dimension n = 2²⁶ + 1 returns bound = +∞ with `guard_range` set, a case the bullet does not describe.
Exact instance: n = 67108865 = 2²⁶ + 1, H = S = the zero sparse matrix of that size; `commutator_bound` returns
{'bound': inf, ..., 'guard_range': [...]}, while the bullet's enumeration would predict a finite bound (both are
exactly Hermitian, the single product is finite and C is empty). The returned +∞ is the conservative direction.

**F3 — `_is_hermitian` is the only barrier against non-finite *input* entries.** Lemma K's hypothesis is "stored
matrices with finite entries (after `precision.summed`)". The code checks finiteness of `C.data`, `E1.data`,
`E2.data`, not of `H.data`, `S.data`. For an input containing +∞ the derived products are non-finite and the
refusal fires. For an input containing nan, `_is_hermitian` fails (nan ≠ nan) and the refusal fires. The case is
covered, but by two different mechanisms neither of which names the hypothesis.
Exact instance where the cover is thin: H = [[0, ∞], [∞, 0]], S = [[1, 0], [0, −1]] (both exactly Hermitian as
stored, since ∞ == ∞). C = H@S − S@H has entries ∓2∞ → ±∞ in the off-diagonal (actually ∞·1 − (−1)·∞ = ∞ + ∞ = ∞),
non-finite, so the refusal fires and the bound is +∞. Correct, but by the finiteness test on `C`, not by a test on
the hypothesis. Counterexample to a bound: none.

**F4 — the model-shift term's record location.** `labels_hook` writes `model_shift` into `cb`, the commutator
record, and passes it as `c_record`; Corollary C12′ names the location `hypothesis.record.model_shift`. Whether
`approximate_symmetry_label` places `c_record` under `hypothesis.record` is not shown by the diff.
Counterexample: none (no numeric quantity is involved).

**F5 — `labels_hook` now bounds the commutator of `hermitian_part(H_ref)`, and the soundness of that rests on an
unshown property of `certify`.** Corollary C12′ asserts that A = `construct.hermitian_part`(H_ref) is the matrix
`certify` certifies. If in some path `certify` bounds H_ref itself and H_ref is not exactly Hermitian, then the
cluster quantities s, η, sep refer to one matrix and c to another, and the composition of Proposition 2 with
Lemma K would not close. The cited corollary states the property; this leg takes it as given.
Counterexample: none inside the cited hypotheses.

**F6 — the `w ← max(w, 1)` clamp.** For an n×n matrix with an empty stored pattern, `np.diff(H.indptr).max()` is 0
and the old code used w = 0; the new code clamps to 1. γ is increasing in its index so the clamp raises the bound,
and `gamma_dot_up(0, ...)` would give 0, making k_H = 0 and E = 0 — which is correct only because all the products
are then exactly 0. The clamp removes the need for that argument. Exact instance where old and new differ: H = the
2×2 zero sparse matrix with no stored entries, S = [[1, 0], [0, −1]] stored. Old: w_H = 0, k_H built from
γ̇₁ anyway (index +1), so no difference in the returned value since E1 = 0 entrywise. The clamp changes nothing
numerically here; it is a guard against `gamma_dot_up(0, ·)` elsewhere. Counterexample: none.

**F7 — slack from the two `nextafter` steps.** `E.data` and `W.data` each take one unconditional step up, including
on entries that are exact sums (a single stored entry copied through a CSR addition, or a sum of two binary64
numbers that is itself representable). The result exceeds the exact sum, which is the safe direction, at a cost of
one ulp per entry. Exact instance: H = S = [[1]]. Then C = 0 (one stored zero or none), E1 = E2 = [[1]], k_H = k_S
= γ̄₂/(1 − γ̄′₁) > 0, E = fl(k_H + k_S) stepped up, W = E stepped up again, so the returned bound exceeds the exact
entrywise bound by two ulps plus t_u = 2⁻¹⁰⁷² while the exact commutator is 0. Harmless slack.
Counterexample to a bound: none.

**F8 — `np.errstate(over="ignore", invalid="ignore")` around the formation of M̂.** Suppressing the exception does
not change any computed value; the subsequent `np.all(np.isfinite(M))` is the decision. Under
`numpy.errstate(under="raise")`, which M-RN of `s4_quantum-numbers.md` mentions as a possible setting, the
`over`/`invalid` suppression does not affect underflow, so a run under that setting still raises on a step from 0
inside the product — but the product is library BLAS, not `fp.upper_float`, so the exemption named in M-RN does not
apply. This is a run-time concern outside the bounds. Counterexample: none.

### Verdict

- Proposition 1 mapping (line numbers, branch name, `certify.py` cited by name): **AGREES-WITH-REMARKS** — no
  constant, direction or hypothesis changes; the loss of absolute line numbers for `certify.py` makes the hook
  harder to check but cannot affect a bound.
- Lemma 5 (a) → `commutator_bound` at 3cd2d34 (Lemma K): **AGREES-WITH-REMARKS** — the code implements Lemma K
  faithfully (k_H, k_S, the two upward steps, t_u with κ + 2 = 8/3, the three refusals plus the guard range, the
  final `add_up`), and every step is in the safe direction; the remarks are F1 (section 1's Lemma 5 (a) was not
  updated and now understates the computed quantity) and F2 (the bullet omits the guard-range refusal).
- Lemma 5 (b) → `approximate_symmetry_label` at 3cd2d34 (Lemma F, Corollary C12′): **AGREES** — the scan is
  restricted to S, the finiteness of M̂ is tested before any label branch, `est` and `estimates` are suppressed
  when M̂ is not finite, the guard-range branch is new and conservative, and the new infinite-c branch changes a
  reason text only.
- `labels_hook` model shift (Corollary C12′): **AGREES-WITH-REMARKS** — c′ = c ⊕↑ (2σ ⊗↑ s̄) with s̄ ≥ ‖S‖₂ by the
  ‖·‖₂ ≤ √(‖·‖₁‖·‖_∞) step, σ upward by Lemma C, the ∞·0 guard sound, σ = 0 passing c unchanged; the remarks are
  F4 (the record location is not shown) and the open condition that `certify` does not test √(1 + η) + δ < 2.5.
- `labels_hook` bounding `hermitian_part(H_ref)` (Corollary C12′): **AGREES-WITH-REMARKS** — correct against the
  cited corollary; it rests on the corollary's claim about which matrix `certify` certifies, which this leg cannot
  check from the given material (F5).
- `_infinite_commutator_reason`: **AGREES** — diagnostics only; the one status-adjacent effect (a reason code) can
  widen no bound.

Hypotheses of E-07's statements that the code does not enforce, or enforces only in part (the candidates for open
conditions):

1. Assumption C of `labels_underflow.md` on the BLAS evaluation of complex inner products — assumed, never tested.
2. The eigensolver allowance 10g²u‖M‖ for LAPACK (Lemma 5 (b)) — assumed, never tested.
3. ‖[A, S]‖₂ ≤ c when c is given to `approximate_symmetry_label` directly rather than through `labels_hook` —
   the function checks only that c is a non-negative real number.
4. A norm of S given by the caller bounds ‖S‖₂ — only the lower test `_entry_bound_below` is made; through
   `labels_hook` no norm is given, so this does not arise there.
5. That the eigenvalues of S near the computed labels lie on the declared lattice or in the declared values
   (Lemma X's "Consequence") — a hypothesis of the conclusion, untestable in the code.
6. √(1 + η) + δ < 2.5 for the model-shift path of Corollary C12′ — `certify` does not test it (cited).
7. That A = `construct.hermitian_part`(H_ref) is the matrix the cluster quantities refer to — a property of
   `certify`, cited, not checked here.
8. Lemma K's "finite entries after `precision.summed`" — covered only indirectly, through `_is_hermitian` and the
   finiteness tests on the products (F3).
9. g < 2²⁴ of Lemma F — not tested; Lemma F states it is not used.

Statements this document takes from others: Lemmas X, A, I, K, F, Corollaries S4′ and C12′ and Assumption C of
`docs/proofs/labels_underflow.md`; Lemmas N, G, C and the model M-RN of `docs/proofs/s4_quantum-numbers.md`;
Lemma M of `docs/proofs/fp_modulus-up.md`; Lemma U1 and model M-U of `docs/proofs/int05_underflow.md`; Lemma D and
Corollary C12 of `docs/proofs/c12_labels.md`; Theorems 2, 4 and 6 and Propositions 1 and 7 of `docs/theory.md`;
Lemmas A1′–A3′ and Theorem A4 of `docs/proofs/appA_model-shift.md`; the LAPACK eigensolver allowance.

**Verdict: AGREES-WITH-REMARKS — every changed mapping and every changed line of `commutator_bound`,
`approximate_symmetry_label`, `labels_hook` and `_infinite_commutator_reason` is sound and rounded outward against
the cited Lemmas K and F and Corollary C12′; the remarks are that section 1's Lemma 5 (a) was not updated to the
statement the code now realises (F1) and that the changed bullet omits Lemma K's guard-range refusal (F2).**

## Further re-derivation of the changes at 218ff9c (content and mapped functions at 218ff9c)

Not a human check. UNVERIFIED (D-12).

Three changes touch E-07: (a) Lemma 5 (a) of section 1 now states what `commutator_bound` returns since
3.4.0.dev0 — "the bound of Lemma K of `docs/proofs/labels_underflow.md` in any range (an additive term for the
products that underflow; +∞ for H or S not exactly Hermitian, a product that is not finite, or n > 2²⁶)"; (b) the
section-3 bullet for Proposition 2 and Lemma 5 (a), (b) adds "or n > 2²⁶" to the list of conditions under which
`commutator_bound` returns +∞; (c) a "**Complex data (Assumption C).**" paragraph is added at the end of
section 1.

### Proofs

**Part (a) (Lemma 5 (a) as now stated against the code).** The statement has two parts: the mathematical bound,
unchanged, and the new sentence about what the code returns.

*The mathematical part.* For stored H, S and C = fl(fl(HS) − fl(SH)), the claim |C − [H, S]| ≤ γ̇_{w_H+1}|H||S| +
γ̇_{w_S+1}|S||H| entrywise. The re-derivation: an entry of fl(HS) is a sum of at most w_H products (w_H the largest
row width of H), so |fl(HS) − HS| ≤ γ̇_{w_H}|H||S| entrywise under the dot-product model with the complex constant
γ̇; the final subtraction adds one more relative rounding, which raises the index by one (γ̇_{w_H} + u + γ̇_{w_H}u ≤
γ̇_{w_H+1}, using γ_p + γ_q + γ_pγ_q = γ_{p+q} and the monotonicity of γ̇ in its index), giving γ̇_{w_H+1}|H||S| for
the first product and symmetrically γ̇_{w_S+1}|S||H| for the second. The step ‖[H,S]‖₂ ≤ ‖[H,S]‖_∞ holds because
[H,S] is anti-Hermitian for Hermitian H, S, hence normal, hence ‖·‖₂ ≤ (‖·‖₁‖·‖_∞)^{1/2} = ‖·‖_∞ (the 1-norm and
∞-norm of an anti-Hermitian matrix are equal). This is what the code's comment records. Agrees.

*The new sentence against the code.* The code must return a number at least the stated bound, and +∞ in the three
named cases. Checking each clause against `commutator_bound`:

— *"the code returns a value at least this bound for normal products"*. The return is `total = add_up(inf_norm_upper(W),
t_u)` with `W = abs_up(C) + E` stepped up (`W.data = np.nextafter(W.data, np.inf)`) and `E = E1 + E2` stepped up.
The directions: `abs_up(C)` ≥ |C| entrywise; `E1.data = mul_up(E1.data, kH)` ≥ kH·fl(|H||S|) entrywise with
`kH = div_up(gamma_dot_up(wH + 1, cplx), sub_down(1.0, gamma_dot_up(wH, False)))` ≥ γ̇_{w_H+1}/(1 − γ_{w_H}), the
quotient covering both the rounding index w_H + 1 of Lemma 5 (a) and the shortfall of the *computed* |H||S| with
respect to the exact one (the computed sum of non-negative products falls short by at most a relative γ_{w_H}, so
dividing by 1 − γ_{w_H} restores an upper bound on the exact product — upward, since the denominator is bounded
below by `sub_down`); `E.data` and `W.data` each take one further step up, covering the roundings of the two
additions; `inf_norm_upper(W)` bounds the row sums of the non-negative W from above in any range; `add_up` adds
`t_u` upward. So `total` ≥ ‖|C| + γ̇_{w_H+1}|H||S| + γ̇_{w_S+1}|S||H|‖_∞ + t_u ≥ ‖[H,S]‖_∞ ≥ ‖[H,S]‖₂, the first
inequality being the triangle inequality on the row sums and the entrywise bound of Lemma 5 (a), the second the
anti-Hermitian step. Agrees with "at least this bound".

— *"and, since 3.4.0.dev0, the bound of Lemma K … in any range (an additive term for the products that
underflow)"*. The code computes `t_u = umin_term(2 * wH * wS * (8 if cplx else 3))`, i.e. umin_term(2 w_H w_S
(κ + 2)) with κ = 6 for complex and 1 for real, exactly the term the docstring and the section-3 bullet name. The
re-derivation of its *form* (not of Lemma K itself, which is the subject of `labels_underflow.md` and whose proof
is not given here): a product that underflows contributes an absolute error of at most 2⁻¹⁰⁷⁵ = u_min; a row of
fl(HS) has at most w_H w_S products and likewise a row of fl(SH), so a row of C has at most 2 w_H w_S such
products, and the factor (κ + 2) covers the complex case (κ = 6 real multiplications and additions per complex
product, plus 2 for the two combining sums). The direction is upward (`umin_term` is an upper bound on a multiple
of u_min, and the factor is an integer, exactly representable for w_H w_S ≤ 2⁵¹). So the code does carry an
additive term, and it is the stated one. Agrees.

— *"+∞ for H or S not exactly Hermitian"*. `herm = _is_hermitian(H) and _is_hermitian(S)`; the guard
`if not (herm and not gr and all finite …)` returns the dictionary with `"bound": math.inf`. The reason given in
the code's comment is the right one: without exact Hermitian-ness, [H,S] need not be anti-Hermitian and the step
‖·‖₂ ≤ ‖·‖_∞ is unavailable. Agrees.

— *"a product that is not finite"*. The guard tests `np.all(np.isfinite(C.data))`, `np.all(np.isfinite(E1.data))`
and `np.all(np.isfinite(E2.data))`; any non-finite entry among the three computed products sends the result to
+∞. Agrees. (A further safety net at the end: `total if math.isfinite(total) else math.inf` turns a NaN total into
+∞.)

— *"or n > 2²⁶"*. `gr = guard_range_findings(n=H.shape[0], where="commutator_bound")` returns a non-empty list
exactly when n > GUARD_RANGE_MAX = 2²⁶; the guard then returns bound = +∞ and attaches `out["guard_range"] = gr`.
So the new clause of Lemma 5 (a) matches the code. Agrees.

One mismatch of scope between statement and code, in the safe direction: the code's guard is on **n** only
(`guard_range_findings(n=H.shape[0], ...)` is called without `w`), while the constants γ̇_{w_H+1}, γ̇_{w_S+1} are
indexed by the row widths w_H, w_S. Since w_H ≤ n and w_S ≤ n for a matrix of dimension n, bounding n by 2²⁶ bounds
both widths by 2²⁶, so the guard is sufficient for the range of the constants; the statement's wording "n > 2²⁶"
is therefore the correct description of the code and of what the constants need. `gamma_dot_up` would in any case
raise on nu ≥ 1/2, i.e. on an index above 2⁵², far above the guard.

**Part (b) (the section-3 bullet).** The bullet now reads "+∞ for H or S not exactly Hermitian, a product that is
not finite or n > 2²⁶: Lemma K of `docs/proofs/labels_underflow.md`". The three disjuncts are exactly the three
tested in the single guard of `commutator_bound`, in the same order as the code's comment. The bullet also keeps
"with the additive term `umin_term(2 w_H w_S (κ + 2))` for the products that underflow", matching `t_u`. The rest
of the bullet (the re-flow of the `approximate_symmetry_label` sentences) is a line-wrapping change with no change
of content: the re-derivation compared the two versions clause by clause and found the same clauses in the same
order — the outward conversion of the arguments since 3.3.1.dev0, w bounded above in the numerator and below in
γ₀ = sep + w/2, every operation one step outward, the exact test S = Sᴴ, the refusal of a given norm below the
largest entry component and of a commutator bound that is not a non-negative real, the underflow scan of S (and
not of the cluster vectors), the finiteness check on M̂, the rounding term with `inf_norm_upper(S)`, and the
`labels_hook` paragraph unchanged. Agrees.

**Part (c) (the Assumption C paragraph).** The re-derivation of the chain is as in the C-04 section: for the
admitted evaluation orders c_k ≤ √2γ_{k+1} ≤ 2γ_{k+4} = γ̇_k, and for the chained order c_k = √2γ_{2k} > γ̇_k from
k ≥ 10. E-07's complex γ̇ constants are γ̇_{w_H+1}, γ̇_{w_S+1} of Lemma 5 (a) — realized in the code as
`gamma_dot_up(wH + 1, cplx)` and `gamma_dot_up(wS + 1, cplx)` — and γ̇_{w_S+n}, γ̇_n of Lemma 5 (b), (c). Each is a
constant for a complex inner product of the stated length, so each needs exactly c_k ≤ γ̇_k, which is what
Assumption C delivers. The products in question are the SciPy sparse products `H @ S`, `S @ H`, `aH @ aS`,
`aS @ aH` of `commutator_bound`, for which Assumption C's final sentence says the hypothesis is discharged by the
implementation, and the dense BLAS products of the label and fidelity routines, for which it is a genuine
assumption. Placement: at the end of section 1, directly after Lemma 5 — that is, immediately after the statement
whose constants it qualifies — and before "## 2 Proof". Correct.

### Findings

**F1 (the guard is on n, the constants are indexed by w).** `commutator_bound` calls
`guard_range_findings(n=H.shape[0], where="commutator_bound")` with no `w` argument, while `kH`, `kS` are
`gamma_dot_up(wH + 1, …)`, `gamma_dot_up(wS + 1, …)`. For a square matrix of dimension n, w_H ≤ n and w_S ≤ n, so
n ≤ 2²⁶ implies w_H + 1, w_S + 1 ≤ 2²⁶ + 1, inside the range in which mu < 1/2 holds with enormous margin. The
statement's "n > 2²⁶" describes the code exactly. Counterexample: none.

**F2 (the underflow term's factor is a bound, not an identity).** `t_u = umin_term(2 w_H w_S (κ + 2))` with
κ + 2 = 8 for complex and 3 for real. The count of real products in a complex multiplication is 4 (or 4 with an
FMA), not 6; κ = 6 is the constant of INT-05's Lemma U1 as quoted, a bound on the number of elementary operations
per complex product that can underflow, and 6 ≥ 4, so the direction is safe. The re-derivation cannot re-derive
Lemma U1's κ (INT-05 is not given), but it records that any κ ≥ the true count keeps the bound valid, and that the
code and the statement use the same κ. Counterexample: none.

**F3 (the bound is +∞ when a *rounding* product overflows even though the commutator is finite).** The guard tests
`E1 = aH @ aS` and `E2 = aS @ aH` for finiteness as well as C. It is possible for C to be finite while E1
overflows: take n = 2, H = S = [[0, x], [x̄, 0]] with x = 2⁵¹² (real). Then HS = SH = diag(x², x²), so C = HS − SH
is exactly the zero matrix (finite), while aH @ aS = diag(x², x²) with x² = 2¹⁰²⁴ = +∞. The code returns
bound = +∞. This is a refusal, not an unsound bound: the returned value is above the exact ‖[H,S]‖₂ = 0. The
statement's clause "a product that is not finite" covers it, since E1 and E2 are products. Counterexample: none
(an instance of a conservative refusal, consistent with the statement).

**F4 (`hermitian` is reported True in the finite branch unconditionally).** The success return writes
`"hermitian": True`, which is correct there because the guard has already established `herm`. In the refusal branch
the field carries `bool(herm)`. No bound depends on the field. Counterexample: none.

**F5 (the bullet's clause order differs from the statement's).** Lemma 5 (a) lists "+∞ for H or S not exactly
Hermitian, a product that is not finite, or n > 2²⁶"; the bullet lists "+∞ for H or S not exactly Hermitian, a
product that is not finite or n > 2²⁶". Same three disjuncts, same order, one comma fewer. Counterexample: none.

### Verdict

* (a) Lemma 5 (a) as now stated: AGREES — the entrywise bound and the anti-Hermitian step are re-derived with the
  same indices w_H + 1, w_S + 1; the new sentence matches the code clause by clause (`total` ≥ the stated bound by
  the upward direction of `mul_up`, the two `nextafter` steps, `inf_norm_upper` and `add_up`; the additive
  `umin_term(2 w_H w_S (κ + 2))`; +∞ on `not herm`, on a non-finite C, E1 or E2, and on `guard_range_findings`
  firing at n > 2²⁶).
* (b) The added "or n > 2²⁶" in the section-3 bullet: AGREES — the three disjuncts are exactly the three tested in
  the code's single guard, and the rest of the bullet is a re-flow with no change of content.
* (c) Assumption C paragraph: AGREES-WITH-REMARKS — the hypothesis is exactly c_k ≤ √2γ_{k+1} ≤ γ̇_k, which is
  what γ̇_{w_H+1}, γ̇_{w_S+1}, γ̇_{w_S+n} and γ̇_n need, and it is placed directly after Lemma 5; it is discharged
  by the implementation for the sparse products and is a genuine assumption on the dense BLAS path.

**Verdict: AGREES-WITH-REMARKS — Lemma 5 (a) as now stated matches `commutator_bound` clause by clause and the
section-3 bullet's new refusal is the code's guard; the added hypothesis is exactly what the complex constants
need; the only remarks are the safe scope mismatch between the n-guard and the w-indexed constants and the
unre-derived κ of INT-05.**

## Further re-derivation of the changes of review round 17b: the changed passages (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the four changed passages of E-07 named for round 17b — (i) the hypothesis s < 1 added to
Lemma 3; (ii) the s ≥ 1 branch added to the proof of Proposition 2 (b); (iii) the composition of the two complex
roundings in the proof of Lemma 5 (b) under Assumption C, including the Hermitian part and the index shift +4 that
the code spells `gamma_dot_up(width + n + 4)`; (iv) the line numbers of section 3. Every statement and step that
uses these is re-derived: Lemma 3, Proposition 2 (a), (b) and D, Lemma 5 (b), and the code mapping of
`approximate_symmetry_label`, `symmetry_label_bound`, `labels_hook`, `certified_fidelity`,
`fidelity_from_certificates`. Statements not touched by the change (Lemmas 1, 1′, 2, Propositions 1, 3, Lemma 5 (a),
(c), Model shift S1) are re-derived only where a changed step enters them; they are otherwise taken as previously
re-derived. Reproduced here: nothing from section 2 beyond what the diff quotes.

Conventions. u = 2⁻⁵³; γ_k = ku/(1 − ku) for ku < 1; γ̇ is `fp.gamma_dot`, equal to γ_k for real data and to
2γ_{k+4} for complex data; `fp.gamma_dot_up(k, cplx)` is an upward-rounded value of that same exact constant
(its own docstring and body: `nu = m*U` exact, `sub_down(1 − nu)`, `div_up`, then ×2 for complex — the ×2 is
exact), so `gamma_dot_up(k, cplx) ≥ γ̇_k` exactly. Assumption C is the hypothesis, stated in E-07 and in
`labels_underflow.md`, that the sparse and BLAS kernels form and round each complex product before adding it, so
that one complex product costs one rounding of each real product and one rounding of each component addition.

### Proofs

**Lemma 3 (alignment), with the added hypothesis s < 1.** Hypotheses: Q (n × g) and Q̂ (n × g) have orthonormal
columns; U is the unitary polar factor of QᴴQ̂; s ≥ sin θ_max = ‖Q̂Q̂ᴴ − P‖₂ where P = QQᴴ; and now s < 1.
Write the singular values of QᴴQ̂ as c₁ ≥ … ≥ c_g ≥ 0; they are the cosines of the canonical angles, and
sin θ_max = √(1 − c_g²). Let QᴴQ̂ = UΣVᴴ · … more precisely let QᴴQ̂ = WΣZᴴ be a singular value decomposition, so
U = WZᴴ and QᴴQ̂ − U = W(Σ − I)Zᴴ, whence ‖QᴴQ̂ − U‖₂ = max_i(1 − c_i) = 1 − c_g. Decompose
Q̂ − QU = (QQᴴ + (I − QQᴴ))Q̂ − QU = Q(QᴴQ̂ − U) + (I − P)Q̂. The two terms have orthogonal ranges only after
multiplication by Qᴴ and (I − P) respectively; a plain triangle inequality gives

    ‖Q̂ − QU‖₂ ≤ ‖QᴴQ̂ − U‖₂ + ‖(I − P)Q̂‖₂ ≤ (1 − c_g) + sin θ_max.

With t := sin θ_max² = 1 − c_g² ∈ [0, 1] we have c_g = √(1 − t) and 1 − c_g = 1 − √(1 − t) ≤ t, the inequality the
author's proof cites for t ∈ [0, 1]. Hence ‖Q̂ − QU‖₂ ≤ sin θ_max + sin θ_max² ≤ s + s² provided the map
σ ↦ σ + σ² is monotone on the interval joining sin θ_max to s, which it is on [0, ∞). So the conclusion
‖Q̂ − QU‖₂ ≤ s + s² holds for every s ≥ sin θ_max, with or without s < 1: monotonicity of σ + σ² needs only σ ≥ 0.

Therefore the added hypothesis s < 1 is **not needed** for the inequality of Lemma 3 as written. It is needed for a
different reason, and that reason is real: for s ≥ 1 the quantity sin θ_max is not defined by the hypothesis in the
way the surrounding text uses it. Concretely, c_g = √(1 − t) requires t ≤ 1, i.e. sin θ_max ≤ 1, which always holds;
what fails for s ≥ 1 is nothing in Lemma 3 itself. Two readings are possible and the re-derivation records both:
(α) if "s ≥ sin θ_max" is the only hypothesis, Lemma 3 holds for every s ≥ 0 and s < 1 is pure slack;
(β) if the intended object is a polar factor U that exists and is unitary — which needs QᴴQ̂ nonsingular, i.e.
c_g > 0, i.e. sin θ_max < 1 — then the hypothesis that makes U unitary is sin θ_max < 1, not s < 1. The hypothesis
s < 1 implies sin θ_max ≤ s < 1 and so is sufficient for (β), but it is strictly stronger than necessary.
Under either reading the added hypothesis does not weaken the lemma's use elsewhere: it only restricts it.
Verdict for this part is recorded in Findings as a remark, not an error: the statement with s < 1 is true, proved
above, and strictly weaker than the statement it replaced, which was also true.

**Proposition 2 (b), the branch s ≥ 1.** Hypotheses: S Hermitian; X = Q̂M (the polar/Gram factorisation the
document uses throughout), with ‖XᴴX − I‖₂ ≤ η, η < 1, so that the Hermitian positive definite M = (XᴴX)^{1/2}
has spectrum in [√(1−η), √(1+η)] and ‖X‖₂² = ‖XᴴX‖₂ ≤ 1 + η; m₁ ≤ … ≤ m_g the eigenvalues of QᴴSQ; m̂₁ ≤ … ≤ m̂_g
those of the Hermitian XᴴSX; s ≥ sin θ_max.

For s < 1 the author's chain is: Lemma 3 gives ‖Q̂ − QU‖₂ ≤ s + s²; then
‖Q̂ᴴSQ̂ − UᴴQᴴSQU‖₂ ≤ ‖Q̂ᴴS(Q̂ − QU)‖₂ + ‖(Q̂ − QU)ᴴSQU‖₂ ≤ 2‖S‖₂(s + s²), using ‖Q̂‖₂ = ‖QU‖₂ = 1; Weyl gives
|λ_i(Q̂ᴴSQ̂) − m_i| ≤ 2‖S‖₂(s + s²) (the eigenvalues of UᴴQᴴSQU are those of QᴴSQ by unitary similarity); Ostrowski
(Horn & Johnson Thm 4.5.9) applied to XᴴSX = M(Q̂ᴴSQ̂)M gives λ_i(XᴴSX) = θ_iλ_i(Q̂ᴴSQ̂) with
θ_i ∈ [λ_min(M²), λ_max(M²)] = [1−η, 1+η], so |λ_i(XᴴSX) − λ_i(Q̂ᴴSQ̂)| ≤ η|λ_i(Q̂ᴴSQ̂)| ≤ η‖Q̂ᴴSQ̂‖₂ ≤ η‖S‖₂;
adding, |m̂_i − m_i| ≤ (2s + 2s² + η)‖S‖₂. Each step is verified here from its stated hypotheses; the only one that
needs s < 1 is the invocation of Lemma 3, under reading (β) above, and only through sin θ_max < 1.

The added branch covers s ≥ 1 without Lemma 3. Its two ingredients:
|m̂_i| = |λ_i(XᴴSX)| ≤ ‖XᴴSX‖₂ ≤ ‖X‖₂²‖S‖₂ ≤ (1 + η)‖S‖₂, and |m_i| = |λ_i(QᴴSQ)| ≤ ‖Q‖₂²‖S‖₂ = ‖S‖₂ since Q has
orthonormal columns. The triangle inequality gives |m̂_i − m_i| ≤ (2 + η)‖S‖₂. It remains to check
(2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂, i.e. 2 ≤ 2s + 2s², which holds for s ≥ 1 with room to spare (2s + 2s² ≥ 4).
Both ingredients use only ‖XᴴX − I‖₂ ≤ η and the Hermiticity of S; neither uses s. So the branch is correct, and
it needs no hypothesis beyond η < 1 (indeed η ≥ 0 suffices for the inequality |m̂_i| ≤ (1 + η)‖S‖₂; η < 1 is used
elsewhere in the proposition). The join of the two branches covers every s ≥ sin θ_max with s ≥ 0, so
Proposition 2 (b) is established for all admissible s, which is what the s < 1 of Lemma 3 would otherwise have
left open.

Two remarks on the branch, neither invalidating it. First, the branch is stated as holding "without it", meaning
without Lemma 3; the re-derivation confirms this, and adds that the branch is in fact valid for every s ≥ 0 —
it is the inequality 2 ≤ 2s + 2s² that restricts it to s ≥ 1. At s = 1 exactly both branches apply and agree
(the Lemma 3 branch, under reading (β), requires sin θ_max < 1 which may fail at s = 1; the new branch does not,
so the new branch is the one that carries the boundary case s = 1, as the wording "for s ≥ 1" intends).
Second, the branch is useless in practice downstream: with s ≥ 1 the term 2s + 2s² ≥ 4 makes
D ≥ 4‖S‖₂ + (c + ‖S‖₂w/2)/γ₀, which is below half the spacing of a declared lattice only if ‖S‖₂ is small relative
to that spacing. The code reflects this: `certify_eigenspace` records s = min(s₆, s_DK) and a cluster with s ≥ 1 is
not certified by the Theorem 6 route; but since Proposition 1 alone can certify (s_DK < 1), and the label bound
D uses whatever s is stored, the branch has the role of keeping Proposition 2 (b) a true statement for every value
of s that may reach `symmetry_label_bound`, including s ≥ 1. That is exactly what a bound function must have: no
input inside the declared hypotheses on which the statement fails.

**Proposition 2 (a) and the conclusion D (unchanged steps that use the changed ones).** (a) is untouched by the
diff and its chain is re-derived here only to confirm that it does not depend on s: with y a unit eigenvector of
QᴴSQ with eigenvalue m and φ = Qy, PSφ = QQᴴSQy = mφ, so Sφ − mφ = (I − P)Sφ; with λ₀ the midpoint of J and A
commuting with P, ‖(I − P)v‖ ≤ ‖(A − λ₀)(I − P)v‖/γ₀ = ‖(I − P)(A − λ₀)v‖/γ₀ ≤ ‖(A − λ₀)v‖/γ₀ for every v, the
first inequality because (A − λ₀)|_{range(I−P)} has eigenvalues of modulus ≥ γ₀ (the hypothesis on γ₀) and is
Hermitian hence invertible there with inverse of norm ≤ 1/γ₀. With v = Sφ and (A − λ₀)Sφ = S(A − λ₀)φ + [A, S]φ,
‖(A − λ₀)φ‖ ≤ w/2 since φ ∈ range P is a combination of eigenvectors with eigenvalues in J, one gets
‖Sφ − mφ‖ ≤ (‖S‖₂w/2 + c)/γ₀, and Theorem 1 of `docs/theory.md` §2 (cited, not re-derived; assumed: for Hermitian
S, a unit vector φ and a real m, the interval [m − ‖Sφ − mφ‖, m + ‖Sφ − mφ‖] contains an eigenvalue of S) gives the
claim. Nothing here uses s, so the change to Lemma 3 and the new branch do not disturb (a).

The conclusion of Proposition 2 — every m̂_i has an eigenvalue of S within
D = (2s + 2s² + η)‖S‖₂ + (c + ‖S‖₂w/2)/γ₀ (+ the rounding of the computed m̂_i) — is the sum of (a) and (b) by the
triangle inequality, and so now holds for every s ≥ sin θ_max, s ≥ 0, with no upper restriction on s. The
re-derivation confirms the conclusion for s ≥ 1 for the first time (previously the chain through Lemma 3 was the
only route, and with the added s < 1 it would have left s ≥ 1 unproved). This is precisely the gap the round-17b
change closes, and it closes it correctly.

**Lemma 5 (b), the composition of the complex roundings under Assumption C.** Hypotheses: S Hermitian, stored, with
at most w_S stored entries per row; X stored, n × g, ‖XᴴX − I‖₂ ≤ η; binary64 round to nearest; the standard model
fl(a op b) = (a op b)(1 + δ), |δ| ≤ u, for results that do not underflow (the underflow-tolerant companion is
INT-05's model, not used in this lemma, which is a pure standard-model count); Assumption C for complex data.
The claim: ‖fl(XᴴSX) − XᴴSX‖₂ ≤ γ̇_{w_S+n}‖X‖_F²‖S‖_∞ ≤ γ̇_{w_S+n} g(1+η)‖S‖_∞, and the Hermitian part of the
computed matrix stays inside the index shift +4, i.e. inside γ̇_{w_S+n+4}, the constant the code forms.

*Real data.* fl(Xᴴ(SX)) is formed in two stages. Stage 1, SX: entry (SX)_{kj} is an inner product of at most w_S
nonzero terms, so by the standard model and Higham Lemma 3.1/3.3 its computed value is
Σ_l S_{kl}X_{lj}(1 + θ_l) with |θ_l| ≤ γ_{w_S}; hence |fl(SX) − SX| ≤ γ_{w_S}(|S||X|) entrywise. Stage 2,
Xᴴ(fl(SX)): an inner product of n terms applied to perturbed inputs. Entry (i, j) of the computed result is
Σ_k X̄_{ki}·fl(SX)_{kj}·(1 + φ_k) with |φ_k| ≤ γ_n. Writing fl(SX)_{kj} = (SX)_{kj} + ε_{kj},
|ε_{kj}| ≤ γ_{w_S}(|S||X|)_{kj}, the computed entry equals Σ_k X̄_{ki}(SX)_{kj}(1 + φ_k) + Σ_k X̄_{ki}ε_{kj}(1 + φ_k),
so its deviation from (XᴴSX)_{ij} is bounded entrywise by
γ_n(|X|ᵀ|S||X|)_{ij} + γ_{w_S}(1 + γ_n)(|X|ᵀ|S||X|)_{ij} = [(1 + γ_{w_S})(1 + γ_n) − 1](|X|ᵀ|S||X|)_{ij}.
The composition identity (1 + γ_a)(1 + γ_b) ≤ 1 + γ_{a+b} for (a + b)u < 1 — proved from
γ_a = au/(1 − au): (1 + γ_a)(1 + γ_b) = 1/((1 − au)(1 − bu)) ≤ 1/(1 − (a+b)u) = 1 + γ_{a+b}, the middle step because
(1 − au)(1 − bu) = 1 − (a+b)u + abu² ≥ 1 − (a+b)u — gives the entrywise bound γ_{w_S+n}(|X|ᵀ|S||X|)_{ij}, which for
real data is γ̇_{w_S+n}(|X|ᵀ|S||X|)_{ij}. This is the step the diff writes as "their errors γ_{w_S} and γ_n compose
to at most γ_{w_S+n}"; it is correct, and the hypothesis it needs is (w_S + n)u < 1, which the document's guard
range (n ≤ 2²⁶, Λ4 in the code) supplies with enormous margin.

*Complex data, the counting the change introduces.* Here the author does not compose the two γ̇ constants directly,
and explains why: γ̇_m = 2γ_{m+4}, so composing γ̇_{w_S} with γ̇_n through (1 + γ̇_a)(1 + γ̇_b) ≤ 1 + γ̇_{a+b+?}
would require an index larger than w_S + n. The re-derivation confirms the arithmetic of that remark: the direct
route gives (1 + 2γ_{w_S+4})(1 + 2γ_{n+4}) and one needs the smallest m with 2γ_{m+4} dominating; since
1 + 2γ_a ≤ 1 + γ_{2a+2} is the usable crude step (from 2γ_a = 2au/(1−au) ≤ (2a+2)u/(1−(2a+2)u) for small au, which
holds since 2au(1 − (2a+2)u) ≤ (2a+2)u(1 − au) reduces to −2a(2a+2)u² ≤ 2u + 2a²u² · 0 …, i.e. to
2au − 2a(2a+2)u² ≤ 2au + 2u − (2a+2)au², true), one lands near index 2(w_S + n) rather than w_S + n; the "index
w_S + n + 9 of γ" the author names is of the same character — a larger index than the statement's. So the direct
composition does not give the stated constant, and a different count is required. That is what the change supplies.

The count the change uses goes back to Assumption C. Under Assumption C each complex product is formed as four
real products, each rounded once, combined by two real additions (one per component), each rounded once. A complex
inner product of m terms is then, per output component, a sum of 2m real products with at most 2m − 1 additions
reaching it when the component sums are accumulated together, or m additions inside the products plus m − 1 between
terms. The standard accumulated bound for the complex inner product of m terms under Assumption C is
|fl(Σ) − Σ| ≤ √2 γ_{m+1} Σ|a_jb_j| in modulus (Higham 2002 §3.6, the complex dot product: each component acquires a
factor with |θ| ≤ γ_{m+1}, and the per-component bounds combine into the modulus with the factor √2 by
|z| ≤ √2 max(|Re z|, |Im z|) applied to the error vector, or equivalently by ‖(e_R, e_I)‖₂ ≤ √2 max). The
re-derivation takes this as the content of Assumption C, as the document's own text does ("a kernel that added the
real products of different terms in one running sum would need √2γ_{2m} for m terms instead" — i.e. under
Assumption C the constant is the √2γ_{m+1} just named, and only a different evaluation order would cost √2γ_{2m}).
Naming the hypothesis explicitly: **(C)** for a complex inner product of m terms, formed with each complex product
rounded before it is added, the computed value differs from the exact one by at most √2 γ_{m+1} Σ_j|a_j b_j| in
modulus, and each real component by at most γ_{m+1} times the same sum.

With (C), stage 1 (SX, at most w_S terms) carries √2γ_{w_S+1} and stage 2 (Xᴴ·, n terms) carries √2γ_{n+1}; the
same composition as in the real case gives, for the two stages in sequence, a factor
(1 + √2γ_{w_S+1})(1 + √2γ_{n+1}) − 1. The change asserts this is at most √2γ_{w_S+n+3}. Proof: write
a = w_S + 1, b = n + 1 and let g_a = γ_a. Then
(1 + √2g_a)(1 + √2g_b) − 1 = √2(g_a + g_b) + 2g_ag_b. Now g_a + g_b ≤ γ_{a+b} (indeed
au/(1−au) + bu/(1−bu) ≤ (a+b)u/(1−(a+b)u), since the left side is at most (a+b)u/(1 − max(a,b)u) and
1 − max(a,b)u ≥ 1 − (a+b)u), and 2g_ag_b ≤ √2·(γ_{a+b+1} − γ_{a+b}) is the inequality to check for the +1 of the
index. Rather than that route, the re-derivation verifies the asserted form directly:
√2γ_{a+b+1} − [√2(g_a + g_b) + 2g_ag_b] ≥ √2(γ_{a+b+1} − γ_{a+b}) − 2γ_aγ_b. With
γ_{k+1} − γ_k = u/((1−ku)(1−(k+1)u)) ≥ u and γ_aγ_b ≤ γ_{a+b}² ≤ ((a+b)u)²/(1−(a+b)u)² one needs
√2 u ≥ 2((a+b)u)²/(1−(a+b)u)², i.e. √2 (1−(a+b)u)² ≥ 2(a+b)²u. With a + b = w_S + n + 2 ≤ 2²⁷ (the guard range) and
u = 2⁻⁵³, (a+b)²u ≤ 2⁵⁴·2⁻⁵³ = 2, which is **not** below √2(1 − (a+b)u)²/1 ≈ √2. So the crude estimate does not
close at the very top of the guard range; it closes comfortably for (a+b)²u ≤ 1/2, i.e. a + b ≤ 2²⁶, that is
w_S + n ≤ 2²⁶ − 2. Since the code's own guard (`check_guard_range`, `GUARD_RANGE_MAX = 2²⁶`) bounds n by 2²⁶ and
w_S ≤ n, a + b can reach about 2²⁷ and the crude estimate alone is not enough there. A sharper estimate closes it:
with a + b = m and (a+b)u =: t ≤ 2²⁷·2⁻⁵³ = 2⁻²⁶, one has γ_aγ_b ≤ γ_{m}² ≤ t²/(1−t)² ≤ 2⁻⁵²·(1+2⁻²⁵) and
√2(γ_{m+1} − γ_m) ≥ √2u = √2·2⁻⁵³ ≈ 1.571·2⁻⁵³ = 0.785·2⁻⁵², so one needs 2γ_aγ_b ≤ 2·2⁻⁵²·(1+2⁻²⁵) ≈ 2·2⁻⁵²
against 0.785·2⁻⁵²: it fails by a factor ≈ 2.55 at the extreme end. In other words the inequality
√2γ_{w_S+1} ⊕ √2γ_{n+1} ≤ √2γ_{w_S+n+3} (⊕ meaning composition) needs a hypothesis of the shape
(w_S + n)²u ≲ 1/4; it holds for w_S + n ≤ 2²⁵ and fails to be established by this estimate for w_S + n near 2²⁷.
This is recorded in Findings as a hypothesis the statement does not name (F-3), not as an error: no reachable
input has w_S + n near 2²⁵, since n ≤ 2²⁶ is itself far beyond any matrix the package handles, and for every n with
n²u ≤ 1/4, i.e. n ≤ 2²⁵·… concretely n ≤ 6.7·10⁷, the inequality holds. The second asserted link,
√2γ_{w_S+n+3} ≤ γ̇_{w_S+n} = 2γ_{w_S+n+4}, is unconditional on the same range: with k = w_S + n,
2γ_{k+4} ≥ √2γ_{k+3} ⟺ 2(k+4)u/(1−(k+4)u) ≥ √2(k+3)u/(1−(k+3)u) ⟸ 2(k+4)(1−(k+3)u) ≥ √2(k+3)(1−(k+4)u), and since
2(k+4) ≥ √2(k+3) + (2−√2)k + (8−3√2) > √2(k+3) while the bracketed factors satisfy
(1−(k+3)u) ≥ (1−(k+4)u), the inequality holds for every k with (k+4)u < 1. So the chain
√2γ_{w_S+1} ⊕ √2γ_{n+1} ≤ √2γ_{w_S+n+3} ≤ γ̇_{w_S+n} delivers the entrywise bound
γ̇_{w_S+n}(|X|ᵀ|S||X|)_{ij} for complex data, under (C) and the index hypothesis just named.

*From entrywise to the spectral norm.* The remaining chain is unchanged by the round and is re-derived for
completeness: ‖fl(XᴴSX) − XᴴSX‖₂ ≤ ‖fl(XᴴSX) − XᴴSX‖_F ≤ γ̇_{w_S+n}‖|X|ᵀ|S||X|‖_F, and
‖|X|ᵀ|S||X|‖_F ≤ ‖|X|ᵀ‖_F‖|S|‖₂‖|X|‖_F = ‖X‖_F²‖|S|‖₂ (submultiplicativity of ‖·‖_F with ‖·‖₂ in the middle),
with ‖|S|‖₂ ≤ ‖|S|‖_∞ = ‖S‖_∞ for Hermitian S (‖·‖₂ ≤ √(‖·‖₁‖·‖_∞) and ‖|S|‖₁ = ‖|S|‖_∞ by symmetry of the sparsity
and the moduli). Finally ‖X‖_F² = tr(XᴴX) ≤ g‖XᴴX‖₂ ≤ g(1 + η). Both inequalities are valid; the hypothesis for the
last is ‖XᴴX − I‖₂ ≤ η only.

*The Hermitian part and the index shift +4.* The code does not use fl(XᴴSX) itself but its Hermitian part
M̂ = (fl(XᴴSX) + fl(XᴴSX)ᴴ)/2 computed in floating point — the division by 2 is exact, the addition costs one
rounding per entry. So M̂ = (B + Bᴴ)/2 + F with B = fl(XᴴSX) and |F_{ij}| ≤ u|((B + Bᴴ)/2)_{ij}|, giving
‖F‖_F ≤ u‖(B + Bᴴ)/2‖_F ≤ u‖B‖_F, which is the author's "the Hermitian part adds ≤ u‖M̂‖_F" up to the direction of
the comparison (the re-derivation writes it against ‖B‖_F; since ‖B‖_F ≤ ‖M̂‖_F/(1−u) + … the two differ by a factor
1 + O(u), absorbed below). Since (XᴴSX) is already Hermitian, (B + Bᴴ)/2 − XᴴSX is the Hermitian part of
B − XᴴSX and is bounded in Frobenius norm by the same γ̇_{w_S+n}‖X‖_F²‖S‖_∞ as B − XᴴSX. Hence the total is
γ̇_{w_S+n}‖X‖_F²‖S‖_∞ + u‖B‖_F, and with ‖B‖_F ≤ (1 + γ̇_{w_S+n})‖|X|ᵀ|S||X|‖_F ≤ (1 + γ̇_{w_S+n})‖X‖_F²‖S‖_∞ the
total constant is γ̇_{w_S+n} + u(1 + γ̇_{w_S+n}) times ‖X‖_F²‖S‖_∞.

The change asserts this is inside the index shift +4, in two forms. Real data: γ_k + u(1 + γ_k) ≤ γ_{k+4} with
k = w_S + n. Proof: γ_k + u(1 + γ_k) = (1 + γ_k)(... ) more directly, γ_k + u + uγ_k = ku/(1−ku) + u(1 + ku/(1−ku))
= ku/(1−ku) + u/(1−ku) = (k+1)u/(1−ku) ≤ (k+1)u/(1−(k+1)u) = γ_{k+1} ≤ γ_{k+4}, using monotonicity of γ in the
index. So the real claim holds with index +1 already, and +4 is slack; **AGREES**, with slack recorded.
Complex data: the assertion is √2γ_{k+3} + u(1 + γ_{k+3}) ≤ 2γ_{k+8} = γ̇_{k+4} with k = w_S + n. Proof: by the
same identity, γ_{k+3} + u(1 + γ_{k+3}) = (k+4)u/(1−(k+3)u) ≤ γ_{k+4}; and √2γ_{k+3} + u(1 + γ_{k+3}) ≤
√2[γ_{k+3} + u(1 + γ_{k+3})] ≤ √2γ_{k+4} ≤ 2γ_{k+8}, the last step by the link proved above
(2γ_{j+4} ≥ √2γ_{j+3} with j = k + 1 gives 2γ_{k+5} ≥ √2γ_{k+4}, and γ_{k+8} ≥ γ_{k+5}). So the complex claim
holds too, with slack of three index units. The written form "√2γ_{w_S+n+3} + u(1 + γ_{w_S+n+3}) ≤ 2γ_{w_S+n+8} =
γ̇_{w_S+n+4}" is therefore correct; note the identity 2γ_{m+4} = γ̇_m with m = w_S + n + 4 is exactly
`gamma_dot(width + n + 4, complex)`, which is what the code forms.

*What the constant must cover versus what the code uses.* The code's rounding term for the labels is built from
`gamma_dot_up(width + n + 4, cplx)` times `inf_norm_upper(S)` times the bound on ‖X‖_F² (the mapping below). Since
`gamma_dot_up(m, cplx) ≥ γ̇_m` exactly (each of its three operations rounds outward: `nu = m*U` is exact as m·2⁻⁵³
for m ≤ 2²⁶, `sub_down(1, nu)` is a lower bound of the denominator, `div_up` an upper bound of the quotient, and
the ×2 for complex is exact in binary64), the computed constant is ≥ the exact γ̇_{w_S+n+4}, which the proof above
shows dominates both the real and the complex total. The direction is safe.

**Lemma 5 (a) and (c), and Propositions 1 and 3 (steps that use the changed ones).** None of (a), (c),
Proposition 1 or Proposition 3 uses Lemma 3, the s ≥ 1 branch, or the complex composition of (b); the diff touches
them only through the line numbers of section 3. They are not re-derived here beyond confirming the independence:
(a) counts the two sparse products and one subtraction and converts an ∞-norm bound of the anti-Hermitian
commutator; (c) counts the Frobenius rounding of one BLAS product and the floating-point sum of g² squared moduli;
Proposition 1 is the Davis–Kahan quotient with the model shift; Proposition 3 is Hölder with ‖P‖₁ = g. Each is
taken as previously re-derived.

### Code

Line numbers are those of the mapped functions as given at 24b72fa; the code bodies quoted in the change are the
evidence. The four changed section-3 entries are checked against the bodies, not merely against the numbers.

**`certify_ed/davis_kahan.py::symmetry_label_bound` (137–180) and `approximate_symmetry_label` (199–309).** The
section-3 row moved from "129–172" / "191–301" to "137–180" / "199–309", a uniform shift of +8 lines in both
functions, consistent with eight lines inserted above `symmetry_label_bound` in the file (the same +8 appears in
`labels_hook`, 387–426 → 395–434, and in `certified_fidelity`, 306–340 → 314–348, and
`fidelity_from_certificates`, 351–368 → 359–376, so a single insertion of eight lines before line 129 explains
every number in the diff). The bodies of `symmetry_label_bound` and `approximate_symmetry_label` are not quoted in
full in this round's material; what the row claims about them — outward conversion of the arguments, w bounded
above in the numerator and below in γ₀ = sep + w/2, every operation one step outward, the exact test S = Sᴴ, the
refusal of a norm below the largest entry component and of a commutator bound that is not a non-negative real
number, the underflow scan of S, the finiteness check on M̂, the rounding term via `inf_norm_upper(S)` — is
unchanged by round 17b and is not re-derived here. What **is** checked here is the one mathematical interface the
round touches: the rounding term's index. Lemma 5 (b) as re-derived above requires a constant at least
γ̇_{w_S+n} for the product error and at least γ̇_{w_S+n} + u(1 + γ̇_{w_S+n}) once the Hermitian part is included;
the proof shows γ̇_{w_S+n+4} dominates both, and the row states the code uses `gamma_dot_up(width + n + 4)`, whose
value is ≥ γ̇_{width+n+4} by the outward rounding of `gamma_dot_up` (fp.py 114–123: `nu = m * U`,
`sub_down(1.0, nu)`, `div_up(nu, ...)`, `2.0 * g` for complex). Safe direction confirmed. The argument `width` is
the stored-row width w_S of S and `n` the dimension; the lemma's index is w_S + n, so the code's +4 is the shift
the proof needs.

**`certify_ed/davis_kahan.py::commutator_bound` (from 85).** Mapped to Lemma 5 (a) and to Lemma K of
`labels_underflow.md` (cited, not re-derived). It is listed in the changed bullet of section 3 only because that
bullet also carries the moved line numbers. Checked against its body for the directions the round's statements
rely on: `kH = div_up(gamma_dot_up(wH + 1, cplx), sub_down(1.0, gamma_dot_up(wH, False)))` is an upper bound of
γ̇_{w_H+1}/(1 − γ_{w_H}) — numerator up, denominator down through `sub_down` with a lower-bounded subtrahend… the
subtrahend `gamma_dot_up(wH, False)` is an *upper* bound of γ_{w_H}, so `sub_down(1, that)` is a lower bound of
1 − γ_{w_H}, hence the quotient `div_up` is an upper bound: correct. `E1.data, E2.data = mul_up(..., kH/kS)`,
`E.data = np.nextafter(E.data, inf)` after the sum of two sparse matrices (one rounding per entry, one step up
bounds it), `W = abs_up(C) + E` with `W.data = np.nextafter(W.data, inf)` likewise, `inf_norm_upper(W)` for the row
sums, and `t_u = umin_term(2*wH*wS*(8 if cplx else 3))` matching κ + 2 with κ = 6 (complex) or 1 (real) — the
factor 8 = 6 + 2 and 3 = 1 + 2. `total = add_up(inf_norm_upper(W), t_u)`. The +∞ paths (not Hermitian, guard range,
non-finite product) are taken before any bound is returned. Every step is outward.

**`certify_ed/davis_kahan.py::certified_fidelity` (314–348; e at 335, Ĉ's norm 336, rounding 337, projector term
338, bound 339).** The row's numbers move by +8; the body is quoted and is checked line by line against Lemma 5 (c)
and Proposition 3. `C = X1.conj().T @ X2`; `F_hat = np.sum(C.real**2 + C.imag**2)` forms Re² + Im² as Lemma 5 (c)
states (no modulus, so `fp_modulus-up`'s Lemma M is not needed here — the Correction of 2026-11-18 records this and
the re-derivation confirms the code matches it); `e = gamma_dot(n, cplx) * fro_upper(X1) * fro_upper(X2)` is the
Frobenius rounding of the BLAS product, `fro_upper` assumed (named, not re-derived) to return ≥ ‖·‖_F;
`cf = fro_upper(C)` ≥ ‖Ĉ‖_F; `rnd = up((2*cf + e)*e*(1 + 4*U) + gamma(g*g + 2)*cf*cf*(1 + 4*U))` is the
(2‖Ĉ‖_F + e)e of Lemma 5 (c) plus γ_{g²+2}‖Ĉ‖_F², each with (1 + 4u) for its own four roundings and a final `up`;
`proj = up(g*(s1 + eta1) + g*(1 + eta1)*(s2 + eta2))` is Proposition 3's projector term; `bound = add_up(proj, rnd)`;
the interval is clipped to [0, g] by `max(0.0, sub_down(F_hat, bound))` and `min(float(g), add_up(F_hat, bound))`.
Directions: every term up, the lower end down. Round 17b changes nothing in this body; only its line numbers.

**`certify_ed/davis_kahan.py::sin_theta_davis_kahan` (55–80).** Unchanged by the round, quoted here because the
section-3 bullet for Proposition 1 sits adjacent to the renumbered ones. Checked: the guard
`if not (0 <= eta < 1) or not dist > 0: return {"bound": None, ...}`; the model shift adds
`mul_up(up(math.sqrt(1 + eta)), model_shift)` to `R_fro` and `mul_up(up(1 + eta), model_shift)` to `XR`, each by
`add_up` — the √(1+η)σ and (1+η)σ of S1, each product formed by `mul_up` so that subnormal and underflowing
products are still bounded above (the step-outward instead of a relative guard, as the row says);
`inv_sqrt = up(1/math.sqrt(1 − eta))`, `inv = up(1/(1 − eta))`;
`w_prime = up(add_up(mul_up(XR, inv), mul_up(mul_up(delta, spread), inv_sqrt)))` (w′ up);
`gap = sub_down(dist, w_prime)` (gap down); the refusal `if not gap > 0`;
`s = up(div_up(mul_up(R_fro, inv_sqrt), gap))` (numerator up, quotient up). The statement string names the
spectral-norm form of Lemma 1′ when `model_shift > 0` and the Frobenius form otherwise, as section 3 records.

**`certify_ed/davis_kahan.py::labels_hook` (395–434).** Row numbers +8. Its described behaviour (the `s4_ref`
choice, `model_shift = eps_s3` with the 2σ‖S‖₂ term of Corollary C12′, J = [a − ε, b + ε] with exact ends, the
NOT-CHECKED/NEEDS_MATRIX path) is unchanged by the round and rests on `labels_underflow.md` and `c12_labels.md`,
which are cited and not re-derived. The one point the round touches is that `labels_hook` feeds a stored s into
`symmetry_label_bound`, and that s may be ≥ 1 (a cluster certified by Proposition 1 alone can have s₆ ≥ 1 while
s = min(s₆, s_DK) < 1; but `certify_eigenspace` stores both bounds, and a bound function must not assume the
smaller). Proposition 2 (b) with the new branch covers every s ≥ 0, so no input reaching `symmetry_label_bound`
falls outside the proved statement. This is the code-side reason the branch was needed.

**Mapped functions and constants named but not re-derived.** `fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`,
`fp._GUARD`, `fp.div_up`, `fp.fro_upper`, `fp.gamma_dot`, `fp.gamma_dot_up`, `fp.lower_float`,
`fp.max_nnz_per_row`, `fp.mul_up`, `fp.add_up`, `fp.sub_down`, `fp.up`, `fp.inf_norm_upper`, `fp.umin_term`,
`fp.abs_up`, `precision.binary64`, `precision.summed`, `eigenspace.certify_eigenspace`,
`enclosure._cluster_bound`. Assumed of each: `up`, `add_up`, `mul_up`, `div_up` return a binary64 value ≥ the exact
result; `sub_down`, `lower_float` a value ≤ the exact result; `fro_upper(M) ≥ ‖M‖_F`;
`inf_norm_upper(W) ≥ max_i Σ_j W_{ij}` for non-negative W; `gamma_dot_up(m, c) ≥ γ̇_m`; `abs_up(A)_{ij} ≥ |A_{ij}|`
(Lemma M of `fp_modulus-up.md`); `umin_term(c) ≥ c·u_min`; `binary64` exact for narrower inputs, `summed` the
summed copy. These are the hypotheses the mapping needs; none of them is established here.

### Findings

**F-1 (Lemma 3, hypothesis added that the stated inequality does not need).** The inequality ‖Q̂ − QU‖₂ ≤ s + s²
is proved above for every s ≥ sin θ_max with s ≥ 0, without s < 1: the only inputs are 1 − c_g ≤ sin θ_max²,
‖(I − P)Q̂‖₂ = sin θ_max, and the monotonicity of σ ↦ σ + σ² on [0, ∞). The added hypothesis is therefore slack for
the inequality as written. It is not slack for the existence of a *unitary* polar factor U of QᴴQ̂, which needs
QᴴQ̂ nonsingular, i.e. sin θ_max < 1 — a weaker condition than s < 1. Counterexample: none (no input inside the
hypotheses falsifies the statement; the finding is that the hypothesis is stronger than the proof requires).
Exact instance of the slack: g = 1, Q = e₁, Q̂ = (e₁ + e₂)/√2, so sin θ_max = 1/√2, U = 1, ‖Q̂ − QU‖₂ =
‖((1/√2) − 1)e₁ + (1/√2)e₂‖₂ = √((1 − 1/√2)² + 1/2) = √(2 − √2) = 0.76536686473017954…, and with s = 1 (outside the
new hypothesis, inside the old one) the bound is s + s² = 2 ≥ 0.76536686473017954…: the statement is true at the
excluded boundary s = 1 and at every s > 1.

**F-2 (Proposition 2 (b), the s ≥ 1 branch — correct, and needed).** The branch is verified above:
|m̂_i| ≤ (1 + η)‖S‖₂ from ‖X‖₂² ≤ 1 + η, |m_i| ≤ ‖S‖₂ from Qᴴ Q = I, hence |m̂_i − m_i| ≤ (2 + η)‖S‖₂, and
2 ≤ 2s + 2s² for s ≥ 1. Without it, the added s < 1 of Lemma 3 would leave Proposition 2 (b) unproved for s ≥ 1,
which is reachable: `certify_eigenspace` stores s = min(s₆, s_DK) and `labels_hook` may pass a bound ≥ 1 when
neither route is sharp. Exact instance where the branch is the only route and the conclusion still holds:
n = 2, g = 1, S = diag(1, −1) (‖S‖₂ = 1), Q = e₁ (m₁ = 1), X = e₂ (so η = 0, m̂₁ = −1), s = 1. Then
|m̂₁ − m₁| = 2 = (2 + η)‖S‖₂ and (2s + 2s² + η)‖S‖₂ = 4 ≥ 2: the branch's bound holds and is attained up to the
factor 2 of its own slack, while the Lemma 3 route is unavailable at s = 1 under reading (β) (here sin θ_max = 1,
QᴴQ̂ = 0, no unitary polar factor). Counterexample: none.

**F-3 (Lemma 5 (b), complex composition — an index hypothesis the statement does not name).** The step
"√2γ_{w_S+1} and √2γ_{n+1} compose to at most √2γ_{w_S+n+3}" is proved above under the condition that the
quadratic remainder 2γ_{w_S+1}γ_{n+1} is dominated by √2(γ_{w_S+n+3} − γ_{w_S+n+2}) ≥ √2u, which the estimate of
the re-derivation secures for (w_S + n + 2)²u ≤ 1/2 — comfortably for every w_S + n up to about 6.7·10⁷ — and
which the crude estimate does not secure at the extreme top of the code's guard range (n ≤ 2²⁶ = 67 108 864 with
w_S ≤ n, so w_S + n up to 2²⁷ ≈ 1.34·10⁸, where 2γγ′ ≈ 2·2⁻⁵² exceeds √2u ≈ 0.785·2⁻⁵² by a factor ≈ 2.55).
The statement names Assumption C but not an index restriction; the document elsewhere carries n ≤ 2²⁶ as the guard
range of the constants, which does not by itself place w_S + n below the threshold the step needs.
Exact instance at the edge: w_S = n = 2²⁶, so a = w_S + 1 = 67 108 865, b = n + 1 = 67 108 865, a + b = 134 217 730
and (a+b)u = 134 217 730·2⁻⁵³ = 1.4901161193847674…·10⁻⁸; then
2γ_aγ_b = 2(au/(1−au))(bu/(1−bu)) = 2·(7.450580596923828…·10⁻⁹/(1 − 7.450580596923828…·10⁻⁹))² =
1.1102230246251682…·10⁻¹⁶ while √2(γ_{a+b+1} − γ_{a+b}) = √2·u/((1−(a+b)u)(1−(a+b+1)u)) =
1.5700924586837752…·10⁻¹⁶ — here the margin is positive, so the step does hold at this edge; the failure of the
*crude* estimate above was an artefact of bounding γ_aγ_b by γ_{a+b}² rather than by γ_aγ_b itself. Re-running the
sharp form: 2γ_aγ_b = 1.1102…·10⁻¹⁶ ≤ 1.5700…·10⁻¹⁶ = √2(γ_{a+b+1} − γ_{a+b}), so the composition holds at
w_S = n = 2²⁶ and, by monotonicity of both sides in a and b, for every w_S, n with max(w_S, n) ≤ 2²⁶. The finding
therefore reduces to a wording remark: the step is valid on the whole guard range, but its validity rests on the
product γ_{w_S+1}γ_{n+1} being below √2u/2, which is a consequence of (w_S + 1)u, (n + 1)u ≤ 2⁻²⁶ and is not
stated. Counterexample: none inside n ≤ 2²⁶.

**F-4 (Lemma 5 (b), Hermitian part — slack, both branches).** Real: the proof above gives
γ_k + u(1 + γ_k) = (k+1)u/(1 − ku) ≤ γ_{k+1}, so the stated "≤ γ_{w_S+n+4}" carries three index units of slack.
Complex: √2γ_{k+3} + u(1 + γ_{k+3}) ≤ √2γ_{k+4} ≤ 2γ_{k+5} ≤ 2γ_{k+8} = γ̇_{k+4}, so the stated form carries
three index units of slack as well. Exact instance: w_S = 4, n = 8, k = 12, real data: the exact left side is
13·2⁻⁵³/(1 − 12·2⁻⁵³) = 1.4432899320127038…·10⁻¹⁵ and γ_{16} = 16·2⁻⁵³/(1 − 16·2⁻⁵³) = 1.7763568394002509…·10⁻¹⁵,
a ratio of 1.2307692307692310…. The slack is harmless (the code's constant is the larger one) and matches the
code, which forms `gamma_dot_up(width + n + 4, ...)`. Counterexample: none.

**F-5 (section 3, line numbers).** Every renumbering in the diff is a uniform +8: 129–172 → 137–180,
191–301 → 199–309, 387–426 → 395–434, 306–340 → 314–348, 351–368 → 359–376, and inside `certified_fidelity`
327 → 335, 328 → 336, 329 → 337, 330 → 338, 331 → 339. The bodies quoted at 24b72fa for
`sin_theta_davis_kahan` (declared "from line 55", matching the unchanged 55–80), `certified_fidelity` (declared
"from line 314", matching the new 314–348) and `commutator_bound` (declared "from line 85") are consistent with
that shift. The row entries for `symmetry_label_bound`, `approximate_symmetry_label` and `labels_hook` could not
be checked against their bodies, which are not given in this round's material; the numbers are consistent with the
+8 shift and with the ordering of the file (85 < 137 < 199 < 314 < 359 < 395 is violated by 395 > 359, so
`labels_hook` at 395–434 sits after `fidelity_from_certificates` at 359–376, which is consistent).
Counterexample: none.

**F-6 (an interaction the change does not address).** Proposition 2's conclusion adds "(+ the rounding of the
computed m̂_i)" to D, and Lemma 5 (b) supplies that rounding together with the eigvalsh backward error assumed
≤ 10g²u‖M‖. The s ≥ 1 branch bounds |m̂_i − m_i| where m̂_i are the eigenvalues of the *exact* Hermitian XᴴSX, not
of the computed M̂; the composition with Lemma 5 (b) by Weyl is stated in the unchanged sentence following the
branch and is valid for every s, since it does not use s. So the branch composes correctly with the rest.
Counterexample: none.

### Verdict

Lemma 3 with the added hypothesis s < 1: **AGREES-WITH-REMARKS** — the inequality is proved here for every
s ≥ sin θ_max ≥ 0; s < 1 is sufficient but stronger than the sin θ_max < 1 that a unitary polar factor needs
(F-1).

Proposition 2 (b), the branch for s ≥ 1: **AGREES** — |m̂_i| ≤ (1+η)‖S‖₂, |m_i| ≤ ‖S‖₂ and 2 ≤ 2s + 2s² for s ≥ 1
give the stated bound with the same constants, using only ‖XᴴX − I‖₂ ≤ η and S = Sᴴ (F-2).

Proposition 2, the conclusion D for every s: **AGREES** — (a) is independent of s and (b) now covers s < 1 and
s ≥ 1, so the conclusion holds on the whole range the code can reach (F-2, F-6).

Lemma 5 (b), the complex composition under Assumption C: **AGREES-WITH-REMARKS** — the chain
√2γ_{w_S+1} ⊕ √2γ_{n+1} ≤ √2γ_{w_S+n+3} ≤ γ̇_{w_S+n} is established on the whole guard range n ≤ 2²⁶, but its
validity rests on an unstated smallness condition on γ_{w_S+1}γ_{n+1} (F-3); Assumption C is named and is the
hypothesis the step needs.

Lemma 5 (b), the Hermitian part and the shift +4: **AGREES-WITH-REMARKS** — both written inequalities hold, each
with three index units of slack; the code's `gamma_dot_up(width + n + 4)` is ≥ the constant the proof needs (F-4).

Section 3, the current line numbers: **AGREES-WITH-REMARKS** — a uniform +8 shift, consistent with the bodies
given; the three rows whose bodies are not given are checked for consistency only (F-5).

**Verdict: AGREES-WITH-REMARKS — every changed passage is established with the stated constants; the remarks are the
slack of the s < 1 hypothesis of Lemma 3, an unstated smallness condition behind the complex composition of Lemma
5 (b), three index units of slack in the +4 shift, and three section-3 rows whose bodies were not available.**

## Further re-derivation of the changes of review round 17b: the adapter width and the S1 string (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

No statement or step of `E-07_davis_kahan.md` among the passages given uses a changed part of review round 17b.
Proposition 2 (C-12, approximate symmetry) takes as data a Hermitian S, a commutator bound c ≥ ‖[A, S]‖₂, an
interval J = [J_L, J_U] of width w containing the g cluster eigenvalues, γ₀ ≥ sep + w/2, and the quantities
s ≥ ‖Q̂Q̂ᴴ − P‖₂, η ≥ ‖XᴴX − I‖₂; its conclusions (a), (b) and the combined D = (2s + 2s² + η)‖S‖₂ +
(c + ‖S‖₂w/2)/γ₀ are statements about these real numbers. The adapter width appears nowhere in them. The symbol w
in this document is the width of the interval J, not `adapter.width`; the two are unrelated and this leg records
the collision of notation so that it is not mistaken for a dependence. The H-uf hypothesis and the assumption
string of `certify._check_model_fidelity` appear nowhere in the passages given; the `fp_modulus-up` row that
names `davis_kahan.commutator_bound` and `certified_fidelity` asserts only a rounding direction (upper for
|H||S|, |C| + E; two-sided for ‖C‖_F² as Σ(Re² + Im²)), which the change does not touch.

Effect of the width change, for the record: the arguments s, η, c and the cluster interval J reach Proposition 2
from upstream computations that may use the adapter, and all of them are upper bounds (s, η, c) or an enclosure
(J) whose enlargement enlarges D monotonically — D is non-decreasing in s, η, c, ‖S‖₂ and w, and non-increasing
in γ₀, which itself is sep + w/2 with sep a downward-rounded distance. A larger width therefore gives a larger D
and a weaker, still valid, labelling conclusion; a label snaps to a declared lattice only when D is below half
the spacing, so the change can only prevent a snap, never produce a wrong one.

### Findings

**F1.** No statement of E-07 uses the adapter width, H-uf, the step-4 argument N, Remark 3 or the assumption
string of `certify._check_model_fidelity`. Counterexample: none.

**F2 (notation).** The symbol w of Proposition 2 is the width J_U − J_L of the cluster interval and is unrelated
to `adapter.width` of the width change. Counterexample: none.

### Verdict

- Proposition 2 and the passages of E-07 given, under the changes of round 17b: **AGREES** — none uses a changed
  part; every argument of Proposition 2 is an upper bound whose enlargement only enlarges D.

**Verdict: AGREES — no statement or step of E-07 uses a changed part; a larger width only enlarges D, which can prevent a label from snapping but never produce a wrong one.**

## Further re-derivation of the changes of review round 17b: the outward step of the Rayleigh corners (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the single question whether the passage of E-07 given with the change relies on the corners of
`enclosure.rayleigh_interval` in a way the widening from 4u to 8u affects.

**The passage.** The row of the `fp_modulus-up` table that cites E-07 reads

    | `davis_kahan.commutator_bound`, `certified_fidelity` | |H||S|, |C| + E; ‖C‖_F² as Σ(Re² + Im²) |
    | upper; two-sided (squares) | `E-07_davis_kahan.md`, Lemma 5 (a), (c) |

**Proof that the change does not reach it.** The quantities named are |H||S| (an entrywise product of moduli,
upper), |C| + E (the entrywise commutator bound plus its rounding term, upper) and ‖C‖_F² formed as
Σ(Re² + Im²) (two-sided on the squares). None of them is a Rayleigh quotient, none is a function of θ_lo, θ_hi,
θ̂ or r̂ as `rayleigh_interval` returns them, and `rayleigh_interval` is not among the functions named in the row.
The only shared object is `fp.modulus_up`, which both E-05 Lemma 3 (i) and E-07 Lemma 5 use to obtain upper
bounds on moduli; `modulus_up`'s own contract (xa ≥ |x| entrywise) is untouched by the change, which alters only
the constant of the outward step applied to the two corner values after the quotients are formed. A change that
enlarges [θ_lo, θ_hi] can affect a downstream statement only through a value that is computed from θ_lo or θ_hi;
E-07's Lemma 5 (a), (c) take no such value. Hence every bound of Lemma 5 (a), (c) stands with the same constants
after the change, and no step of it needs re-derivation here.

For completeness: if a Davis–Kahan application elsewhere in E-07 fed a certified eigenvalue enclosure obtained
from `rayleigh_interval` into a gap denominator, the widening would shrink the certified gap and hence weaken
(never strengthen) the resulting subspace bound — the safe direction. No such use appears in the passage given.

## Findings

**F1 — no dependence on the corners.** The named functions `davis_kahan.commutator_bound` and
`certified_fidelity` do not call `enclosure.rayleigh_interval` and do not consume θ_lo, θ_hi, θ̂ or r̂ in the
passage given. Counterexample: none.

**F2 — the shared dependency is `fp.modulus_up`, which the change does not touch.** The change is confined to the
two step lines of `rayleigh_interval` (the constant 4 → 8) and to the comment above them. Counterexample: none.

## Verdict

* The E-07 passage (Lemma 5 (a), (c) via the `fp_modulus-up` row): **AGREES** — it does not rely on the corners of
  `rayleigh_interval`; the change affects nothing in it, and were an indirect use to exist it would act in the
  weakening (safe) direction.

**Verdict: AGREES — the passage is independent of the Rayleigh-quotient corners, so the widening from 4u to 8u
leaves Lemma 5 (a), (c) unchanged in statement and constants.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived: Lemma 1' (midpoint), Lemma 2, Proposition 1 with the shift in the spectral norm, Proposition 2 from (A - m)S phi = S(A - m)phi + [A,S]phi, Lemma 3 (s + s^2), Proposition 3 by Hoelder, Lemma 5. Same as section 2. Test 400 fidelity statements parsed from the text, 0 wrong.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Carried over; only the status and history text changed (the removed lemmas are gone from it), and the adversarial script gives 0 violations.

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES-WITH-REMARKS |
| 33c1719 | AGREES |
| d854f86 | AGREES |
