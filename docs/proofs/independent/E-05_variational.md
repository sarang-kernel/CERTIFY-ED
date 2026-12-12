# Independent re-derivation: E-05 (variational certificates: Rayleigh upper bound, existence radius, Temple)

Not a human check. Written from sections 1 and 3 of `docs/proofs/E-05_variational.md` only (section 2 read afterwards;
comparison at the end). Notation as there. Classical facts: Rayleigh–Ritz; the residual theorem (Parlett Thm 4.5.1);
Temple's inequality via the operator inequality (H − λ₁)(H − ρ) ⪰ 0; Weyl; Higham (2002) Lemma 3.1/3.3 and the complex
inner-product constant; the error-free `fp.exact_dot` (checked in my thm1 note).

## Proofs

**Lemma 1.** Expand ψ = Σ c_j v_j in an orthonormal eigenbasis: θ = Σ λ_j|c_j|²/Σ|c_j|² is a convex combination of
the eigenvalues, hence in [λ₁, λ_n]. ∎

**Lemma 2.** Residual theorem with μ = θ: if no eigenvalue were within r of θ, ‖(H − θ)ψ‖ ≥ min_j|λ_j − θ|‖ψ‖ > r‖ψ‖,
a contradiction. Identity: ‖(H − θ)ψ‖² = ⟨Hψ, Hψ⟩ − 2θ⟨ψ, Hψ⟩ + θ²⟨ψ, ψ⟩ = ⟨ψ, H²ψ⟩ − θ²⟨ψ, ψ⟩ (θ real, θ⟨ψ,ψ⟩ = ⟨ψ,Hψ⟩). ∎

**Proposition 1 (Temple).** For ρ ≤ λ₂ every eigenvalue satisfies (λ_j − λ₁)(λ_j − ρ) ≥ 0 (j = 1: the first
factor is 0; j ≥ 2: both factors ≥ 0), so (H − λ₁)(H − ρ) ⪰ 0 and ⟨ψ, (H − λ₁)(H − ρ)ψ⟩ ≥ 0. Dividing by ‖ψ‖² and
using Lemma 2's identity ⟨ψ, H²ψ⟩/‖ψ‖² = r² + θ²: r² + θ² − (λ₁ + ρ)θ + λ₁ρ ≥ 0, i.e. λ₁(ρ − θ) ≥ ρθ − θ² − r² =
θ(ρ − θ) − r²; with ρ − θ > 0, λ₁ ≥ θ − r²/(ρ − θ). Equality: for ψ ∈ span{v₁, v₂} and ρ = λ₂, (H − λ₁)(H − λ₂)ψ = 0.
If λ₁ = λ₂, θ ≥ λ₁ = λ₂ ≥ ρ contradicts θ < ρ: no admissible ρ. ∎

**Lemma 3.** Let N := ⟨ψ, Hψ⟩ (real), D := ⟨ψ, ψ⟩ > 0, ŷ = fl(Hψ). Entry i of ŷ is an inner product with ≤ w nonzero
terms, so |ŷ − Hψ| ≤ γ̇_w |H||ψ| entrywise (Higham eq. (3.5); complex via Lemma 3.5 with the project's γ̇). Hence
|⟨ψ, ŷ⟩ − N| ≤ |ψ|ᵀ|ŷ − Hψ| ≤ γ̇_w a, a := |ψ|ᵀ|H||ψ|, and |Re N̂ − N| ≤ |N̂ − ⟨ψ, ŷ⟩| + |⟨ψ, ŷ⟩ − N| ≤ e_N + γ̇_w a. The
code bounds a from the computed â = fl(|H||ψ|) and fl(|ψ|ᵀâ): for real data â ≥ (|H||ψ|)(1 − γ_w) entrywise (non-negative
sums), fl(|ψ|ᵀâ) ≥ |ψ|ᵀâ (1 − γ_n), so a ≤ fl(|ψ|ᵀâ)/((1 − γ_w)(1 − γ_n)) ≤ fl(|ψ|ᵀâ)(1 + γ_{n+2})/(1 − γ_{w+1}); for
complex data the moduli |H_ij|, |ψ_j| carry one rounding each (hypot), which costs two more u per product —
(1 − γ_{w+1}) does not cover γ_{w+2} by itself (the thm1 (S2) remark), but the code uses γ̇_{w+2} = 2γ_{w+6} in place
of the γ̇_w = 2γ_{w+4} that the error needs, a relative slack ≥ 2/(w + 4) ≫ u, so E_N ≥ e_N + γ̇_w a holds with room.
E_D = e_D. If D̂ − E_D > 0, N ∈ [N̂ − E_N, N̂ + E_N] and D ∈ [D̂ − E_D, D̂ + E_D] ⊂ (0, ∞), and N/D is monotone in N and in
D on that box, so θ lies between the smallest and the largest of the four corner quotients. Each corner is computed
with ≤ 3 roundings (one sum/difference, one division; the sums are exact or carry a relative u of the result), so a
relative 4u step outward encloses the exact corners. Radius: ‖(H − θ)ψ‖ ≤ ‖(H − θ̂)ψ‖ + |θ − θ̂|‖ψ‖, so r ≤ r̂ +
|θ − θ̂| ≤ r̂ + max(θ_hi − θ̂, θ̂ − θ_lo) (also when θ̂ falls outside [θ_lo, θ_hi]: then one of the two terms exceeds
|θ − θ̂|); `up` covers the addition. ∎
*Model shift (H_spec = H_ref + Δ, ‖Δ‖₂ ≤ σ).* θ_spec := ⟨ψ, H_spec ψ⟩/D ∈ [θ − σ, θ + σ] (|⟨ψ, Δψ⟩| ≤ σD), so
λ₁(H_spec) ≤ θ_spec ≤ θ_hi + σ (V1). ‖(H_spec − θ)ψ‖ ≤ ‖(H_ref − θ)ψ‖ + σ‖ψ‖: an eigenvalue of H_spec within r + σ of θ
(V2). Temple for H_spec directly: r_spec := ‖(H_spec − θ_spec)ψ‖/‖ψ‖ ≤ ‖(H_spec − θ)ψ‖/‖ψ‖ ≤ r + σ (the Rayleigh
quotient minimises the residual over shifts), θ_spec ≤ θ_hi + σ < ρ ≤ λ₂(H_spec), hence
λ₁(H_spec) ≥ θ_spec − r_spec²/(ρ − θ_spec) ≥ (θ_lo − σ) − (r + σ)²/(ρ − σ − θ_hi) — exactly what the code forms (its
r is r_stored + σ). This route needs only H_spec Hermitian. The document's section 1 formula with "any r ≥
r_stored" (no σ in r) instead needs the route "Temple for H_ref with ρ − σ ≤ λ₂(H_ref), then λ₁(H_spec) ≥
λ₁(H_ref) − σ", which presupposes that the floating-point build H_ref is Hermitian: it is not in general (a boson
chain with complex hopping gives max|H_ref − H_refᴴ| = 1.1·10⁻¹⁶ in my check; spin chains with real couplings give
0). With a non-Hermitian H_ref, "λ₂(H_ref)" and Temple are not available, and the σ-free formula is not justified
(the deficit is of order σ·r/(ρ − θ) — rounding-level, but the statement as written is not proven). See the
comparison.

**Lemma 4.** Induction on j with E_j := |T̂_j − T_j| (entrywise). T̂_j = fl(T̂_{j−1}A⁽ʲ⁾): every entry is an inner product
of length D_{j−1}, so |T̂_j − T̂_{j−1}A⁽ʲ⁾| ≤ g_j |T̂_{j−1}||A⁽ʲ⁾|, and T̂_{j−1}A⁽ʲ⁾ − T_j = (T̂_{j−1} − T_{j−1})A⁽ʲ⁾. With
|T̂_{j−1}| ≤ |T_{j−1}| + E_{j−1} ≤ (1 + c_{j−1})Π_{<j} (Π_{<j} := |A⁽¹⁾|⋯|A⁽ʲ⁻¹⁾|, and |T_{j−1}| ≤ Π_{<j}):
E_j ≤ (g_j(1 + c_{j−1}) + c_{j−1})Π_{≤j} = ((1 + g_j)(1 + c_{j−1}) − 1)Π_{≤j}, so c_L = Π(1 + g_j) − 1. Real data: Higham
Lemma 3.3 gives Π(1 + γ_{D_{j−1}}) ≤ 1 + γ_{ΣD_{j−1}}. Complex data: 2γ_m ≤ γ_{2m} (2mu/(1 − mu) ≤ 2mu/(1 − 2mu)), so
1 + g_j ≤ 1 + γ_{2(D_{j−1}+4)} and Lemma 3.3 again gives c_L ≤ γ_M with M = Σ 2(D_{j−1} + 4) — the composition is
done through γ of a doubled index, which is legitimate (unlike adding γ̇'s, cf. my C-04 note). The computed P̂ =
fl(|A⁽¹⁾|⋯|A⁽ᴸ⁾|) is a product of non-negative inner products: P̂ ≥ Π(1 − γ_{ΣD}) ≥ Π(1 − γ_M) (complex: the moduli
add one rounding per entry, absorbed by M ≥ ΣD + 8(L − 1)), so ‖ψ̂ − ψ‖₂ ≤ ‖c_L Π‖₂ ≤ ‖γ_M P̂/(1 − γ_M)‖₂ ≤ e. The
first tensor is copied exactly (T̂₁ = A⁽¹⁾[0]); BLAS summation order and FMA do not weaken the γ bounds. ∎

**Lemma 5.** Write ψ = ψ̂ + δ, ‖δ‖ ≤ e, θ̂ := θ(ψ̂), r̂ := ‖(H − θ̂)ψ̂‖/‖ψ̂‖. Since ⟨ψ̂, (H − θ̂)ψ̂⟩ = 0,
⟨ψ, (H − θ̂)ψ⟩ = 2 Re⟨δ, (H − θ̂)ψ̂⟩ + ⟨δ, (H − θ̂)δ⟩, and θ(ψ) − θ̂ = ⟨ψ, (H − θ̂)ψ⟩/‖ψ‖². Hence
|θ(ψ) − θ̂| ≤ (2 e r̂‖ψ̂‖ + (‖H‖ + |θ̂|)e²)/(‖ψ̂‖ − e)². ∎

**Statements of the record.** V1: Lemma 1 + model shift. V2: Lemma 2 + Lemma 3 + shift. V3: Proposition 1 with ρ
from a certificate: for k ≥ 2 with S2/S3 CERTIFIED (Corollary 5) λ₁ and λ₂ lie in two distinct enclosures, so
λ₂ ≥ max of their two lower ends ≥ the second smallest lower end overall (at most one lower end is below both);
for k = 1, λ₂ ≥ S3's `next_eigenvalue_lower_bound`. Declared ρ: the hypothesis is named and the status says so. ∎

## Code (current files)

* `enclosure.rayleigh_interval` 669–704: ŷ = adapter.matvec (680), `exact_dot` for N̂, D̂ (681–684; real parts), γ̇_{w+2}
  (685), absAx = fl(|A||x|)/(1 − γ_{w+1}) (687–688), num_err = up(e_N + γ̇_{w+2}·fl(|x|ᵀabsAx)·(1 + γ_{n+2})) (691),
  den_lo ≤ 0 → None (693–695), the four corners (696–697), ±4u outward (699–700), θ̂ = N̂/D̂ and r̂ from `residuals`
  (701–704). `variational.certify_variational` 238–403: Hermiticity of a stored matrix enforced exactly (280–287);
  spec route with σ = `_builder_shift` (266–268); underflow scan (325–333) → INCONCLUSIVE UNDERFLOW_RISK (336–341);
  r_stored = up(r̂ + max(…)) (349), r = add_up(r_stored, σ) (350), V1 upper = nextafter(add_up(θ_hi, σ)) (351–352),
  V2 interval sub_down/add_up with r (377). Lemma 5 at 356–370 (xn ≥ ‖ψ̂‖, xl ≤ ‖ψ̂‖, Hn ≥ ‖H‖, r_stored ≥ r̂; one
  `up` for ≤ 7 roundings).
* `_temple` 406–460: ρ_eff = sub_down(ρ, σ) (436), hypothesis θ_hi < ρ_eff (439; INCONCLUSIVE otherwise), r² up +
  ULP_MIN (445), corr = up(r²/sub_down(ρ_eff, θ_hi)) (446), lower = sub_down(θ_lo, corr) (447), − σ (449), relative
  8u away from zero (450); CERTIFIED only with `gap_from_certificate` (169–216: spec hash and dimension checks, 'lowest'
  kind, S2 and S3 CERTIFIED, second smallest lower end `sort(sub_down(mu, rad))[1]` for k ≥ 2 (202–204), S3's bound
  for k = 1 (207–212)); otherwise CERTIFIED_UNDER_HYPOTHESIS with `declared_gap` named (428–429).
* `state_from_mps` 102–150: left-to-right `tensordot` (139), absolute product (140), M (141: 2(D + 4) complex, D
  real), γ_M (146), entrywise bound up(γ_M)·P̂/(1 − γ_M) (147), e = norm2_upper (148); SIZE_LIMIT (131–133).
* Section 3's line numbers (branch `track/variational`) agree with the current file up to small shifts (`_temple`
  445–450 for 444–449; `rayleigh_interval` 669–704 for 660–695).

### Comparison with section 2 (read after the above)

Lemmas 1, 2, 4, 5, Proposition 1 and Lemma 3 (i)–(iv) agree with my derivations step by step (same operator
inequality for Temple, same induction and the γ_{2(D+4)} route for the complex MPS constant, same expansion for
Lemma 5, same Corollary 5 argument for ρ from a certificate).

**GAP (Lemma 3 (v), model shift).** Section 2 derives V1–V3 for the spec route through the eigenvalues of the
floating-point build H_ref: "by Weyl |λ_j(H_spec) − λ_j(H_ref)| ≤ σ", Lemma 1 and Proposition 1 applied to H_ref.
All of this presupposes that H_ref is Hermitian, which the raw spec build is not in general (a 4-site boson chain
with complex hopping: max|H_ref − H_refᴴ| = 1.1·10⁻¹⁶; the real spin chains give exactly 0): Weyl, Rayleigh–Ritz
and Temple are not available for a non-Hermitian H_ref, and "λ₂(H_ref)" is undefined. The statements are
nevertheless true by the direct route (my proof): θ_spec ∈ [θ − σ, θ + σ], r_spec ≤ r + σ, Temple for the Hermitian
H_spec — and that route needs r ≥ r_stored + σ in the Temple formula, which is what the code uses (`r =
add_up(r_stored, sigma)`). Section 1's "for any r ≥ r_stored" (without σ) is therefore not established; the
implemented bound is. Correction: proof text (replace (v) by the direct route) and the statement's r ≥ r_stored + σ,
or symmetrise the spec build (then the H_ref route is valid). No certified bound affected.

**Remarks.** (1) Lemma 3 (i) for complex data: the moduli |H_ij|, |ψ_j| are rounded (hypot), so â can fall short of
|H||ψ| by γ_{w+2}, not the γ_{w+1} used; the γ̇_{w+2} in place of γ̇_w (relative slack ≥ 2/(w + 4)) covers it — the
thm1 (S2) remark again, harmless here. (2) `gap_from_certificate` with a stored matrix and no spec checks the
dimension only; the caveat is in the record's `refers_to`. (3) Section 3's line numbers are shifted by ≤ 9 lines.

**Verdict: GAP** (model-shift proof presupposes a Hermitian floating-point build; statements true by the direct
route with r_stored + σ, which the code uses; no certified bound affected).

### Runs

* `python docs/proofs/verify_E-05.py --cases 60 --seed 5`: A 60, B 60, C 60 + 60 (negative control 20/20), D 20 + 20,
  E 30; 200 random + 110 adversarial cases, 0 violations (16 s).
* `python docs/proofs/independent/adversarial_E-05_variational.py --cases 80 --seed 91`: Lemma 3 θ-enclosure 80 and
  r_stored 80 (exact rationals; n ≤ 40, near-eigenvectors with r ~ 1e-12, θ ≈ 0 sign patterns, entries 10^±6,
  scales 10^±3), V1–V3 on stored matrices 80 (Temple equality within 1e-9) + 18 negative controls (ρ = λ₃: never
  CERTIFIED, hypothesis named), spec route with σ > 0 on spin-1/boson chains with complex hopping and Heisenberg
  chains 30 (truth: eigenvalues of `checker.exact_matrix` at 60 digits), Lemma 4 26 (exact rational contraction,
  L ≤ 5, D ≤ 5, ±1 tensors) and Lemma 5 26, `gap_from_certificate` 3 (2 skipped: S3 INCONCLUSIVE when k splits a
  multiplet); 0 violations (~8 min, dominated by mp eigensolves).

## Re-derivation of the completion (2026-12-08)

Not a human check. Written from the current statement and the code of branch docs/d62-proofs only; the author's
completed proof not read; the comparison follows below once written.

### Proofs

**Lemma 3 (i)–(iv) with a non-Hermitian H_ref.** Hypotheses: ψ ≠ 0 stored in binary64, H_ref the stored matrix
(no symmetry assumed), standard model, no underflow for the entries of ψ and H_ref, `exact_dot` as specified,
`adapter.width` ≥ the row nonzero count. The enclosure of Lemma 3 never uses Hermiticity: N̂ encloses ⟨ψ, H_refψ⟩
up to e_N; the term E_N bounds |⟨ψ, H_refψ − fl(H_refψ)⟩| ≤ |ψ|ᵀ γ̇_{w+2} |H_ref||ψ| by the componentwise matvec
error model; D̂ encloses ⟨ψ, ψ⟩ (real and positive) up to e_D. The four quotients (N̂ ∓ E_N)/(D̂ ± E_D) bracket
Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ when D̂ − E_D > 0, since the map t ↦ t/d is monotone in each argument on d > 0 and the
numerator and denominator intervals are intervals; the outward 4u covers the roundings of the four quotients.
So θ_ref := Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ ∈ [θ_lo, θ_hi] **with no Hermiticity hypothesis**. Likewise r̂ from
`enclosure.residuals` bounds ‖H_refψ − θ̂ψ‖/‖ψ‖ with no symmetry used (Theorem 1's *accounting* is symmetry-free;
Theorem 1's *conclusion* is not). Hence r_stored ≥ ‖H_refψ − θ_refψ‖/‖ψ‖ by the triangle inequality
‖H_refψ − θ_refψ‖ ≤ ‖H_refψ − θ̂ψ‖ + |θ_ref − θ̂|‖ψ‖ and |θ_ref − θ̂| ≤ max(θ_hi − θ̂, θ̂ − θ_lo).
**Verified; the earlier objection — that the enclosure presupposes a Hermitian build — does not apply to (i)–(iv)
as the statement now restricts them to the quantity the code encloses (Re of the quotient of the stored matrix).**

**Lemma 3 (v): the direct H_spec route.** Hypotheses: H_spec Hermitian, ‖H_ref − H_spec‖₂ ≤ σ, ψ ≠ 0.
Let θ_spec := ⟨ψ, H_specψ⟩/⟨ψ, ψ⟩ (real, since H_spec is Hermitian) and r_spec := ‖H_specψ − θ_specψ‖/‖ψ‖.
Write Δ := H_ref − H_spec, ‖Δ‖₂ ≤ σ.
(a) **θ.** θ_spec = θ_ref − Re⟨ψ, Δψ⟩/⟨ψ, ψ⟩ and |Re⟨ψ, Δψ⟩| ≤ ‖Δ‖₂‖ψ‖², so θ_spec ∈ [θ_lo − σ, θ_hi + σ].
With Lemma 1 (Rayleigh–Ritz) applied to the Hermitian H_spec, λ₁(H_spec) ≤ θ_spec ≤ θ_hi + σ. This is V1.
(b) **r.** H_specψ − θ_specψ = (H_refψ − θ_refψ) − Δψ + (θ_ref − θ_spec)ψ, hence
r_spec ≤ r_stored + ‖Δψ‖/‖ψ‖ + |θ_ref − θ_spec| ≤ r_stored + σ + σ = r_stored + 2σ in the crude triangle form.
The sharper and correct bound: let P_ψ be the orthogonal projector onto span(ψ). Then
H_specψ − θ_specψ = (I − P_ψ)H_specψ and H_refψ − θ_refψ' = (I − P_ψ)H_refψ with θ_ref' := ⟨ψ, H_refψ⟩/⟨ψ, ψ⟩
(the *complex* quotient). So r_spec = ‖(I − P_ψ)H_specψ‖/‖ψ‖ ≤ ‖(I − P_ψ)H_refψ‖/‖ψ‖ + ‖(I − P_ψ)Δψ‖/‖ψ‖
≤ ‖(I − P_ψ)H_refψ‖/‖ψ‖ + σ, and ‖(I − P_ψ)H_refψ‖/‖ψ‖ ≤ ‖H_refψ − θ̂ψ‖/‖ψ‖ ≤ r̂ ≤ r_stored, because
(I − P_ψ)H_refψ is the *minimiser* over all shifts tψ of ‖H_refψ − tψ‖, so it is ≤ the value at t = θ̂.
Hence **r_spec ≤ r_stored + σ**, which is exactly the code's r. This is the step that makes "any r ≥ r_stored + σ"
right and "any r ≥ r_stored" wrong in general: the first inequality of (b) needs the projector form, and even then
the σ is needed because Δψ is not in general orthogonal to ψ. **Verified.**
(c) **V2 (existence).** By Lemma 2 applied to H_spec at ψ: some eigenvalue of H_spec lies within r_spec of θ_spec,
hence in [θ_spec − (r_stored + σ), θ_spec + (r_stored + σ)] ⊆ [θ_lo − σ − r, θ_hi + σ + r] with r = r_stored + σ.
The statement writes this as [θ_lo − r_stored − σ, θ_hi + r_stored + σ], i.e. with r = r_stored + σ and *without*
the extra σ from (a). That is **short by σ**: the code at line 440 computes lo_ex = sub_down(th_lo, r),
hi_ex = add_up(th_hi, r) with r = r_stored + σ, i.e. [θ_lo − r_stored − σ, θ_hi + r_stored + σ]. The eigenvalue is
within r_spec ≤ r_stored + σ of θ_spec, and θ_spec ∈ [θ_lo − σ, θ_hi + σ], so the eigenvalue lies in
[θ_lo − σ − r_stored − σ, θ_hi + σ + r_stored + σ] = [θ_lo − r_stored − 2σ, θ_hi + r_stored + 2σ]. See Findings 1.
(d) **V3 (Temple).** Hypotheses: ρ ≤ λ₂(H_spec), θ_hi < ρ − σ. Then θ_spec ≤ θ_hi + σ < ρ, so Proposition 1 applies
to H_spec with this ρ: λ₁(H_spec) ≥ θ_spec − r_spec²/(ρ − θ_spec). The right side is **concave** in θ_spec?
No: ∂/∂θ [θ − r²/(ρ − θ)] = 1 − r²/(ρ − θ)² , which is not sign-definite; but the map is *increasing* in θ when
(ρ − θ)² > r² and the function θ ↦ θ − r²/(ρ − θ) is increasing-then-decreasing. The safe step is monotonicity in
the two arguments separately: for fixed r, θ − r²/(ρ − θ) ≥ θ_lo − σ − r²/(ρ − θ_hi − σ) whenever
θ ∈ [θ_lo − σ, θ_hi + σ] and ρ − θ > 0, because θ ≥ θ_lo − σ and (ρ − θ) ≥ (ρ − θ_hi − σ) > 0 so the subtracted
term is ≤ r²/(ρ − σ − θ_hi). And r_spec ≤ r = r_stored + σ with r²/(ρ − θ) increasing in r. Hence
λ₁(H_spec) ≥ θ_lo − σ − r²/(ρ − σ − θ_hi). The statement writes λ₁ ≥ θ_lo − r²/(ρ − σ − θ_hi) − σ — the same
expression. **Verified, with r = r_stored + σ and ρ_eff = ρ − σ.** The "for any r ≥ r_stored + σ" is right:
the bound is decreasing in r, so any larger r gives a weaker (still valid) bound. **"any r ≥ r_stored" is not
established** and is false in general (the counterexample class of Findings 2).

### Code

`enclosure.rayleigh_interval` (lines 815–862): no Hermiticity is used. Line 832–835 takes
`num = Re(exact_dot(x, Ax))` — the real part, as the statement now says. Lines 836–845: `gdw = gamma_dot(w+2)`,
`absAx = absAx_raw/(1−gw)` (division by (1−γ_{w+1}) < 1 rounds *up* the quotient only if the division rounds up —
it is a plain binary64 divide, see Findings 3), `num_err = up(num_e + gdw·(|x|ᵀ absAx)·(1 + γ_{n+2}))`, one guard.
Line 846–853: `den_err = up(den_e)`, refusal when `den_lo ≤ 0` (the hypothesis D̂ − E_D > 0) and a nan/inf exit at
848–851 returning (nan, nan, nan, inf) so that no statement rests on a non-finite bound. Lines 854–858: the four
quotients, min/max, then the outward relative 4u (`lo -= abs(lo)*4*U`, `hi += abs(hi)*4*U`) — this is a *subtraction*
of a positive quantity from lo and an addition to hi, correct direction, each one binary64 operation whose own
rounding is not guarded (Findings 3). Lines 859–862: θ̂ = num/den and r̂ from `residuals`.

`variational.py` line 387: `r_stored = up(r_hat + max(th_hi − th, th − th_lo))` — the triangle step of Lemma 3,
rounded up with one guard. Line 388: `r = add_up(r_stored, sigma)` — this is the r = r_stored + σ that the proof
of (b) requires, rounded up. Line 389–390: `upper = add_up(th_hi, sigma)` then one `nextafter` up — V1 of (a).
Line 440: `lo_ex = sub_down(th_lo, r)`, `hi_ex = add_up(th_hi, r)` — V2; **this omits the σ of θ_spec vs θ_ref**,
see Findings 1. Lines 445, 469–523: `_temple`. Line 499: `rho_eff = sub_down(rho, sigma)` (rounded down, safe).
Line 502: refusal unless `th_hi < rho_eff`, the hypothesis θ_hi < ρ − σ. Line 508: `r2 = nextafter(r*r, ∞) +
ULP_MIN` (up, with a subnormal guard). Line 509: `corr = nextafter(r2/sub_down(rho_eff, th_hi), ∞)` — denominator
down, quotient up: correct direction. Lines 510–513: `lower = sub_down(th_lo, corr)`, then `sub_down(lower, sigma)`
when σ > 0, then `lower -= abs(lower)*8*U`. This is θ_lo − corr − σ rounded down — matching (d). The docstring at
lines 473–476 states the direct-H_spec route and names r = r_stored + σ.

### Comparison with section 2 (read after the above)

**Lemma 3 (i)–(iv).** Agreement, with the author supplying the constants I had taken on contract. The chain
|H||ψ| ≤ â/(1 − γ_w) ≤ â/(1 − γ_{w+1}) and |ψ|ᵀâ ≤ fl(|ψ|ᵀâ)(1 + γ_{n+2}), with 1/(1 − γ_n) ≤ 1 + γ_{n+2}, is the
justification of line 843 that my Findings 3 called unguarded: the two roundings are absorbed by the step from
γ_w to γ_{w+1} and from γ_n to γ_{n+2}, not by a guard. That answers the first half of my Findings 3. The author
also states the (1 + 8u) of `fp.up` covers four roundings via (1 + u)⁴ ≤ 1 + 8u — so `up` here is an 8u guard,
not the one-ulp guard I assumed by analogy with E-07. My Findings 3 is wrong on both counts and is withdrawn.
The symmetry-free reading of (i)–(iii) coincides: the author notes |Re a − Re b| ≤ |a − b|, which is the step my
re-derivation used to carry the enclosure to Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ with no Hermiticity.

**Lemma 3 (v), V2 — my Findings 1 was wrong.** The author centres V2 on **θ̂**, not on θ_spec:
θ̂ ∈ [θ_lo, θ_hi] by (iv), and ‖H_specψ − θ̂ψ‖ ≤ ‖H_refψ − θ̂ψ‖ + ‖Δψ‖ ≤ (r̂ + σ)‖ψ‖. Theorem 1 for H_spec at
μ = θ̂ then puts an eigenvalue of H_spec within r̂ + σ ≤ r_stored + σ of θ̂, hence in
[θ_lo − r_stored − σ, θ_hi + r_stored + σ]. The centre never leaves [θ_lo, θ_hi], so there is no second σ to pay.
My detour through θ_spec — eigenvalue within r_spec of θ_spec, θ_spec up to σ outside the enclosure, therefore
radius r_stored + 2σ — added a displacement the proof does not need, because the residual at θ̂ is bounded
directly. The statement and the code are **not** short by σ. Findings 1 is retracted; the script agrees (0
violations of V2 in 160 cases, and control e05_v2_no_sigma detects the σ as load-bearing in 80 of 160).

**Lemma 3 (v), V3 — concavity.** The author uses that θ ↦ θ − r²/(ρ − θ) is concave on (−∞, ρ), so its minimum
over [θ_lo − σ, θ_hi + σ] is attained at an endpoint and both endpoint values are ≥ (θ_lo − σ) − r²/(ρ − θ_hi − σ).
That is correct: the second derivative is −2r²/(ρ − θ)³ < 0 for θ < ρ. My re-derivation asked whether the map is
concave, answered "No", and then recovered the same conclusion by separate monotonicity in θ and in r. The
conclusion is the same and my route is valid, but my concavity remark is an error: I conflated concavity with
monotonicity (the function is indeed increasing-then-decreasing, which is consistent with concavity, not a
refutation of it). The author's one-line endpoint argument is the right one.

**Lemma 3 (v), residual.** The author's exact identity ‖H_specψ − μψ‖² = ‖H_specψ − θ_sψ‖² + (μ − θ_s)²‖ψ‖² for
Hermitian H_spec and real μ gives r_s ≤ r̂ + σ in one step. My projector form
r_spec = ‖(I − P_ψ)H_specψ‖/‖ψ‖ ≤ ‖(I − P_ψ)H_refψ‖/‖ψ‖ + σ is the same fact (the Pythagorean identity *is* the
optimality of the projection), reached less directly. Agreement on r = r_stored + σ.

**The withdrawn "any r ≥ r_stored".** The author confirms the earlier proof applied Weyl, Lemma 2 and
Proposition 1 to H_ref, which presupposes Hermiticity, and that the recorded bounds are unchanged because the code
always used r = r_stored + σ. My Findings 2 counterexample (H_ref = [[0, 2ε],[0, 0]], ψ = e₁, σ = ε, λ₁ = −ε)
exhibits exactly the failure the author describes. Agreement.

### Runs

Scale 1, seed 20261208. E-05 section: **checked 160, observations 43, violations 0, script errors 0**. The 43
observations are cases outside the hypotheses (σ < 0, den_lo ≤ 0 refusals, θ_hi ≥ ρ − σ refusals of `_temple`).
No input inside the hypotheses produced a V1, V2 or V3 bound below the exact quantity in rational arithmetic.
In particular the V2 search over the 2 × 2 Hermitian family of my Findings 1 returned nothing, consistent with the
author's proof showing no such instance exists.

Negative controls:
- **e05_v2_no_sigma** (σ dropped from the V2 radius): **detected 80 of 160**. The σ is load-bearing; on the other
  80 cases the inequality has slack (σ small against r_stored, or the nearest eigenvalue well inside the
  interval), so non-detection there is informational.
- **e05_r_no_sigma** (σ dropped from r = r_stored + σ at line 388): **detected 0 of 160**. Not a defect of the
  statement: the Temple bound at lines 510–513 subtracts σ *again* explicitly, and V2's interval is centred on
  θ̂ ∈ [θ_lo, θ_hi] whose displacement from θ_spec is already paid by that separate σ. So in the sampled region
  the inequality retains at least σ of slack after the control's edit, and the control is **informational**, not
  ill-posed: it would fire on inputs where r² /(ρ − σ − θ_hi) is the dominant term and r is of order σ, which the
  sampler did not reach. Expectation not met, no finding.
- **e05_temple_no_sigma** (the explicit −σ at line 511 removed): **detected 0 of 160**. Same region, same reason
  — with r = r_stored + σ still in place, r_s ≤ r̂ + σ leaves the Temple bound valid without the second σ on every
  sampled case, i.e. the inequality has slack there. **Informational.** The two σ's are not independently
  necessary on these inputs; each alone suffices in the sampled region, which is why neither control fires. A
  control that removes *both* would be the discriminating one and is not in the script.

### Findings

1. **V2's radius — retracted.** My earlier claim that the statement and the code are short by σ was wrong. The
eigenvalue is bounded within r̂ + σ of **θ̂**, and θ̂ ∈ [θ_lo, θ_hi], so the radius r_stored + σ around the
enclosure is correct and no second σ is owed. The hand constructions I had labelled "tight at zero margin"
(n = 1, ψ = 1, H_ref = [0], H_spec = [σ]; and the n = 2 variant) are cases where the eigenvalue sits at the
endpoint — tightness, not failure. The script's E-05 section found no instance in 160 cases. **none.**
2. **"any r ≥ r_stored" (the pre-2026-12-03 text) is false.** Unchanged and confirmed by section 2.
H_ref = [[0, 2ε],[0, 0]] with ε = 2⁻³⁰, ψ = e₁: H_refψ = 0, θ_ref = 0, r̂ = 0, r_stored = 0;
H_spec = (H_ref + H_refᴴ)/2 = [[0, ε],[ε, 0]], σ = ε, λ₁(H_spec) = −ε. The old reading gives λ₁ ≥ 0 > −ε:
**false**. The current r ≥ r_stored + σ and the explicit −σ both repair it. **Earlier finding RESOLVED.**
3. **Unguarded roundings — withdrawn.** Section 2 supplies the accounting I had missed: line 843's two roundings
are absorbed by γ_w → γ_{w+1} and γ_n → γ_{n+2}, not by a guard, and `fp.up` carries (1 + 8u), covering four
roundings via (1 + u)⁴ ≤ 1 + 8u. The 4u outward step at lines 857–858 covers the four corner quotients with room,
as I had said. **none.**
4. **No check that σ ≥ 0 and finite before line 388.** `add_up(r_stored, sigma)` with a negative σ shrinks r.
Outside the hypotheses (σ is a model shift, ≥ 0); observation. The run's 43 observations include this class.

### Verdict

- Lemma 3 (i)–(iv) with non-Hermitian H_ref — **AGREES**: the enclosure is symmetry-free and is stated about
  Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩, the quantity the code encloses; section 2 supplies the γ-accounting of line 843.
- Lemma 3 (v), V1 (λ₁(H_spec) ≤ θ_hi + σ) — **AGREES**.
- Lemma 3 (v), V2 (existence interval) — **AGREES**: centred on θ̂ ∈ [θ_lo, θ_hi], radius r_stored + σ is correct;
  my earlier remark was an error of my own derivation and is retracted (Findings 1); 0 violations in 160 cases.
- Lemma 3 (v), V3 (Temple) with r = r_stored + σ, ρ_eff = ρ − σ — **AGREES**; the author's concavity argument is
  correct and replaces my two-argument monotonicity detour.
- Statement "any r ≥ r_stored" (withdrawn) — **ERROR** as it stood; the counterexample of Findings 2 is exact.
  Earlier finding **RESOLVED**.
- Code mapping (`rayleigh_interval`, `_temple`) — **AGREES-WITH-REMARKS**: finding 4 only; finding 3 withdrawn.

**Verdict: the model-shift statements are established by the direct H_spec route with r = r_stored + σ; the earlier
GAP is RESOLVED; V2's radius is AGREES — my Findings 1 is retracted against section 2 and the run.**
UNVERIFIED (D-12)

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**The change.** The only change of this document since 036e388 is the last paragraph of the code mapping, which
names twelve items: `fp.TINY_BOUND`, `fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.abs_up`,
`fp.div_up`, `fp.gamma`, `fp.gamma_dot`, `fp.modulus_up`, `fp.mul_up`, `fp.underflow_scan`. The changed part is the
claim that Lemmas 3–5 and the record statements V1–V3 rely on them. Each is checked below.

**`fp.U` (fp.py:34).** Used by Lemma 3 (the outward relative 4u on the four corners; E_N's γ̇ and γ factors), by
Lemma 4 (γ_M), by `_temple`'s relative 8u step away from zero (variational.py:449, at 8a60887 line 513), and by
`_GUARD`, `gamma`, `gamma_dot`, `TINY_BOUND`. Assumption: U = u = 2⁻⁵³ exactly. `2.0 ** -53` is an exact power of
two; round to nearest with a 53-bit significand gives relative error ≤ 2⁻⁵³. **Holds.**

**`fp._GUARD` (fp.py:35).** Used through `fp.up` by Lemma 3 (E_N and E_D "both rounded up by the guard of
`fp.up`"; r_stored = up(r̂ + max(θ_hi − θ̂, θ̂ − θ_lo)), variational.py:348 / 387), by Lemma 4 (up(γ_M) at
variational.py:145–146), and by `_temple`'s r² and correction (444–445 / 508–509). Assumption: up(x) ≥ x for
nonnegative x with slack for the uncounted roundings. 8U = 2⁻⁵⁰ exact; 1 + 2⁻⁵⁰ exact (51 significand bits);
up(x) = fl(x(1 + 8u)) ≥ x(1 + 8u)(1 − u) > x(1 + 6.99u) for x ≥ 0 finite. **Holds for x ≥ 0.** In Lemma 3,
r̂ + max(θ_hi − θ̂, θ̂ − θ_lo) is a sum of nonnegative quantities (r̂ ≥ 0 by construction; the max of the two
one-sided widths of an interval containing θ̂ is ≥ 0 — **provided θ_lo ≤ θ̂ ≤ θ_hi**, which Lemma 3 asserts only
for θ, not for θ̂ = fl(N̂/D̂)). If θ̂ fell outside [θ_lo, θ_hi] both differences could be negative and the max
negative, making `up` a *lower* bound. Checking whether that can happen: θ_lo and θ_hi are the min and max of the
four quotients (N̂ ∓ E_N)/(D̂ ± E_D) each moved outward by 4u, and θ̂ = fl(N̂/D̂); since E_N, E_D ≥ 0 and
D̂ − E_D > 0 is checked, the four corners bracket N̂/D̂ exactly (the quotient is monotone in each argument over
the rectangle, and N̂/D̂ is the centre case), and the 4u outward move then covers the rounding of the division.
So θ_lo ≤ θ̂ ≤ θ_hi **holds**, and the max is ≥ 0. ✓. Lemma 3 does not state this as a step; it is needed for
`up`'s hypothesis at variational.py:348. Reported as a step that the statement leaves implicit.

**`fp.gamma` (fp.py:95–100).** Used by Lemma 3 (E_N's (1 + γ_{n+2})/(1 − γ_{w+1})) and by Lemma 4 (γ_M, M = Σ_{j≥2}
D_{j−1} real or Σ 2(D_{j−1} + 4) complex, at variational.py:145). Assumption: gamma(n) ≥ γ_n. Three roundings
(fp.py:97, 99, 100) can leave the value ≤ 3u relative below γ_n; **`gamma` is not an upward-rounded helper.**
Direction of the uses: in E_N, a γ_{n+2} too small makes (1 + γ_{n+2}) too small — the wrong direction — and a
γ_{w+1} too small makes (1 − γ_{w+1}) too large, the quotient too small — also the wrong direction. Both are
corrected by the `up` that Lemma 3 applies to E_N (≥ 6.99u against ≤ 3u + 3u + the roundings of the expression).
In Lemma 4, γ_M too small makes up(γ_M) too small and 1 − γ_M too large, both wrong-direction, again covered by
the `up` at variational.py:145–146 and by `norm2_upper`'s own guard at 147. **Holds only with the guard; flagged.**
The refusal at nu ≥ 0.5 (98–99): for Lemma 4, M = Σ_{j≥2} 2(D_{j−1} + 4) over L − 1 bonds; with bond dimension D
and length L, M ≈ 2L(D + 4), and M·u ≥ 1/2 needs M ≥ 2⁵², i.e. L·D ≳ 10¹⁵ — unreachable below the SIZE_LIMIT of
2²² at variational.py:130–132. ✓.

**`fp.gamma_dot` (fp.py:103–111).** Used by Lemma 3 (γ̇_{w+2} in E_N) and Lemma 4 (g_j = γ̇_{D_{j−1}}, and the M
of γ_M is built from the γ̇ indices: Σ D_{j−1} real, Σ 2(D_{j−1}+4) complex — exactly the real and complex branches
of `gamma_dot` summed, since 2γ_{n+4} ≤ γ_{2(n+4)} is **false** in general; check: 2γ_m = 2mu/(1 − mu) and
γ_{2m} = 2mu/(1 − 2mu), so γ_{2m} ≥ 2γ_m ⟺ 1 − 2mu ≤ 1 − mu ⟺ mu ≥ 0, true. So γ_{2(n+4)} ≥ 2γ_{n+4} ✓, and
Lemma 4's M = Σ 2(D_{j−1}+4) gives γ_M ≥ Σ-wise the product bound ∏(1 + g_j) − 1 ≤ γ_M). Let me verify the last
step properly: c_L = ∏_{j=2}^{L}(1 + g_j) − 1 with g_j = γ̇_{D_{j−1}}. For the real case g_j = γ_{D_{j−1}} =
D_{j−1}u/(1 − D_{j−1}u), and the standard composition ∏(1 + γ_{n_j}) ≤ 1 + γ_{Σn_j} (Higham, Lemma 3.3) gives
c_L ≤ γ_{Σ D_{j−1}} = γ_M ✓. For the complex case g_j = 2γ_{D_{j−1}+4} ≤ γ_{2(D_{j−1}+4)} by the computation
above, so ∏(1 + g_j) ≤ ∏(1 + γ_{2(D_{j−1}+4)}) ≤ 1 + γ_{Σ2(D_{j−1}+4)} = 1 + γ_M ✓. **Lemma 4's M is correct for
both branches**, and the step 2γ_{n+4} ≤ γ_{2(n+4)} is the one that makes the complex M work; the document does
not state it. Reported as an implicit step. The clamp `max(int(n), 1)` is upward at 1; `int(n)` truncates toward
zero — Lemma 3's index w + 2 and Lemma 4's D_{j−1} are integers, so not exercised. The complex constant 2γ_{n+4}
against Higham §3.6 is discussed under Findings.

**`fp.mul_up` (fp.py:154–156) and `fp.div_up` (fp.py:164–166).** Used by Lemma 3 / `_temple`: "r² rounded up
(+ ULP_MIN for a subnormal product) at 444", "the correction r²/(ρ_eff − θ_hi) rounded up at 445 (its denominator
rounded down by `sub_down`)" — the squaring is `mul_up`(r, r) and the correction `div_up`(r², denominator).
Assumption: mul_up(a, b) ≥ a·b exactly, div_up(a, b) ≥ a/b exactly for b ≠ 0. Proof: round to nearest gives
|fl(a·b) − a·b| ≤ ½ulp(fl(a·b)) for a normal result, so a·b < nextafter(fl(a·b), +∞) — **except in the subnormal
range, where fl(a·b) can be more than half an ulp from a·b is false** (round to nearest is still within half an
ulp of the subnormal grid, and the grid spacing there is 2⁻¹⁰⁷⁴), so nextafter still gives ≥ a·b, with one
exception: **a product that underflows to zero**. If a·b ≠ 0 but |a·b| < 2⁻¹⁰⁷⁵, fl(a·b) = 0 and
nextafter(0, +∞) = 2⁻¹⁰⁷⁴ > |a·b| ✓ for positive a·b. If a·b is positive and rounds to exactly 2⁻¹⁰⁷⁴ ·k for some
k, nextafter gives (k+1)·2⁻¹⁰⁷⁴ ≥ a·b ✓. So mul_up is sound even in the subnormal range — **and the code's
"+ ULP_MIN for a subnormal product" at variational.py:444 is belt-and-braces, not a necessity.** For div_up, the
same argument with b ≠ 0; if the quotient overflows, nextafter(+∞, +∞) = +∞ ✓. Edge cases: a·b = 0 exactly gives
nextafter(0, +∞) = 2⁻¹⁰⁷⁴ > 0 ✓ (an upper bound, loose by one subnormal); a negative product gives
nextafter toward +∞, i.e. toward zero, still ≥ the exact value ✓. **Both hold with no hypothesis beyond round to
nearest.**

**`fp.ULP_MIN` (fp.py:44, 2⁻¹⁰⁷⁴).** Used by `_temple` (variational.py:444, "+ ULP_MIN for a subnormal product").
Assumption: adding ULP_MIN to a computed nonnegative product makes it ≥ the exact product even when the product
underflows. The constant is exactly the least positive binary64 (a subnormal with the significand 1 and the
minimum exponent), so 2⁻¹⁰⁷⁴ ≥ the gap between any computed subnormal and the exact value it rounds, which is at
most ½·2⁻¹⁰⁷⁴. **Holds**, and as noted above it is redundant on top of `mul_up`'s nextafter, which already covers
the subnormal case. The comment "(= 2 u_min)" is correct with u_min = 2⁻¹⁰⁷⁵ the half-ulp of the subnormal grid.

**`fp.TINY_BOUND` (fp.py:837, 2⁻⁹⁶⁶).** Used by Lemma 3 through `fp.exact_dot`: "N̂ and D̂ the values returned by
`fp.exact_dot`(ψ, ŷ) and `fp.exact_dot`(ψ, ψ) with their error bounds e_N, e_D". The returned err is
2u|s| + n_tiny·TINY_BOUND (fp.py:920, and 916 for the complex branch). Assumption: TINY_BOUND ≥ the magnitude any
single left-out product can have. The docstring at fp.py:837 says "≥ 2⁻⁹⁶⁷ + u_min, the largest exact product a
left-out pair can have", and the comment at 894 says the left-out products are "below 2⁻⁹⁶⁷". Check:
2⁻⁹⁶⁶ = 2·2⁻⁹⁶⁷ ≥ 2⁻⁹⁶⁷ + 2⁻¹⁰⁷⁵ ✓ with enormous margin (the second term is 2⁻¹⁰⁸ of the first). **Holds.**
The cutoff 2⁻⁹⁶⁷ itself is a choice of `_two_product_split`, not of this constant; given that choice, TINY_BOUND
bounds each left-out product. ✓.

**`fp.modulus_up` (fp.py:267–316).** Used by Lemma 3: â = fl(|H||ψ|) needs |ψ| and |H| as upper moduli, and E_N's
fl(|ψ|ᵀâ). Assumption: m ≥ |z| entrywise, exactly. Real floating (296–298): `np.abs`, exact ✓. Complex (305–316):
Lemma M's (1 + 8u) over five roundings, with the frexp/ldexp rescaling outside [2⁻⁵⁰⁰, 2⁵⁰⁰] and the nextafter
step at the subnormal end ✓. Integer/boolean (299–304): exact below 2⁵³, stepped up at and above ✓. Refusals at
293 (sparse), 306 (bad dtype), 308 (wider than complex128) ✓. **Holds.** The tightness claim in the docstring
(m ≤ |z|(1 + 12u) + 2⁻¹⁰⁷³) is an upper bound on the slack, not needed by Lemma 3.

**`fp.abs_up` (fp.py:370–397).** Used by Lemma 3 for |H| in â = fl(|H||ψ|), where H is the stored matrix (sparse
or dense). Assumption: entrywise ≥ |H|, for the matrix H represents. Real floating sparse: `abs(A)` exact (386) ✓.
Complex sparse: `modulus_up(A.data)` with the indices copied (387–389) ✓. Non-canonical input summed first
(383–384), so the result refers to the represented matrix ✓ — **this matters for Lemma 3**: if H stored 3 and −1 at
one position, the represented entry is 2 and the exact |H||ψ| uses |2| = 2, while unsummed stored moduli would give
4, an *over*-estimate, still safe but loose; and if H stored 1 and 1 at one position (represented 2), unsummed
moduli give 2 = |2| ✓. Summing is therefore for tightness, not safety, in this direction. Dense: line 397 ✓.
**Holds.**

**`fp.underflow_scan` (fp.py:593–609).** Used by Lemma 3 explicitly: "`fp.underflow_scan` makes the statements
INCONCLUSIVE with UNDERFLOW_RISK when an entry below 2⁻⁹⁰⁰ is found", and by the mapping at variational.py:325–332
("state entries, operator entries or norm bound and σ"), with the finding making V1–V3 INCONCLUSIVE before any
bound is formed (334–341). Assumption: the returned list is empty **only if** every nonzero magnitude in every
named array is ≥ its threshold. The code (600–608) iterates the parts, calls `tiny_nonzero(arr, thr)` per part,
and appends a finding when it is not None, annotating 'where' and 'threshold'. So emptiness ⟺ every
`tiny_nonzero` returned None ⟺ (by that helper's contract, which this document does not name) no nonzero entry
below the threshold. ✓ relative to `tiny_nonzero`. The per-part threshold override (line 603, `part[2] if
len(part) > 2`) allows a *larger or smaller* threshold per array: a smaller one would weaken the scan. Lemma 3
names the single threshold 2⁻⁹⁰⁰; whether any call site at variational.py:325–332 passes an override is not
visible in the material given. **Holds as assumed, relative to `tiny_nonzero` and provided no call site lowers
the threshold.** Flagged.

**`fp.UNDERFLOW_THRESHOLD` (fp.py:52, 2⁻⁹⁰⁰).** The default threshold of `underflow_scan` (line 593) and the value
Lemma 3 names. Exactly representable (a power of two in the normal range) ✓. Assumption: entries at or above
2⁻⁹⁰⁰ make the no-underflow hypothesis hold for the operations the bounds account for. Lemma 3 states this as the
hypothesis it records; as in C-07b, the scan covers the *stored* data and not the products formed later, and the
document does not claim otherwise ("the no-underflow hypothesis for the entries of ψ and H (recorded)").
**Holds as the threshold of the scan.**

**Lemma 5's use of the items.** `norm2_upper`/`norm2_lower` for ‖ψ̂‖ and the adapter's norm bound for ‖H‖
(variational.py:363) reach `_GUARD` and `gamma`; `e` comes from Lemma 4. The division by (‖ψ̂‖ − e)² needs
e < ‖ψ̂‖, which Lemma 5 states as a hypothesis ✓, and the denominator must be rounded **down** and the numerator
**up** for the quotient to be an upper bound — the mapping's "Rounding directions" paragraph says every upper bound
is rounded up and the lower bounds down, and `div_up`/`sub_down` are the helpers for it. ✓ consistent.

**V3's chain.** `_temple` (variational.py:405–460 / 469–523): ρ_eff = `sub_down`(ρ, σ) at 435/499 (down ✓, making
ρ_eff smaller, the denominator smaller, the correction larger ✓); the check θ_hi < ρ_eff at 438/502, INCONCLUSIVE
otherwise, so Proposition 1's hypothesis θ < ρ is established with the enclosure's upper end ✓; r² =
`mul_up`(r, r) + ULP_MIN at 444; the correction `div_up`(r², `sub_down`(ρ_eff, θ_hi)) at 445/508–509 — numerator up,
denominator down, so the quotient is an upper bound on the exact r²/(ρ_eff − θ_hi) ✓; lower = `sub_down`(θ_lo,
correction) at 446; − σ at 448/511–512; the relative 8u step away from zero at 449/513. Each named item is used in
the direction V3 needs. ✓.

### Code

| newly named item | definition | statements that use it | role assumed |
|---|---|---|---|
| `fp.U` | fp.py:34 | Lemma 3 (4u corners, E_N), Lemma 4 (γ_M), `_temple` (8u step) | u = 2⁻⁵³ exactly |
| `fp._GUARD` | fp.py:35 | Lemma 3 (E_N, E_D, r_stored), Lemma 4 (up(γ_M)), `_temple` | ≥ 6.99u of slack for x ≥ 0 |
| `fp.gamma` | fp.py:95–100 | Lemma 3 (γ_{n+2}, γ_{w+1}), Lemma 4 (γ_M) | ≥ γ_n |
| `fp.gamma_dot` | fp.py:103–111 | Lemma 3 (γ̇_{w+2}), Lemma 4 (g_j = γ̇_{D_{j−1}}) | ≥ the inner-product constant |
| `fp.mul_up` | fp.py:154–156 | `_temple` (r² at variational.py:444 / 508) | ≥ a·b |
| `fp.div_up` | fp.py:164–166 | `_temple` (the correction at 445 / 508–509), Lemma 5's quotient | ≥ a/b |
| `fp.ULP_MIN` | fp.py:44 | `_temple` (the subnormal guard on r², line 444) | ≥ the subnormal rounding gap |
| `fp.TINY_BOUND` | fp.py:837 | Lemma 3 (e_N, e_D through `fp.exact_dot`) | ≥ each left-out product |
| `fp.modulus_up` | fp.py:267–316 | Lemma 3 (\|ψ\| in â, E_N's \|ψ\|ᵀâ) | entrywise ≥ \|z\| |
| `fp.abs_up` | fp.py:370–397 | Lemma 3 (\|H\| in â = fl(\|H\|\|ψ\|)) | entrywise ≥ \|H\| |
| `fp.underflow_scan` | fp.py:593–609 | Lemma 3 (the recorded hypothesis), V1–V3 (INCONCLUSIVE at 325–332) | empty ⟺ no entry below the threshold |
| `fp.UNDERFLOW_THRESHOLD` | fp.py:52 | Lemma 3 (the named 2⁻⁹⁰⁰) | the scan's default threshold |

Rounding directions, line by line:

* fp.py:34 — exact; fp.py:35 — exact, upward for x ≥ 0; fp.py:44 — exact (least positive binary64);
  fp.py:52 — exact; fp.py:837 — exact (2⁻⁹⁶⁶ ≥ 2⁻⁹⁶⁷ + 2⁻¹⁰⁷⁵).
* fp.py:97–100 — three roundings, **either direction**, ≤ 3u shortfall possible.
* fp.py:110–111 — the clamp at 1 upward, the shift n + 4 upward, the factor 2 exact; `int(n)` truncates (not
  exercised: every index here is an integer).
* fp.py:156 — `np.nextafter(np.multiply(a, b), +inf)`: one step **up**, ≥ a·b including the subnormal and
  underflow-to-zero cases.
* fp.py:166 — `np.nextafter(np.divide(a, b), +inf)`: one step **up**, ≥ a/b for b ≠ 0, +∞ on overflow.
* fp.py:297 — `np.abs` real floating: exact; fp.py:303 — integer step up at 2⁵³; fp.py:386 — `abs(A)` exact.
* fp.py:383–384 — summing before the moduli (tightness here, not safety).
* fp.py:603 — the per-part threshold override; fp.py:604–607 — one finding per part with 'where' and 'threshold'.
* fp.py:916, 920 — `err = 2U|·| + t·TINY_BOUND`, both upward.
* variational.py:348 / 387 — `up(r̂ + max(θ_hi − θ̂, θ̂ − θ_lo))`: upward, needs the max ≥ 0 (established above).
* variational.py:435 / 499 — `sub_down` for ρ_eff: down, enlarging the correction ✓.
* variational.py:444 / 508 — `mul_up(r, r) + ULP_MIN`: up ✓.
* variational.py:445 / 508–509 — `div_up(r², sub_down(ρ_eff, θ_hi))`: numerator up, denominator down ✓.
* variational.py:446, 448, 449 / 511–513 — `sub_down` for the lower end, − σ, the relative 8u step away from zero:
  all outward for a lower bound ✓.
* variational.py:145–147 — `up(γ_M)`, the division by 1 − γ_M, `norm2_upper` for e: upward ✓.

### Findings

1. **`fp.gamma` can return less than γ_n** (fp.py:97–100). Exact counterexample: n = 3. nu = 3·2⁻⁵³ exact,
   1 − nu exact, and the exact quotient 3/(2⁵³ − 3) exceeds 3·2⁻⁵³ by 2.25 ulp-units of 2⁻¹⁰⁴; round to nearest
   even returns 3·2⁻⁵³ + 2⁻¹⁰³, short of γ₃ by 2⁻¹⁰⁶ (relative ≈ 3.7·10⁻³³). In E_N the shortfall acts in the
   **wrong direction twice** (a smaller 1 + γ_{n+2}, a larger 1 − γ_{w+1}) and in Lemma 4 twice again (a smaller
   up(γ_M), a larger 1 − γ_M). Both sites apply `up`, whose 6.99u dominates the ≤ 6u. **No statement of E-05 is
   violated.** Remark on the wording.
2. **Lemma 3 does not state that θ̂ ∈ [θ_lo, θ_hi]**, which `up`'s nonnegativity hypothesis needs at
   variational.py:348 (r_stored = up(r̂ + max(θ_hi − θ̂, θ̂ − θ_lo))). The step is true — the four corners
   (N̂ ∓ E_N)/(D̂ ± E_D) bracket N̂/D̂ when E_N, E_D ≥ 0 and D̂ − E_D > 0, and the 4u outward move covers the
   rounding of fl(N̂/D̂) — but it is a step, not a restatement. If it failed, the max could be negative and
   `up` would return a value **below** r̂ + max(...), i.e. r_stored could be below the true r. Reported as an
   implicit step that the statement should make explicit.
3. **Lemma 4's complex M relies on 2γ_{n+4} ≤ γ_{2(n+4)}, which the statement does not record.** The step is
   true: γ_{2m} − 2γ_m = 2mu/(1 − 2mu) − 2mu/(1 − mu) = 2mu·mu/((1−2mu)(1−mu)) ≥ 0 for mu < 1/2. Without it the
   composition ∏(1 + γ̇_{D_{j−1}}) ≤ 1 + γ_M with M = Σ 2(D_{j−1} + 4) does not follow from Higham's Lemma 3.3,
   which composes γ's, not 2γ's. Reported as an implicit step.
4. **`fp.gamma_dot`'s complex constant.** 2γ_{n+4} dominates Higham §3.6's complex inner-product constant under
   the chain-length reading √2γ_{n+2} (for every n ≥ 1, since 2γ_{n+4} > 2γ_{n+2} > √2γ_{n+2}) but **not** under a
   real-operation-count reading √2γ_{2n+2}: 2(n + 4) ≥ √2(2n + 2) requires n ≤ 6.24, so at n = 7,
   2γ₁₁ = 22u/(1 − 11u) < √2γ₁₆ = 22.627u/(1 − 16u). Lemma 3's index is w + 2 with w the row width of H, and
   Lemma 4's is D_{j−1}, the bond dimension — both routinely above 7. **Whether this is a gap depends on the
   reading of §3.6, which neither the statement nor the docstring fixes.** This re-derivation takes the
   chain-length reading (the four real products of a complex multiplication are parallel, contributing one
   rounding level), under which the constant is sound. Reported as a hypothesis the statement should name.
5. **`fp.underflow_scan`'s per-part threshold override** (fp.py:603) can lower the threshold below
   UNDERFLOW_THRESHOLD for an individual array, which would weaken the hypothesis Lemma 3 names as "an entry
   below 2⁻⁹⁰⁰". Exact witness at the contract level: `underflow_scan([("psi", array([2.0**-1000]), 2.0**-1020)])`
   returns `[]` — no finding — although the entry is far below 2⁻⁹⁰⁰. The call sites at variational.py:325–332
   are not in the material given, so whether any passes an override cannot be checked here. Reported as an
   observation that the next re-derivation of the call sites must close.
6. **`fp.ULP_MIN`'s addition at variational.py:444 is redundant.** `mul_up` already returns
   `nextafter(fl(r·r), +∞)` ≥ r², including when fl(r·r) underflows to 0 (then the result is 2⁻¹⁰⁷⁴ > 0 ≥ r² only
   if r² ≤ 2⁻¹⁰⁷⁴, which holds since fl(r·r) = 0 means r² < 2⁻¹⁰⁷⁵). Adding ULP_MIN gives 2⁻¹⁰⁷³, also an upper
   bound. **No violation**; slack, and defensible as belt-and-braces. Observation.
7. **`fp.mul_up` and `fp.div_up` on a zero or negative argument.** mul_up(0.0, 0.0) = 2⁻¹⁰⁷⁴ > 0: an upper bound,
   loose by one subnormal. mul_up(−2.0, 3.0) = nextafter(−6.0, +∞) = −6.0 + 2⁻⁵⁰·something > −6.0 ✓ (an upper
   bound on a negative product). div_up(a, 0.0) is +∞ or nan by IEEE; the docstring requires b ≠ 0 and `_temple`
   guarantees it through the check θ_hi < ρ_eff at variational.py:438/502, which makes `sub_down`(ρ_eff, θ_hi) > 0
   — **almost**: `sub_down` steps one ulp down from fl(ρ_eff − θ_hi), so if ρ_eff − θ_hi is the smallest positive
   subnormal 2⁻¹⁰⁷⁴, `sub_down` returns 0.0 and `div_up` divides by zero. Exact counterexample at the contract
   level: θ_hi = 2⁻¹⁰⁷⁴, ρ_eff = 2·2⁻¹⁰⁷⁴ = 2⁻¹⁰⁷³ satisfies θ_hi < ρ_eff, and sub_down(2⁻¹⁰⁷³, 2⁻¹⁰⁷⁴) =
   nextafter(2⁻¹⁰⁷⁴, −∞) = 0.0, so the correction is div_up(r², 0.0) = +∞ (for r² > 0). **+∞ is a valid upper
   bound on the correction**, making the V3 lower bound −∞, i.e. vacuous but not false. No violation; an
   observation at an extreme edge of the hypotheses that the statement does not exclude.
8. **`fp.abs_up`'s summing is for tightness, not safety, in Lemma 3's direction.** Unsummed stored moduli give a
   row contribution ≥ the summed one (triangle inequality), and â = fl(|H||ψ|) is used as an *upper* bound in E_N,
   so either is safe. Exact witness: a COO H storing 3 and −1 at one position represents 2; unsummed moduli give
   4 ≥ 2. Observation.

### Verdict

**`fp.U` (Lemma 3's 4u, Lemma 4's γ_M, `_temple`'s 8u step):** AGREES — exactly 2⁻⁵³.
**`fp.ULP_MIN` (`_temple`'s subnormal guard at variational.py:444):** AGREES — exactly the least positive
binary64, ≥ any subnormal rounding gap; redundant on top of `mul_up` (Finding 6) but never wrong.
**`fp.TINY_BOUND` (Lemma 3's e_N, e_D through `fp.exact_dot`):** AGREES — 2⁻⁹⁶⁶ ≥ 2⁻⁹⁶⁷ + 2⁻¹⁰⁷⁵, so it bounds
each product `_two_product_split` leaves out, as fp.py:894 and 837 state.
**`fp.mul_up` (`_temple`'s r²):** AGREES — `nextafter(fl(a·b), +∞)` ≥ a·b with no hypothesis beyond round to
nearest, including underflow to zero and negative products (Finding 7).
**`fp.div_up` (`_temple`'s correction, Lemma 5's quotient):** AGREES-WITH-REMARKS — ≥ a/b for b ≠ 0; the
denominator can be driven to exactly 0 by `sub_down` at the subnormal edge (Finding 7), which gives +∞ — a valid
upper bound, a vacuous V3, not a false one.
**`fp.modulus_up` (Lemma 3's \|ψ\|):** AGREES — exact for real floating input, ≥ \|z\| for complex by Lemma M,
stepped up for integers ≥ 2⁵³; the refusals at fp.py:293/306/308 are correct.
**`fp.abs_up` (Lemma 3's \|H\|):** AGREES — entrywise ≥ \|H\|, with the summing of repeated entries present
(fp.py:383–384); in Lemma 3's direction the summing affects tightness only (Finding 8).
**`fp.underflow_scan` (Lemma 3's recorded hypothesis, V1–V3's INCONCLUSIVE path):** AGREES-WITH-REMARKS — empty
exactly when every part's `tiny_nonzero` found nothing, relative to that helper's contract; the per-part threshold
override at fp.py:603 could weaken the 2⁻⁹⁰⁰ Lemma 3 names, and the call sites are not in the material given
(Finding 5).
**`fp.UNDERFLOW_THRESHOLD` (Lemma 3's 2⁻⁹⁰⁰):** AGREES — exact as a value and the default of `underflow_scan`.
**`fp._GUARD` (Lemma 3's E_N, E_D, r_stored; Lemma 4's up(γ_M); `_temple`):** AGREES-WITH-REMARKS — 1 + 8u exact,
> 6.99u of slack; its nonnegativity hypothesis at variational.py:348 needs θ̂ ∈ [θ_lo, θ_hi], a true step that
Lemma 3 leaves implicit (Finding 2).
**`fp.gamma` (Lemma 3's γ_{n+2}, γ_{w+1}; Lemma 4's γ_M):** AGREES-WITH-REMARKS — can fall ≤ 3u relative below
γ_n (Finding 1, exact counterexample at n = 3), and the shortfall acts in the wrong direction at all four sites;
the `up` of each site dominates it, so no bound of E-05 is affected.
**`fp.gamma_dot` (Lemma 3's γ̇_{w+2}; Lemma 4's g_j):** GAP — the real branch is Higham eq. 3.5 (up to Finding 1);
Lemma 4's complex M additionally needs 2γ_{n+4} ≤ γ_{2(n+4)}, true but unstated (Finding 3); and the complex
constant 2γ_{n+4} dominates the §3.6 bound under the chain-length reading but not under the real-operation-count
reading for n ≥ 7 (Finding 4). The statement names neither reading, so the complex constant is not established as
written, although it is sound under the reading this re-derivation takes.

**Verdict: GAP — eleven of the twelve newly named items do what Lemmas 3–5 and V1–V3 assume of them (with the
remarks on `fp.gamma`'s downward rounding, the +∞ at `div_up`'s subnormal edge, and `underflow_scan`'s per-part
override); `fp.gamma_dot` is not established as written, because Lemma 4's complex M needs the unstated step
2γ_{n+4} ≤ γ_{2(n+4)} and because the complex constant rests on a reading of Higham 2002 §3.6 that the statement
does not name.**

## Further re-derivation of the changes at 6d86436 and 06d6731 (content and mapped functions at 06d6731)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof of the changed Lemma 3 (i), Lemma 4 and the H-cdot paragraph was given and is re-derived here from the
hypotheses. UNVERIFIED (D-12).

### Proofs

**Changed part 1: hypothesis H-cdot, as stated in the paragraph after Lemma 4.** The statement is word for word
the one C-07b carries, and the re-derivation of its chain is the same; it is repeated here only in outline, with
the two inequalities checked independently for this document's index ranges.

*Derivation of the accumulated error.* Under H-cdot, m complex terms t_k = x_k y_k are each formed and rounded
(relative error ≤ √2γ₂) and then combined by m − 1 complex additions (relative error ≤ u each). Every term passes
through at most m − 1 additions, so the computed sum ŝ obeys
|ŝ − Σ t_k| ≤ ((1 + √2γ₂)(1 + u)^{m−1} − 1) Σ |x_k||y_k| ≤ ((1 + √2γ₂)(1 + γ_{m−1}) − 1) Σ |x_k||y_k|
by (1 + u)^{m−1} ≤ 1 + γ_{m−1}. ✓

*(1 + √2γ₂)(1 + γ_{m−1}) − 1 ≤ √2γ_{m+1}.* Expanding, the left side is √2γ₂ + γ_{m−1} + √2γ₂γ_{m−1}. Since
γ_{m+1} − γ₂ = (m − 1)u/((1 − (m+1)u)(1 − 2u)) ≥ γ_{m−1} for (m + 1)u ≤ 2, we have
√2γ_{m+1} ≥ √2γ₂ + √2γ_{m−1} = √2γ₂ + γ_{m−1} + (√2 − 1)γ_{m−1}, so the claim reduces to
√2γ₂γ_{m−1} ≤ (√2 − 1)γ_{m−1}, i.e. √2γ₂ ≤ √2 − 1. With γ₂ = 2u/(1 − 2u) and u = 2⁻⁵³ the left side is about
3.14·10⁻¹⁶ against 0.4142: **holds, with about fifteen orders of magnitude of margin**, for every m with
(m + 1)u < 1. ✓ (The statement cites Lemma 3.3 for this; Lemma 3.3 composes γ's, not √2γ's, so the reduction above
is the actual step — recorded under Findings.)

*√2γ_{m+1} ≤ 2γ_{m+4}.* γ_n is increasing in n on nu < 1, so γ_{m+1} ≤ γ_{m+4}, and √2 < 2. ✓ Margin: a factor
√2 beyond the index shift.

*Chain complete:* the accumulated error of a complex inner product of m terms is at most
`gamma_dot`(m, True) = 2γ_{m+4} times Σ|x_k||y_k|, for every m with (m + 4)u < 1/2. ✓

**Changed part 2: Lemma 3 (i), the numerator.** The changed text asserts |ŷ − Hψ| ≤ γ̇_w |H||ψ| entrywise, citing
Higham eq. (3.5) for real data and "the complex constant of `gamma_dot` dominates the √2γ_{w+1} of §3.6 under
hypothesis H-cdot below". Check both halves.

*The index.* Each entry of ŷ = fl(Hψ) is an inner product of at most w terms, w the largest number of nonzeros in
a row of H. Real data: eq. (3.5) gives γ_w for w products and w − 1 additions. ✓ Complex data: by the chain above
with m = w, the error is at most √2γ_{w+1} times Σ_k |h_ik||ψ_k|, and `gamma_dot`(w, True) = 2γ_{w+4} ≥
√2γ_{w+1} by the second inequality. **So γ̇_w as the code computes it does dominate √2γ_{w+1}, exactly as the
statement says.** ✓ The statement's phrase "the √2γ_{w+1} of §3.6" is the m = w instance of the chain; it is
consistent with C-07b's "√2γ_{m+1}" with m the term count.

*The remaining steps of (i).* |⟨ψ, Hψ − ŷ⟩| ≤ |ψ|ᵀ|Hψ − ŷ| ≤ |ψ|ᵀ γ̇_w |H||ψ| by Cauchy–Schwarz componentwise
(in fact by the triangle inequality on the sum). ✓ The computed â = fl(|H||ψ|) has nonnegative entries, each an
inner product of at most w nonnegative terms, so â ≥ (1 − γ_w)|H||ψ| and |H||ψ| ≤ â/(1 − γ_w) ≤ â/(1 − γ_{w+1})
(the second since γ_w ≤ γ_{w+1} makes the divisor smaller, the quotient larger — direction correct). ✓
The computed fl(|ψ|ᵀâ) of nonnegative numbers satisfies |ψ|ᵀâ ≤ fl(|ψ|ᵀâ)/(1 − γ_n). The statement then claims
1/(1 − γ_n) = 1 + nu/(1 − 2nu) ≤ 1 + γ_{n+2}. Verify the identity: 1/(1 − γ_n) = 1/(1 − nu/(1 − nu)) =
(1 − nu)/(1 − 2nu) = 1 + nu/(1 − 2nu). ✓ And nu/(1 − 2nu) ≤ (n+2)u/(1 − (n+2)u) = γ_{n+2} iff
nu(1 − (n+2)u) ≤ (n+2)u(1 − 2nu) iff n − n(n+2)u ≤ n + 2 − 2n(n+2)u iff n(n+2)u ≤ 2 + 2n(n+2)u − ... — more
directly, γ_{n+2} − nu/(1 − 2nu) = (n+2)u/(1 − (n+2)u) − nu/(1 − 2nu); at nu < 1/2 both denominators are
positive and the numerator of the difference is u[(n+2)(1 − 2nu) − n(1 − (n+2)u)] = u[n + 2 − 2n(n+2)u − n +
n(n+2)u] = u[2 − n(n+2)u], which is nonnegative iff n(n+2)u ≤ 2. **This is a hypothesis the statement does not
name**: for n(n+2)u > 2, i.e. n ≳ √(2/u) = 2^{27} ≈ 1.34·10⁸, the claimed inequality fails. Since n is the
dimension of ψ and the code's SIZE_LIMIT is 2²² (variational.py:130–132) and `norm2_upper`'s guard range is 2²⁶,
the hypothesis holds in every admissible run: at n = 2²⁶, n(n+2)u ≈ 2⁵²·2⁻⁵³ = 0.5 ≤ 2. ✓ Recorded as a missing
hypothesis with the exact threshold. The final assembly, γ̇_w ≤ γ̇_{w+2} (monotonicity in both branches) and the
sum E_N = e_N + γ̇_{w+2} fl(|ψ|ᵀâ)(1 + γ_{n+2})/(1 − γ_{w+1}), is direct. ✓

*The guard.* The statement counts four roundings (product, product, division, sum) and claims (1 + u)⁴ ≤ 1 + 8u.
(1 + u)⁴ = 1 + 4u + 6u² + 4u³ + u⁴ ≤ 1 + 4.01u for u = 2⁻⁵³, well under 1 + 8u; and `up` delivers at least
(1 + 8u)(1 − u) = 1 + 7u − 8u² ≥ 1 + 6.99u after its own rounding, so the margin is ≥ 2.98u. ✓

**Changed part 3: Lemma 4.** The induction is on j with P_j = |A⁽¹⁾|⋯|A⁽ʲ⁾| and the claim |T̂_j − T_j| ≤ c_j P_j,
c₁ = 0.

*Base.* T̂₁ = A⁽¹⁾[0] is stored, not computed, so |T̂₁ − T₁| = 0 = c₁P₁. ✓

*Step.* Each entry of fl(T̂_{j−1}A⁽ʲ⁾) is an inner product of D_{j−1} stored numbers, so
fl(T̂_{j−1}A⁽ʲ⁾) = T̂_{j−1}A⁽ʲ⁾ + F with |F| ≤ g_j|T̂_{j−1}||A⁽ʲ⁾|, g_j = γ̇_{D_{j−1}} — real data by eq. (3.5),
complex data by the H-cdot chain with m = D_{j−1} and `gamma_dot`(D_{j−1}, True) = 2γ_{D_{j−1}+4} ≥
√2γ_{D_{j−1}+1}. ✓ Then
|T̂_j − T_j| ≤ |T̂_{j−1}A⁽ʲ⁾ − T_{j−1}A⁽ʲ⁾| + |F| ≤ |T̂_{j−1} − T_{j−1}||A⁽ʲ⁾| + g_j(|T_{j−1}| + |T̂_{j−1} −
T_{j−1}|)|A⁽ʲ⁾| ≤ (c_{j−1} + g_j(1 + c_{j−1}))P_j, using |T_{j−1}| ≤ P_{j−1} (induction, entrywise) and
|T_{j−1}||A⁽ʲ⁾| ≤ P_j. And c_{j−1} + g_j(1 + c_{j−1}) = (1 + c_{j−1})(1 + g_j) − 1. ✓ So
c_L = ∏_{j=2}^{L}(1 + g_j) − 1, as Lemma 4 states.

*The real composition.* By Higham Lemma 3.3, ∏(1 + γ_{a_j}) ≤ 1 + γ_{Σa_j}, so with a_j = D_{j−1},
c_L ≤ γ_M with M = Σ_{j≥2} D_{j−1}. ✓ matching Lemma 4's real M.

*The complex composition — the step this leg previously flagged as unstated.* The statement now supplies it:
1 + 2γ_{a+4} ≤ (1 + γ_{a+4})² ≤ 1 + γ_{2(a+4)}. First inequality: (1 + γ)² = 1 + 2γ + γ² ≥ 1 + 2γ. ✓ Second:
Lemma 3.3 with both indices a + 4. ✓ Hence each complex factor 1 + g_j = 1 + 2γ_{D_{j−1}+4} is dominated by
1 + γ_{2(D_{j−1}+4)}, and composing, c_L ≤ γ_M with M = Σ_{j≥2} 2(D_{j−1} + 4). ✓ **The step is now stated and is
correct; the earlier remark is answered.** The re-derivation notes it also holds in the direct form
2γ_{a+4} ≤ γ_{2(a+4)}, which follows from γ_{2m} − 2γ_m = 2m²u²/((1 − 2mu)(1 − mu)) ≥ 0.

*P̂ and the divisor.* P̂ is computed from nonnegative numbers with D_{j−1} terms per step, so
P_L ≤ P̂/∏(1 − γ_{D_{j−1}}) ≤ P̂/(1 − γ_M) — the second step because ∏(1 − γ_{a_j}) ≥ 1 − γ_{Σa_j} (equivalently
1/∏(1 − γ_{a_j}) ≤ 1/(1 − γ_{Σa_j}), the standard companion of Lemma 3.3). ✓ The statement's parenthesis "the
real P̂ needs only the real constants, so M overstates there" is correct and in the safe direction: using the
complex M for a real P̂ makes the divisor smaller and the bound larger. ✓

*The five roundings.* γ_M = Mu/(1 − Mu) computed with two roundings (Mu exact — **this needs M·u to be exactly
representable, i.e. M a modest integer and u a power of two, which holds since M is an integer below 2⁵³ and
multiplication by 2⁻⁵³ is exact**), 1 − γ_M one, the division one, the product one: five. (1 + u)⁵ − 1 < 5.01u,
against `up`'s ≥ 6.99u, and the statement additionally invokes the (1 + 8u) inside `norm2_upper`. ✓ The claim
(1 + u)⁵ ≤ (1 + 8u) is immediate. ✓

*The conclusion.* ‖ψ̂ − ψ‖₂ ≤ ‖c_L P_L[:, 0]‖₂ ≤ ‖γ_M P_L[:, 0]‖₂ ≤ `norm2_upper`(computed entrywise bound). ✓
The last inequality holds because the computed entrywise bound is up(γ_M)·P̂/(1 − γ_M) ≥ γ_M P_L entrywise by the
two steps above, and `norm2_upper` bounds the 2-norm of the stored vector. ✓

**Changed part 4: every complex use of `gamma_dot` in Lemmas 3–4, and the status of the earlier GAP.** Enumerated:

1. *Lemma 3 (i), γ̇_w in |ŷ − Hψ| ≤ γ̇_w|H||ψ|*: a complex inner product of a matrix row against ψ, m = w.
   Covered by H-cdot. ✓
2. *Lemma 3 (i), γ̇_{w+2} in E_N*: the same constant after the monotone step γ̇_w ≤ γ̇_{w+2}. ✓
3. *Lemma 3 (i), γ_w, γ_{w+1}, γ_n, γ_{n+2}*: all applied to **nonnegative real** quantities (â, |ψ|ᵀâ), so the
   real branch; H-cdot not needed. ✓
4. *Lemma 3 (ii)–(iv)*: `exact_dot` for N̂, D̂ (TwoProduct and a correctly rounded sum — **not** `gamma_dot`,
   hence outside H-cdot), the four corner quotients, the 4u outward step, the residual from `enclosure.residuals`.
   Of these only `residuals` carries a γ̇, through the adapter's width; that is the Theorem 1-fl accounting of
   another document and is reached here unchanged. ✓
5. *Lemma 4, g_j = γ̇_{D_{j−1}}*: a complex inner product of length D_{j−1}, covered by H-cdot with m = D_{j−1}. ✓
6. *Lemma 5*: `norm2_upper`, `norm2_lower` and the adapter's norm bound; no complex inner-product constant of its
   own. ✓

**Every complex use of `gamma_dot` in Lemmas 3–4 is an inner product of the form H-cdot describes.** The earlier
GAP recorded two reasons: the unstated step 2γ_{n+4} ≤ γ_{2(n+4)} (now stated, in the equivalent squared form,
and correct) and the unnamed reading of §3.6 (now named by H-cdot, with the chain derived and the alternative
excluded). **Both are answered; the GAP is resolved.**

### Findings

1. **The step 1/(1 − γ_n) ≤ 1 + γ_{n+2} needs n(n+2)u ≤ 2, which the statement does not name.** The exact
   threshold: γ_{n+2} − nu/(1 − 2nu) has numerator u[2 − n(n+2)u], so the inequality **fails** as soon as
   n(n+2)u > 2, i.e. n > √(2/u) − 1 = 2^{27} − 1 = 134 217 727. Exact instance outside the hypotheses: at
   n = 2²⁸ = 268 435 456 and u = 2⁻⁵³, n(n+2)u = 2⁵⁶·2⁻⁵³ + 2²⁹·2⁻⁵³ = 8 + 2⁻²⁴ > 2, so 1/(1 − γ_n) >
   1 + γ_{n+2} and E_N would be **below** the quantity it must bound. This is unreachable in the code — the MPS
   path refuses above 2²² (variational.py:130–132) and `norm2_upper` refuses above 2²⁶ — so no run can reach it,
   but the hypothesis belongs in the statement. Counterexample: none inside the hypotheses; the instance above is
   exact and lies outside them.
2. **"Mu is exact" in Lemma 4 is a hypothesis about M.** The product M·u is exact precisely when M is an integer
   representable in binary64 (|M| < 2⁵³) — multiplication by the power of two 2⁻⁵³ is then exact barring
   underflow, and M ≥ 1 keeps it normal. Since M = Σ_{j≥2} 2(D_{j−1} + 4) with the contraction bounded by
   SIZE_LIMIT 2²², M stays far below 2⁵³. Counterexample: none inside the hypotheses.
3. **The first inequality of H-cdot is not an application of Lemma 3.3.** As in C-07b: (1 + √2γ₂)(1 + γ_{m−1}) − 1
   ≤ √2γ_{m+1} needs √2γ₂ ≤ √2 − 1 beyond the composition lemma. The margin at u = 2⁻⁵³ is a factor ≈ 1.3·10¹⁵.
   Counterexample: none.
4. **H-cdot is an assumption about the linked kernels that nothing in the package checks.** Identical in substance
   to the C-07b finding: a kernel accumulating the real products of different terms in one running sum has
   constant √2γ_{2m}, and 2γ_{m+4} ≥ √2γ_{2m} fails from m = 10. For E-05 the relevant m are w (the row width of
   H, Lemma 3) and D_{j−1} (the bond dimension, Lemma 4), both routinely ≥ 10: a bond dimension of 32 gives
   2γ_{36} = 72u/(1 − 36u) against √2γ_{64} = 90.5u/(1 − 64u), so the available constant would be short by about
   a quarter. Recorded in prose only; not in the record's hypothesis list beside `declared_gap`. Counterexample:
   none inside the hypotheses; the figures above are exact for a build outside them.
5. **Lemma 3 (ii)–(iv) and Lemma 5 do not rest on H-cdot.** `exact_dot` uses TwoProduct and a correctly rounded
   sum, so the numerator and denominator enclosures are immune to the kernel question; only the |H||ψ| term of
   (i) and Lemma 4's contraction need it. Worth stating in the document, since H-cdot is introduced after Lemma 4
   and a reader may take it to govern all of Lemma 3. Counterexample: none.
6. **The previously flagged unstated step is now stated and correct.** 1 + 2γ_{a+4} ≤ (1 + γ_{a+4})² ≤
   1 + γ_{2(a+4)}: the first by (1 + γ)² = 1 + 2γ + γ² ≥ 1 + 2γ, the second by Lemma 3.3 with equal indices. The
   direct form 2γ_m ≤ γ_{2m} also holds, with difference 2m²u²/((1 − 2mu)(1 − mu)). Counterexample: none.

### Verdict

**H-cdot's inequality chain (1 + √2γ₂)(1 + γ_{m−1}) − 1 ≤ √2γ_{m+1} ≤ 2γ_{m+4}:** AGREES — established from
H-cdot alone for every m with (m + 4)u < 1/2; the first inequality needs √2γ₂ ≤ √2 − 1 beyond the cited Lemma 3.3
(Finding 3), which holds by fifteen orders of magnitude at u = 2⁻⁵³.
**Lemma 3 (i), the numerator and the complex constant:** AGREES-WITH-REMARKS — γ̇_w dominates the √2γ_{w+1} of
§3.6 under H-cdot, the nonnegative-divisor steps are in the safe direction, and the four-rounding guard account
is correct; the step 1/(1 − γ_n) ≤ 1 + γ_{n+2} carries the unstated hypothesis n(n+2)u ≤ 2, i.e. n ≤ 2²⁷ − 1
(Finding 1), satisfied by the code's own limits.
**Lemma 4, the induction, the complex M and the five roundings:** AGREES — the base and step give
c_L = ∏(1 + g_j) − 1, the now-stated chain 1 + 2γ_{a+4} ≤ (1 + γ_{a+4})² ≤ 1 + γ_{2(a+4)} yields
M = Σ 2(D_{j−1} + 4) for complex data (Finding 6), the divisor step ∏(1 − γ_{a_j}) ≥ 1 − γ_M is the standard
companion of Lemma 3.3, and (1 + u)⁵ ≤ 1 + 8u covers the five roundings; "Mu is exact" holds for every M the
code admits (Finding 2).
**Coverage of every complex `gamma_dot` use in Lemmas 3–4:** AGREES-WITH-REMARKS — the two uses (γ̇_w in Lemma 3,
g_j in Lemma 4) are inner products of the form H-cdot describes; `exact_dot` and Lemma 5 rest on none of it
(Finding 5).
**Resolution of the earlier GAP on `fp.gamma_dot`'s complex constant:** AGREES — both grounds of the GAP are
answered: the composition step is now stated and correct, and the §3.6 reading is named, derived and its
alternative excluded.

**Verdict: AGREES-WITH-REMARKS — H-cdot yields the stated chain, Lemma 3 (i) and Lemma 4 use it correctly in
every complex branch, and the earlier GAP is resolved; the remarks are the unstated hypothesis n(n+2)u ≤ 2 of
the step 1/(1 − γ_n) ≤ 1 + γ_{n+2} (exact threshold n = 2²⁷, unreachable under the code's size limits), the
prose-only status of H-cdot as an assumption about the linked kernels (short by about a quarter at bond
dimension 32 for a kernel outside it), and that `exact_dot` and Lemma 5 do not rest on H-cdot at all.**

## Further re-derivation of the merged changes: certify.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, for E-05, only the twelve changed module-level items of `certify_ed/certify.py` between
1e0fff0 and 3cd2d34, and every statement or step of E-05 that uses them. The statements of
`docs/proofs/appA_model-shift.md` (Lemmas A1′–A3′) are cited results named in E-05's notation paragraph
("σ ≥ ‖H_ref − H_spec‖₂ the model shift (`certify._builder_shift`, `docs/proofs/appA_model-shift.md`)") and are
used only as stated.

### Items E-05 uses

E-05 names `certify._builder_shift` in its notation paragraph and at section 3 ("Model shift σ:
`certify._builder_shift` at line 267"). Of the twelve changed items, E-05 uses exactly one in a statement or
step:

* `_builder_shift` — the value σ of Lemma 3's last paragraph, of V1's "+σ", of V2's
  [θ_lo − r_stored − σ, θ_hi + r_stored + σ], and of V3's ρ_eff = ρ − σ and the final "− σ".

`check_model_fidelity` is not named by E-05. The remaining items —
`Claim.__post_init__`, `_NORMAL_MIN`, `_NOT_HERMITIAN_ACTION`, `_builder_underflow_terms`, `_certify`,
`_check_model_fidelity`, `check_model_fidelity`, `_declared_drop`, `_declared_model_crosses`, `_pair_record`,
`_spec_not_hermitian` — are used by no statement and no step of E-05, with two qualifications: `_NORMAL_MIN`
and `_builder_underflow_terms` enter the value σ, and `_certify` produces the certificate from which
`gap_from_certificate` reads ρ for V3's CERTIFIED status.

## Proofs

**σ from the changed `_builder_shift`.** E-05's statements use σ in four places, all of which require σ to be
an upper bound on ‖H_ref − H_spec‖₂, and one of which (the Hermitian-part remark of Lemma 3) requires more:
"For a spec (model shift σ) the stored H_ref need not be Hermitian (its floating-point build is Hermitian only
up to rounding); θ above is then Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ … The statements are about the Hermitian H_spec:
λ₁(H_spec) ≤ θ_hi + σ; …". For that paragraph the quantity that must be bounded is the distance from the
*non-Hermitian* stored H_ref to the Hermitian H_spec, since the Rayleigh quotient is taken with H_ref and the
eigenvalue statement with H_spec. The old docstring promised only ‖H_ref − H_spec‖₂; the new one promises both
that and ‖hermitian_part(H_ref) − H_spec‖₂. The first is what E-05 needs and it is still promised, so no E-05
step loses its hypothesis; the second is extra and is used by other callers. Recorded as a strengthening.

The body's correctness in direction, as needed for σ:

* Early return `0.0` extended to `all(c == 0 …)`. Exact, as argued for the other documents: every build
  contribution has a factor equal to the binary64 0 and is exactly 0, so H_ref = H_spec = 0 and σ = 0 is the
  exact shift. V1 then reads λ₁(H_spec) ≤ θ_hi + 0, V2 the unshifted interval, V3 ρ_eff = ρ. All correct for
  the zero operator (whose only eigenvalue is 0 with multiplicity n), and the `add_up`/`sub_down` steps of
  variational.py with σ = 0 are exact.
* First branch (normal `rc`, X and E inside the downward-rounded slack): bit-identical to 3.3.1's value
  `up(g·√(row·col)/(1 − gamma(width))·(1 + 4U))`, now with a nan mapped to +inf. The nan map is a strict
  improvement: at 1e0fff0 a nan σ would reach `add_up(r_stored, σ)` at variational.py 388 and
  `sub_down(ρ, σ)` at 499, and nan comparisons are False, so `θ_hi < ρ_eff` at 502 would be False and V3
  INCONCLUSIVE (safe by accident), but V1's `add_up(θ_hi, σ)` at 389–390 would produce a nan "upper bound",
  which bounds nothing. At 3cd2d34 σ = +inf, V1's bound is +inf (true), V2's interval is the whole line (true),
  and V3's check `θ_hi < ρ_eff = sub_down(ρ, inf) = −inf` is False, so V3 is INCONCLUSIVE and never a bound.
  Every outcome is a true statement.
* Second branch: `nu = width·U` exact and below 1/2 (for any width a spec can present, F4 of this leg's E-04
  section records the implied hypothesis `width < 2⁵²`); `1 − nu` exact; `g_up = div_up(nu, 1 − nu)` ≥ γ_W;
  `G = div_up(g_up, sub_down(1.0, g_up))` ≥ γ_W/(1 − γ_W), the denominator rounded down making the quotient
  larger; `s_r = nextafter(√(add_up(row, X)), inf)` ≥ √(row + X) and likewise `s_c`;
  `val = add_up(mul_up(G, mul_up(s_r, s_c)), E)` ≥ the quantity of Lemma A3′; a nan mapped to +inf. So σ is an
  upper bound in every branch.
* Guard tested with `mul_down`, i.e. with an under-stated admissible slack, so a borderline case takes the
  explicitly additive branch. Safe direction.

**V1 with the changed σ.** `λ₁(H_spec) ≤ θ_hi + σ` is proved from Lemma 1 applied to H_spec plus Weyl: for any
Hermitian H_spec and any ψ ≠ 0, λ₁(H_spec) ≤ ⟨ψ, H_specψ⟩/⟨ψ, ψ⟩ ≤ Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ + ‖H_spec − H_ref‖₂ ≤
θ_hi + σ, where the middle step uses |⟨ψ, (H_spec − H_ref)ψ⟩| ≤ ‖H_spec − H_ref‖₂‖ψ‖² and that the real part of
a complex number is at most its modulus. The hypotheses are: H_spec Hermitian, σ ≥ ‖H_ref − H_spec‖₂, θ_hi the
upper end of the enclosure of Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ (Lemma 3 (i)–(iv)). Both of the first two are unaffected by
the change except that σ may now be +inf where it was nan, which makes the bound trivially true. The code path
(line 389–390: `add_up` with σ, then one `nextafter` outward) is unchanged, and `add_up(θ_hi, inf) = inf`.
Same constants.

**V2.** "some eigenvalue of H_spec lies in [θ_lo − r_stored − σ, θ_hi + r_stored + σ]" follows from Lemma 2
applied to H_spec with the trial vector ψ: some λ_j(H_spec) satisfies |λ_j(H_spec) − θ(H_spec)| ≤ r(H_spec),
together with |θ(H_spec) − θ(H_ref)| ≤ σ and |r(H_spec) − r(H_ref)| ≤ σ (both from
‖H_spec − H_ref‖₂ ≤ σ and ‖(H_spec − H_ref)ψ‖/‖ψ‖ ≤ σ). The code forms r = `add_up(r_stored, σ)` at 388 and the
interval at 440 with `sub_down`/`add_up`. With σ = +inf the interval is (−inf, +inf), which contains an
eigenvalue vacuously. Same constants.

**V3 and ρ_eff.** The statement is: if θ_hi < ρ − σ with ρ ≤ λ₂(H_spec), then
λ₁(H_spec) ≥ θ_lo − r²/(ρ − σ − θ_hi) − σ for any r ≥ r_stored + σ. The code computes
`ρ_eff = sub_down(ρ, σ)` (499) ≤ ρ − σ, tests `θ_hi < ρ_eff` (502), forms r² upward (plus ULP_MIN for a
subnormal product), the correction `div_up(r², sub_down(ρ_eff, θ_hi))` (508–509) — denominator rounded down,
hence the correction larger — `lower = sub_down(θ_lo, correction)`, then `− σ` (511–512) and the relative 8u
step away from zero (513). Every direction is as the statement requires. The change touches this only through
σ: a +inf σ makes `ρ_eff = −inf`, the test False and the statement INCONCLUSIVE, never a bound; this is the
safe outcome and replaces the 1e0fff0 behaviour in which a nan σ also made the test False but left V1's bound
a nan. Same constants.

**V3's CERTIFIED status and `_certify`.** `gap_from_certificate` (168–217) reads ρ from a certificate of a
'lowest' claim on the same operator: the second smallest lower endpoint of its S2 enclosures when k ≥ 2, or
S3's `next_eigenvalue_lower_bound` when k = 1. Three changed behaviours of `_certify` touch this reading.

*(a) The exported radii.* `_shift = eps_shift if np.isfinite(eps_shift) else math.inf` (was `0.0`). The S2
enclosure ends that `gap_from_certificate` reads are formed from these radii. Under the old line, a certificate
whose S1 shift was not finite exported radii without any shift, so the "second smallest lower endpoint" was a
lower bound for an eigenvalue of H_ref, not of H_spec — and V3 would then have been CERTIFIED with a ρ that
need not satisfy ρ ≤ λ₂(H_spec), making the Temple bound unsound. Under the new line the radii are +inf, the
lower endpoints are −inf, and ρ = −inf: `ρ_eff = −inf`, the check `θ_hi < ρ_eff` is False, and V3 is
INCONCLUSIVE. This closes a genuine soundness hole on E-05's V3 route.

*(b) `model_shift = math.inf` for an INCONCLUSIVE S1 with a non-finite shift*, together with
`check_model_fidelity`'s conversion of a CERTIFIED S1 with a non-finite shift into exactly that record. These
are what make (a) reachable, and they also mean that a certificate produced from such a spec has no CERTIFIED
S2 accuracy statement (the new fail-safe at the S2 accuracy test rejects a non-finite shifted radius even
against `target = +inf`) and no CERTIFIED S3 (the new NONFINITE_BOUND branch). `gap_from_certificate`'s k = 1
path reads S3's `next_eigenvalue_lower_bound`; with S3 INCONCLUSIVE it finds no certified ρ and V3 falls to
CERTIFIED_UNDER_HYPOTHESIS with `declared_gap`, whose named hypothesis is exactly "ρ ≤ λ₂". Conservative.

*(c) `_builder_shift` called at variational.py 267 is the same function `_certify` uses*, so the σ E-05 forms
and the σ inside a certificate it reads agree. No step of E-05 depends on them being equal, but the record is
consistent.

**Lemma 4 and Lemma 5.** `state_from_mps` (101–149) and lines 355–369 use `fp.gamma`, `fp.gamma_dot`,
`norm2_upper`, `norm2_lower` and the adapter's norm bound; none is among the changed items. Lemma 4's constants
(M at 140, γ_M at 145, the entrywise bound at 146, e at 147) and Lemma 5's `dth` at 363 are untouched.

**The no-underflow scan.** `variational.py` 325–332 scans the state entries, the operator entries or norm bound
and σ, and makes V1–V3 INCONCLUSIVE with UNDERFLOW_RISK before any bound is formed. σ is one of the scanned
operands. With σ = +inf, `fp.underflow_scan` reports no entry below 2⁻⁹⁰⁰ for it (+inf is not small), so the
scan does not fire and the bounds are formed with σ = +inf, which is the behaviour analysed above (every V1–V3
outcome true, V3 INCONCLUSIVE). Recorded.

## Findings

**F1 (the export fix closes a soundness hole on V3).** At 1e0fff0, a certificate whose S1 model shift was not
finite exported radii with `_shift = 0.0`. `gap_from_certificate` would then read ρ as the second smallest
lower endpoint of unshifted S2 enclosures. Those endpoints bound eigenvalues of H_ref, not of H_spec, so the
hypothesis ρ ≤ λ₂(H_spec) of Proposition 1 could fail by up to ‖H_ref − H_spec‖₂, and V3 would have been
recorded CERTIFIED with a Temple bound λ₁(H_spec) ≥ θ_lo − r²/(ρ − σ − θ_hi) − σ that need not hold.
Exact instance of the old behaviour: a spec on two sites whose single coupling is 2¹⁰²³ (term `'zz'`,
spin-1/2). `_builder_shift` computes row = col = 2¹⁰²³·a with a > 0 the product of the stored |z| amplitudes,
so `rc = row*col` overflows to +inf and the 3.3.1 formula returns +inf. At 1e0fff0 S1 stayed CERTIFIED with
`model_shift_bound` = inf, `_certify` set `model_shift = inf`, `eps_shift = inf`, and
`_shift = 0.0` exported the unshifted radii; the certificate's S2 enclosures then bound eigenvalues of the
built H_ref only, while V3 would read ρ from them and apply it to H_spec. At 3cd2d34 the wrapper makes S1
INCONCLUSIVE with shift +inf, `model_shift = inf`, the exported radii +inf, ρ = −inf, and V3 INCONCLUSIVE.

**F2 (a nan σ became a nan V1 bound at 1e0fff0).** `_builder_shift` at 1e0fff0 returned
`up(g·√(row·col)/(1 − gamma(width))·(1 + 4U))` with no nan guard. A nan arises when `row·col` is inf·0, i.e.
when one of the two directional sums overflows while the other is 0 — possible for a non-symmetric |H|_abs,
which the docstring explicitly does not assume to be symmetric. Then σ = nan, variational.py 389–390 forms
`add_up(θ_hi, nan)` = nan and the V1 record holds a nan "upper bound on λ₁(H_spec)", which bounds nothing.
At 3cd2d34 the trailing `math.inf if math.isnan(val) else val` of both branches makes σ = +inf and the V1 bound
+inf, a true statement.
Exact instance (of the old behaviour): a one-site spec whose local space has a letter `o` with
shift_components giving a[0] = 2¹⁰²³ for the shift δ = +1 and no nonzero amplitude reachable in the other
direction, so that `abs_matvec(ones)` has max 0 at the row that `abs_rmatvec(ones)` overflows, or the mirror.
Any such spec makes `row*col` = 0·inf = nan. The point of the finding is the missing guard, which 3cd2d34
supplies.

**F3 (σ = +inf passes the no-underflow scan).** `fp.underflow_scan` of the operands at variational.py 325–332
includes σ; +inf is not below 2⁻⁹⁰⁰, so the scan does not fire and V1–V3 are formed with σ = +inf. The
outcomes are true (V1 and V2 trivially, V3 INCONCLUSIVE), so this is not a violation, but the record then
carries a CERTIFIED V1 whose numeric content is +inf. A reader who takes CERTIFIED as "informative" would be
misled; the statement is true.
Counterexample: none (no E-05 bound is below the exact quantity).

**F4 (the all-zero-couplings early return gives the exact σ = 0).** A spec every one of whose couplings is 0
yields H_ref = H_spec = 0; σ = 0 is exact, not merely an upper bound, and V1/V2/V3 then read the unshifted
statements. The old code reached row = col = 0 and returned `up(0.0)` = 0.0 as well, so this is a shortcut,
not a change in value.
Counterexample: none.

**F5 (ten changed items unused by E-05).** `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`,
`_builder_underflow_terms` (except through σ), `_check_model_fidelity`, `check_model_fidelity` (except through
(b) above), `_declared_drop`, `_declared_model_crosses`, `_pair_record`, `_spec_not_hermitian`, `_NORMAL_MIN`
(except through σ) and the S4/S7/S8 branches of `_certify` appear in no statement and no step of E-05.
In particular E-05's V1–V4 are about a trial state and a stored operator, not about quantum-number labels or
degeneracy counts.
Counterexample: none.

**F6 (`_spec_not_hermitian` strengthens a hypothesis E-05 states but does not test).** E-05's statements about
H_spec all presuppose H_spec Hermitian ("The statements are about the Hermitian H_spec"). At 1e0fff0 nothing in
S1 tested it; at 3cd2d34 `_check_model_fidelity` calls `_spec_not_hermitian` on the sector path and the
stored-reference path and makes S1 FAILED when the declared model is not Hermitian. `variational` calls
`certify._builder_shift` directly (line 267) and does not run S1, so E-05's own path still does not test the
hypothesis; it is recorded as a hypothesis of E-05, as the document states. The change improves the `certify`
route only.
Counterexample: none.

## Verdict

* `_builder_shift` (σ of the notation paragraph, of Lemma 3's last paragraph, of V1, V2 and V3; section 3,
  variational.py line 267): **AGREES** — every branch returns an upper bound on ‖H_ref − H_spec‖₂ with upward
  rounding throughout, the guard tested with downward-rounded slack, the new all-zero return exact, and the new
  nan→+inf map removing a nan σ that at 1e0fff0 produced a nan V1 "bound" (F2); the strengthened post-condition
  (Hermitian part as well) is extra for E-05.
* `_certify` (the certificate from which `gap_from_certificate` reads ρ for V3's CERTIFIED status):
  **AGREES-WITH-REMARKS** — the change from `_shift = 0.0` to `_shift = math.inf` for a non-finite shift closes
  a path on which V3 could have been CERTIFIED with a ρ that does not bound λ₂(H_spec) (F1); the new
  NONFINITE_BOUND statuses make `gap_from_certificate` find no certified ρ and V3 fall to
  CERTIFIED_UNDER_HYPOTHESIS, which names its hypothesis.
* `check_model_fidelity`, `_check_model_fidelity`: **AGREES-WITH-REMARKS** — not named by E-05, reached only
  through the certificate V3 reads.
* `_NORMAL_MIN`, `_builder_underflow_terms` (through σ): **AGREES** — upward-rounded constituents of σ.
* `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_declared_drop`, `_declared_model_crosses`, `_pair_record`,
  `_spec_not_hermitian`: **AGREES** — used by no statement and no step of E-05.

**Verdict: AGREES-WITH-REMARKS — σ remains an upper bound in every branch and no E-05 constant changes; the nan
guard and the +inf export remove two paths on which a V1 bound was a nan and a V3 ρ was read from unshifted
enclosures, and the remaining remarks concern records, not bounds.**

## Further re-derivation of the changes at 218ff9c (content and mapped functions at 218ff9c)

Not a human check. UNVERIFIED (D-12).

The change to E-05 is the added paragraph "**Complex data (Assumption C).**" at the end of section 1, with the
pointer to Assumption C of `labels_underflow.md` and, in addition, to hypothesis H-cdot of section 2. No
statement, constant or code mapping of E-05 is changed.

### Proofs

**Part 1 (the added hypothesis is what E-05's complex constants need).** E-05 certifies variational bounds: a
Rayleigh quotient θ = ψᴴHψ / ψᴴψ and the residual-based enclosures around it, with the producer-declared gap ρ or
a proved next-eigenvalue bound. The floating-point quantities are ψᴴHψ, ψᴴψ and ‖Hψ − θψ‖, each of which is an
inner product or a norm of complex vectors, and each of which carries a γ̇ of `fp.gamma_dot` with the index equal to
the number of terms (n, or the row width w of H, as applicable).

The re-derivation: for a complex inner product of k terms, the error in modulus is c_k Σ_j |a_j||b_j| with c_k
determined by the kernel's evaluation order. Orders (i) (each complex product formed and rounded, then summed in
any order, in blocks or not) and (ii) (four real accumulations combined at the end) give c_k ≤ √2γ_{k+1}; order
(iii) (one chain of 2k real products and sums per component) gives c_k = √2γ_{2k}. The package's constant is
γ̇_k = 2γ_{k+4} ≥ √2γ_{k+1}, so under orders (i) and (ii) every γ̇ of E-05 is a valid constant, and under order
(iii) it is not for k ≥ 10. Hence the added paragraph states exactly the hypothesis E-05's complex constants
require. For real data it is vacuous: c_k = γ_k = γ̇_k in any order, with or without FMA.

Two refinements specific to E-05. First, ψᴴψ and ‖v‖² are inner products of a vector with itself (or its own
conjugate), whose terms |ψ_j|² are **real** non-negative numbers; the complex-product hypothesis is needed only
for the formation of each |ψ_j|² = ψ_r² + ψ_i², which is two real products and one real sum, i.e. a real
computation, so Assumption C is not needed for the norms and the paragraph is harmless there. Second, θ itself is
a real quantity (H Hermitian), but it is computed as the real part of ψᴴHψ; the imaginary part is discarded, and
the error bound on the real part is at most the error bound on the modulus, so using the complex constant c_k is
safe (a bound on the modulus bounds each component). The hypothesis is therefore sufficient for every complex γ̇
in E-05 and is not needed for the real-arithmetic sub-computations.

**Part 2 (placement).** The paragraph sits at the end of section 1, immediately after the paragraph describing the
V1–V4 statuses and the producer-declared gap, and immediately before "## 2 Proof". E-05's γ̇ constants appear in
the section-1 statements (the enclosures V1–V3 carry them), so the hypothesis is stated where the statements use
it. The added reference "hypothesis H-cdot of section 2" asserts that section 2 carries a matching named
hypothesis; section 2 is not given to this leg and the authors' proof must not be reconstructed, so the pointer is
recorded as unchecked. What can be checked and is checked: the hypothesis needed by the section-1 statements is
exactly Assumption C, and it is now stated in section 1.

### Findings

**F1 (Assumption C is not needed for the norms).** `ψᴴψ`, `‖ψ‖` and `‖Hψ − θψ‖` are sums of the real non-negative
|ψ_j|², for which the real constant γ_k = γ̇_k applies in any evaluation order with no assumption (Higham, Lemma
3.1). The paragraph, being a hypothesis that is only invoked where a complex product of two different complex
numbers occurs, does not over-claim; it simply is not needed for those pieces. Counterexample: none.

**F2 (the real part of a complex inner product).** θ is obtained as Re(ψᴴHψ). A bound c_k Σ|a_j||b_j| on the
modulus of the error bounds its real part, so E-05's use of the complex constant for a real output is safe and
slack by at most √2 in the worst case. Exact instance of the slack: with a_j, b_j purely real, the modulus bound
carries the factor √2 that the two-component Minkowski step introduces, while the real-only computation would need
only γ_k; the overestimate is bounded by γ̇_k/γ_k = 2γ_{k+4}/γ_k = 2(k+4)(1 − ku)/(k(1 − (k+4)u)) ≥ 2 for every
k ≥ 1. Counterexample: none (the direction is safe).

**F3 (the pointer to H-cdot of section 2 is not checkable here).** The paragraph names "hypothesis H-cdot of
section 2". Section 2 is not given to this leg and must not be reconstructed from memory, so whether a hypothesis
with that label exists in section 2 and whether it coincides with Assumption C cannot be decided here. What is
decided: the hypothesis the section-1 statements require is Assumption C, exactly as quoted. Counterexample: none
(an unchecked pointer, not a false statement).

### Verdict

* Added hypothesis paragraph (Assumption C, with H-cdot, end of section 1): AGREES-WITH-REMARKS — the hypothesis
  is exactly c_k ≤ √2γ_{k+1} ≤ γ̇_k, which is what E-05's complex inner-product constants need, and it is placed
  in section 1 where the statements V1–V3 use it; the remarks are F1 and F2 (the hypothesis is not needed for the
  norms and is slack for a real output, both in the safe direction) and F3 (the pointer into section 2 is not
  checkable by this leg).

**Verdict: AGREES-WITH-REMARKS — the added hypothesis is exactly what E-05's complex γ̇ constants require and is
placed in section 1 where the statements use it; the remarks concern slack in the safe direction and one pointer
into a section not given to this leg.**

## Further re-derivation of the changes at 78eb202 (content and mapped functions at 78eb202)

Not a human check. UNVERIFIED (D-12).

The change to E-05 is a parenthesis added to the model-shift bullet of the code mapping: `certify._builder_shift`
at line 267 is now qualified "(with `certify._NORMAL_MIN`, the threshold of its branch test)", and the bullet is
re-wrapped over three lines. The remaining clauses of that bullet — the no-underflow scan at 325–332 over state
entries, operator entries or norm bound and σ, and the INCONCLUSIVE (UNDERFLOW_RISK) outcome at 334–341 before any
bound is formed — are unchanged, as are the neighbouring bullets.

### Proofs

**The named constant is the one the mapped function uses.** The bullet maps the model shift σ to
`certify._builder_shift`. That function reads exactly one module-level constant of `certify.py`, `_NORMAL_MIN =
2.0 ** -1022`, in its single branch test `rc >= _NORMAL_MIN` with `rc = row * col`; every other name it uses is
either imported from `fp` (`div_up`, `gamma`, `mul_down`, `mul_up`, `sub_down`, and `U`, `add_up`, `up` at module
scope of `certify`) or a local helper (`_builder_underflow_terms`, `SpecOperator`). The parenthesis's description,
"the threshold of its branch test", is therefore literally accurate: the constant appears in the branch test and
nowhere else in that function. The naming satisfies D-62's requirement that a module-level constant used by a
mapped function be named in the mapping.

**Its value is what the statements need.** E-05's V1–V3 enclosures carry σ as an additive model shift (the bullet
records σ in the no-underflow scan alongside the state and operator entries, and the previous leg's section
recorded that σ enters r = r_stored + σ at variational.py 388). What the statements need of `_builder_shift` is
that the number it returns is an upper bound on ‖H_ref − H_spec‖₂ for entries of any magnitude. The function has
two evaluations, and `_NORMAL_MIN` decides which one is used:

(a) When `rc = fl(row·col)` is at or above 2⁻¹⁰²² — and X, E lie inside the stated slack — the returned value is
`up(g * sqrt(row*col) / (1 - gamma(width)) * (1 + 4*U))`, the formula of 3.3.1 bit for bit, whose six roundings
(product, square root, product, 1 − γ, division, product) are absorbed by the factor (1 + 4u)(1 + 8u) that `up()`
supplies. Each of those six roundings is a relative perturbation of at most u only when its result is normal: in
the subnormal range the error of a product or a quotient is the absolute 2⁻¹⁰⁷⁵, for which no factor (1 + ku) is a
bound, the relative error 2⁻¹⁰⁷⁵/|result| being unbounded as the result tends to 0. The test `rc >= _NORMAL_MIN`
with `_NORMAL_MIN` the smallest positive normal binary64 number is exactly the condition that the first of the six
results is normal; and from √(rc) ≥ 2⁻⁵¹¹ the later intermediates stay normal as well, since the subsequent
factors are at least of order γ_W ≥ u and at most of order 1. So the value 2⁻¹⁰²² is the right threshold both in
kind and in magnitude: 2⁻¹⁰⁷⁴ (the subnormal minimum) would admit subnormal products into a branch whose accounting
is purely relative, and a value above 2⁻¹⁰²² would merely move cases to branch (b), which is safe.

(b) Otherwise every operation is taken one step outward explicitly: `g_up = div_up(nu, 1 - nu)` ≥ γ_W (with
`nu = width * U` exact and 1 − nu exact), `G = div_up(g_up, sub_down(1.0, g_up))` ≥ γ_W/(1 − γ_W), the two square
roots are stepped up by `nextafter(..., +∞)` after an upward `add_up(row, X)` and `add_up(col, X)`, the product is
`mul_up(G, mul_up(s_r, s_c))`, and the additive E is added with `add_up`. A nan becomes +∞. So the branch the
constant routes the non-normal cases into is the one with no reliance on slack, which is the safe direction.

Hence the parenthesis states a true and load-bearing fact: the hypothesis under which the bit-for-bit formula of
3.3.1 is a bound is fl(r̂ĉ) normal, and `_NORMAL_MIN` is the constant that tests it. Naming it makes that
hypothesis part of the mapping rather than a numeral inside the function.

**Nothing else in the mapping changed.** The diff replaces two lines by three. Clause by clause, before and after:
`certify._builder_shift` at line 267 (unchanged, with the parenthesis appended); "the no-underflow scan at 325–332
(state entries, operator entries or norm bound and σ)" (unchanged); "its findings make V1–V3 INCONCLUSIVE
(UNDERFLOW_RISK) before any bound is formed (334–341)" (unchanged). The adjacent bullets — Lemma 4 with
`state_from_mps` (101–149) and SIZE_LIMIT at 130–132, Lemma 5 at 355–369, V4 at 385–396 with
`scope.REASON_CODES`, and the 8a60887 bullet with `rayleigh_interval` at enclosure.py 815–862 — are untouched. No
line number, statement, constant or bound of E-05 moves, so the previous leg's verdict on E-05 stands.

### Findings

**F1 (the line number of `_builder_shift` is not re-checked by this leg).** The bullet keeps "line 267"; the
commit changes no line of `certify.py` that is shown here, but the body of `_builder_shift` given at 78eb202 is
quoted without its line numbers, so whether the definition still begins at 267 cannot be decided from what is
given. The constant's own position is likewise not given a line number in the bullet, which names it without one —
consistent with how `fp.U` and `fp._GUARD` are named elsewhere. Counterexample: none (an unchecked line number,
not a false statement).

**F2 (the parenthesis describes one use, and that is the only use).** "the threshold of its branch test" would be
incomplete if `_NORMAL_MIN` were also read elsewhere in `_builder_shift`; it is not — the function body contains
the identifier exactly once. Counterexample: none.

**F3 (the branch test compares the computed product, not the exact one).** `rc` is the rounded product of two
computed maxima, so the test decides on fl(row·col) rather than on the exact row·col. This is what branch (a)
needs, since the roundings it absorbs are roundings of computed quantities; a case whose exact product is just
below the normal minimum but whose computed product rounds up to it has its first intermediate normal by
construction. Exact instance at the boundary: row = col = 2⁻⁵¹¹ gives rc = 2⁻¹⁰²² = `_NORMAL_MIN` exactly, so the
test holds with equality and branch (a) is taken with the smallest normal first operand; one ulp lower in either
factor sends the case to the explicitly outward branch. Counterexample: none.

**F4 (σ's path through the scan is unchanged).** The bullet's later clauses place the no-underflow scan over σ and
the UNDERFLOW_RISK outcome before any bound is formed; the commit does not touch them, and the constant plays no
part in them. Counterexample: none.

### Verdict

* Added qualification "(with `certify._NORMAL_MIN`, the threshold of its branch test)": AGREES — `_NORMAL_MIN` is
  the only module-level constant `_builder_shift` reads, its single use is the branch test `rc >= _NORMAL_MIN`,
  and its value 2⁻¹⁰²² is exactly the normality threshold that the bit-for-bit branch's purely relative accounting
  requires, with the non-normal case routed to the branch whose every operation is taken one step outward; the
  rest of the bullet and of E-05's mapping is unchanged.

**Verdict: AGREES — `certify._NORMAL_MIN = 2⁻¹⁰²²` is the constant `_builder_shift` uses in its branch test and is
exactly the condition fl(r̂ĉ) normal that branch (a) of the shift bound needs, with no other change to E-05's
mapping.**

## Further re-derivation of the changes of review round 17b: Lemma 3 and the outward step of the Rayleigh corners (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, from the statement of E-05 (section 1), the code mapping (section 3), the quoted changed
passages of section 2 and the code of `enclosure.rayleigh_interval`, `fp.gamma`, `fp.gamma_dot` given with the
change: (1) the outward step of each corner of the Rayleigh-quotient interval by a relative 8u (4u before), and (2)
the changed content of Lemma 3 — the guard-and-spare-index argument of (i), the three-rounding count of (iii) with
|q − q̂| < 3.01u|q̂| and the 8u step — together with every statement and step of E-05 that uses them: Lemma 3
(ii)–(v), r_stored, V1, V2, V3 (Proposition 1 as used), and the places in section 3 that carry the corners
onwards. The author's proof (section 2) is not read; only the passages quoted in the diff are used, and they are
re-proved here rather than taken on their word.

Notation. u = 2⁻⁵³; binary64, round to nearest, ties to even; the standard model fl(a ∘ b) = (a ∘ b)(1 + δ),
|δ| ≤ u, for results that neither underflow nor overflow. γ_n = nu/(1 − nu) (as `fp.gamma` computes it, with the
guard nu < 1/2), γ̇_n = γ_n for real data and 2γ_{n+4} for complex data (as `fp.gamma_dot` computes it). w is the
operator width (the maximum number of nonzeros used in one output entry of the matrix–vector product), n = x.size.
`up` is the outward guard of `fp.up`; the statement records it as the relative guard (1 + 8u) applied once to a
nonnegative value.

Hypotheses used throughout and named where they are needed:

* H-model: the standard model above for every binary64 operation whose result is in the normal range.
* H-nounderflow: no entry of ψ or H, and no intermediate of the products named below, lies in the subnormal range;
  recorded by the statement and enforced upstream by `fp.underflow_scan` (entries below 2⁻⁹⁰⁰ ⇒ UNDERFLOW_RISK).
* H-guardrange: w ≤ 2²⁶ and n ≤ 2²⁶, checked by `check_guard_range` at the head of `rayleigh_interval`
  (`GuardRangeError` otherwise). This is what makes γ_{w+1}, γ_{n+2}, γ̇_{w+2} well defined and small.
* H-matvec: `adapter.matvec(x)` returns ŷ with |ŷ − Hψ| ≤ γ̇_w |H||ψ| entrywise (the componentwise matvec bound
  named in the docstring of `rayleigh_interval` and in Theorem 1's accounting). Assumed, not re-derived.
* H-absmatvec: `adapter.abs_matvec(x, xa)` returns â with â ≥ (1 − γ_w)·(|H||ψ|) entrywise, i.e.
  |H||ψ| ≤ â/(1 − γ_w) entrywise; it is a floating-point product of nonnegative data, so each entry carries at most
  the relative error γ_w downward. Assumed from the adapter's contract, not re-derived.
* H-modulus: `fp.modulus_up(x)` returns xa ≥ |ψ| entrywise (upper bounds on the moduli, also for complex data).
  Assumed from `fp_modulus-up`.
* H-exactdot: `fp.exact_dot(a, b)` returns (ŝ, e) with |ŝ − ⟨a, b⟩| ≤ e, e ≥ 0, e finite when ŝ is finite.
  Assumed from its contract as the statement quotes it.
* H-cdot (Assumption C of `labels_underflow.md`): for complex data each complex product is formed and rounded
  before it is added, so γ̇ of `fp.gamma_dot` applies. Named, not re-derived.
* H-residuals: `enclosure.residuals` returns rel_bound[0] = r̂ ≥ ‖Hψ − θ̂ψ‖/‖ψ‖ (`thm1_fp-accounting.md`).
  Assumed, not re-derived.

**Change (1): the outward step of 8u in `enclosure.rayleigh_interval`.** The code forms the four corner quotients
in binary64 from the four endpoint pairs and then steps the extremes outward:

    cands = [(num - num_err) / (den + den_err), (num - num_err) / den_lo,
             (num + num_err) / (den + den_err), (num + num_err) / den_lo]
    lo, hi = min(cands), max(cands)
    lo -= abs(lo) * 8 * U
    hi += abs(hi) * 8 * U

Write N̂ = num, E_N = num_err, D̂ = den, E_D = den_err, D̂_lo = den_lo = fl(D̂ − E_D) and let q be one of the four
exact corner values (N̂ ∓ E_N)/(D̂ ± E_D) and q̂ the corresponding computed candidate. Three operations stand
between them: the numerator sum or difference, the denominator sum (for the two corners with D̂ + E_D; for the two
with D̂_lo the denominator rounding has already happened when `den_lo` was formed, so it is the same count), and the
division. Under H-model and H-nounderflow each carries one relative error of modulus at most u:

    q̂ = ( (N̂ ∓ E_N)(1 + β) / ((D̂ ± E_D)(1 + α)) )(1 + δ),   |α|, |β|, |δ| ≤ u,

hence q = q̂(1 + α)/((1 + β)(1 + δ)) and also q̂ = q(1 + β)(1 + δ)/(1 + α). Therefore

    |q − q̂| ≤ ( (1 + u)/(1 − u)² − 1 )·|q̂|    and    |q − q̂| ≤ ( (1 + u)²/(1 − u) − 1 )·|q̂| ,

whichever orientation is taken; both factors are bounded by 3u/(1 − u)² < 3.0000000000000007u, so certainly
|q − q̂| < 3.01u|q̂|, which is the constant the changed text states. (The quoted sentence writes the relation with
the roles of α and β as above; the bound is symmetric to first order and both orientations give < 3.01u, so the
re-derivation does not depend on which of the two is meant.) The same bound therefore applies to lo = min q̂ and
hi = max q̂ relative to the corresponding exact corners: for every exact corner q there is a computed q̂ with
|q − q̂| < 3.01u|q̂|, and min over the computed values is at most min over the (3.01u-relatively close) exact
values pulled in by at most that factor; concretely, if q* is the smallest exact corner and q̂* its computed
partner, then lo ≤ q̂* and q* ≥ q̂*(1 − 3.01u) if q̂* > 0, q* ≥ q̂*(1 + 3.01u) if q̂* < 0. So it suffices to show
that the stepped value lo_step satisfies lo_step ≤ q̂(1 − 3.01u) when q̂ = lo > 0 and lo_step ≤ q̂(1 + 3.01u) when
q̂ = lo < 0, and symmetrically for hi.

Take lo > 0. The multiplication `abs(lo) * 8 * U` is exact: 8U = 2⁻⁵⁰ is a power of two, |lo| = lo, and scaling a
finite binary64 by a power of two is exact unless it underflows or overflows. Under H-nounderflow for this
intermediate (lo·2⁻⁵⁰ normal; see Finding F3 for the subnormal edge) the product is exactly 8u·lo. The subtraction
rounds once, so

    lo_step = fl(lo − 8u·lo) = lo(1 − 8u)(1 + ε),   |ε| ≤ u,

hence lo_step ≤ lo(1 − 8u)(1 + u) = lo(1 − 7u − 8u²) < lo(1 − 3.01u), because 7u + 8u² > 3.01u. The same algebra
with the opposite sign gives, for lo < 0, lo_step = lo(1 + 8u)(1 + ε) ≤ lo(1 + 8u)(1 − u) = lo(1 + 7u − 8u²)
< lo(1 + 3.01u) (recall lo < 0, so multiplying by a factor larger than 1 moves it down), i.e. the step is away
from zero as the statement requires. For lo = 0 the step leaves 0, and 0 is then both the computed and the exact
smallest corner only if the exact corner is 0 as well; if the exact corner is not 0 it has |q| ≤ 3.01u·0 = 0 by
the relation above, a contradiction, so q = 0 and the bound holds with equality. The upper end is symmetric:
hi_step = fl(hi + 8u|hi|) ≥ hi(1 + 8u)(1 − u) > hi(1 + 3.01u) for hi > 0 and ≥ hi(1 − 8u)(1 + u) < hi(1 − 3.01u)
in the sense of being larger than every exact corner for hi < 0.

So the stepped interval [lo_step, hi_step] contains every exact corner value, hence (by the monotonicity argument
of (iii) below) the whole exact range. The change from 4u to 8u is sound and, by the same computation with 4u,
the old constant gave lo(1 − 4u)(1 + u) = lo(1 − 3u − 4u²), which is below lo(1 − 3.01u) only by the second-order
term 4u² − 0.01u·… ; precisely, 3u + 4u² > 3.01u requires 4u² > 0.01u, i.e. u > 1/400, which is false. Hence with
4u the chain lo(1 − 4u)(1 + u) < lo(1 − 3.01u) fails: 1 − 3u − 4u² > 1 − 3.01u. The old step therefore did **not**
dominate the stated 3.01u margin, although it still dominated the exact first-order requirement 3u/(1 − u)² when
one keeps the exact factors — see Finding F1, where the old constant is examined and found to be sufficient only
under the sharper accounting, which is the content of the reviewer's remark that its margin "was of second order
only". The new constant 8u has margin 4u (first order) over 3.01u + u and is unconditionally safe.

**Change (2a): Lemma 3 (i), the numerator bound E_N, guard and spare indices.** The claim is

    |⟨ψ, Hψ⟩ − N̂| ≤ E_N = e_N + γ̇_{w+2}·fl(|ψ|ᵀâ)·(1 + γ_{n+2})/(1 − γ_{w+1}),  rounded up by the guard of `up`.

Exactly: ⟨ψ, Hψ⟩ − N̂ = (⟨ψ, Hψ⟩ − ⟨ψ, ŷ⟩) + (⟨ψ, ŷ⟩ − N̂) with ŷ = fl(Hψ). The second term is at most e_N by
H-exactdot. The first is |⟨ψ, Hψ − ŷ⟩| ≤ |ψ|ᵀ|Hψ − ŷ| ≤ γ̇_w·|ψ|ᵀ(|H||ψ|) by H-matvec and H-cdot. Now the code
does not have |H||ψ|; it has absAx_raw = â with |H||ψ| ≤ â/(1 − γ_w) by H-absmatvec, and it does not have |ψ|
either but xa ≥ |ψ| by H-modulus. Hence

    γ̇_w·|ψ|ᵀ(|H||ψ|) ≤ γ̇_w·xaᵀ(â/(1 − γ_w)) = γ̇_w/(1 − γ_w) · (xaᵀâ),

where xaᵀâ is the exact real inner product of two nonnegative vectors of length n. The code computes it in
floating point as `float(xa @ absAx)` with absAx = fl(â/(1 − γ_w computed as gw = γ_{w+1})); a float dot of n
nonnegative terms satisfies fl(s) ≥ s(1 − γ_n) — equivalently s ≤ fl(s)/(1 − γ_n) ≤ fl(s)(1 + γ_{n+2}), using
1/(1 − γ_n) = 1 + nu/(1 − 2nu) ≤ 1 + γ_{n+2} (valid whenever 2nu < 1, i.e. under H-guardrange). So

    |⟨ψ, Hψ⟩ − N̂| ≤ e_N + γ̇_w/(1 − γ_w)·fl(xaᵀ absAx)·(1 + γ_{n+2}).

The code uses γ̇_{w+2} in place of γ̇_w and divides by (1 − γ_{w+1}) in place of (1 − γ_w) — both are the spare
indices the changed text invokes. Monotonicity: γ is increasing in n on its domain, so γ_{w+1} ≥ γ_w, hence
1/(1 − γ_{w+1}) ≥ 1/(1 − γ_w); and γ̇_{w+2} ≥ γ̇_w for both the real branch (γ increasing) and the complex branch
(2γ_{(w+2)+4} ≥ 2γ_{w+4}). So the quantity the code forms dominates the required one **before** rounding.

The changed text then says that the guard (1 + 8u) of `up` covers the four roundings of the *last line* — the two
products, the rounding of 1 + γ_{n+2}, and the sum — while "the other roundings of the line (the division of each
entry of â by the rounded 1 − γ_{w+1}, two roundings, and the rounding to nearest of γ_{w+1} and of γ̇_{w+2} by
`fp.gamma` and `fp.gamma_dot`) are carried by the spare indices". Re-deriving both halves:

*Guarded half.* In exact real arithmetic, let S = fl(xa @ absAx) (one value, already a float), G = γ̇_{w+2} as
stored, C = fl(1 + γ_{n+2}), and the code evaluates `up(num_e + G*S*C)`. Starting from the exactly needed value
V := e_N + γ̇_w·S_true·(1 + γ_{n+2})/(1 − γ_w) — where S_true ≥ the exact xaᵀ(â/(1 − γ_w)) is already accounted
above — the floating-point evaluation of `num_e + gdw * float(xa @ absAx) * (1 + gamma(x.size + 2))` performs:
one multiplication G·S, one multiplication (G·S)·C, one addition with num_e, and the rounding of C = fl(1 + γ_{n+2}).
That is four roundings to nearest, each a factor (1 + δ_i) with |δ_i| ≤ u, so the computed value is at least
(1 − u)⁴ times the exact value of the same expression; `up(t) = t·(1 + 8u)` rounded upward restores it, since
(1 + 8u)(1 − u)⁴ ≥ (1 + 8u)(1 − 4u) = 1 + 4u − 32u² > 1. The statement's phrasing "(1 + u)⁴ ≤ 1 + 8u" is the
same inequality read in the other direction and is correct: (1 + u)⁴ = 1 + 4u + 6u² + 4u³ + u⁴ ≤ 1 + 8u for
u ≤ 1/2. Either reading gives the guard. (One caveat, Finding F2: `up` must itself be an outward rounding of the
product by (1 + 8u); the statement records it as "the guard of `fp.up`" and this leg assumes that contract.)

*Spare-index half.* The remaining roundings are: the entrywise division `absAx = absAx_raw / (1 - gw)`, which
rounds (a) the subtraction 1 − gw and (b) each division, so each entry of absAx is at least
â_i/(1 − γ_{w+1})·(1 − u)² — a relative deficit of at most 2u + u²; and the roundings inside `fp.gamma` and
`fp.gamma_dot`, which evaluate nu, 1 − nu and the quotient to nearest, so the stored gw and gdw can each be below
the exact γ_{w+1}, γ̇_{w+2} by at most a few u relatively. Counting generously: `gamma(n)` computes nu (1 rounding),
1 − nu (1), and their quotient (1), so the stored value is ≥ γ_n(1 − u)³ ≥ γ_n(1 − 3u) (and for the complex branch
of `gamma_dot` one further exact multiplication by 2, which is exact as a power of two). So the stored gdw is
≥ γ̇_{w+2}(1 − 3u), the stored gw is ≥ γ_{w+1}(1 − 3u) — the latter enters as 1/(1 − gw), where a *smaller* gw
makes the factor smaller, so we need 1/(1 − gw) ≥ (1 − 3u)/(1 − γ_w) type slack — and the two roundings of the
division cost (1 − u)². Collecting, the computed deficit relative to the exactly required value with γ̇_w and
1/(1 − γ_w) is bounded by a factor (1 − u)^k with k ≤ 6 (three for gdw, two for the division, and the effect of
gw's rounding on 1/(1 − gw), which is itself at most a relative 3u·γ_{w+1}/(1 − γ_{w+1}) ≤ 3u since
γ_{w+1} < 1/2), i.e. by (1 − 6u)⁻¹-type slack at most. It therefore suffices that the step from γ̇_w to γ̇_{w+2}
supplies a relative factor of at least (1 − u)⁻⁶ − 1 ≈ 6u. The changed text asserts

    γ̇_{w+2}/γ̇_w ≥ 1 + 2/(w + 6) ≥ 1 + 2⁻²⁵ for w ≤ 2²⁶,

for both the real and the complex constants. Re-derivation. Real: γ̇_m = γ_m = mu/(1 − mu), so

    γ_{w+2}/γ_w = ((w + 2)/w)·((1 − wu)/(1 − (w+2)u)) ≥ (w + 2)/w = 1 + 2/w ≥ 1 + 2/(w + 6),

since (1 − wu)/(1 − (w+2)u) > 1. Complex: γ̇_m = 2γ_{m+4}, so

    γ̇_{w+2}/γ̇_w = γ_{w+6}/γ_{w+4} ≥ (w + 6)/(w + 4) = 1 + 2/(w + 4) ≥ 1 + 2/(w + 6).

So the stated inequality holds in both branches, with the real branch satisfying the stronger 1 + 2/w. For
w ≤ 2²⁶ we get 2/(w + 6) ≥ 2/(2²⁶ + 6) > 2⁻²⁵·(1 − 10⁻⁷) — strictly, 2/(2²⁶ + 6) = 2⁻²⁵/(1 + 6·2⁻²⁶) which is
just *below* 2⁻²⁵, not at or above it. This is Finding F4: as written, "≥ 1 + 2⁻²⁵ for w ≤ 2²⁶" is false at
w = 2²⁶ by the factor 1/(1 + 6·2⁻²⁶); the true bound there is 1 + 2⁻²⁵/(1 + 6·2⁻²⁶) > 1 + 2⁻²⁵·(1 − 2⁻²³). The
defect is 2⁻²⁵·6·2⁻²⁶ ≈ 9·10⁻¹⁶, utterly immaterial against the requirement ≈ 6u ≈ 6.7·10⁻¹⁶ — but it is of the
*same order*, so the sentence cannot be used as a clean "far above" without the correction. Even with it,
1 + 2⁻²⁵(1 − 2⁻²³) ≈ 1 + 2.98·10⁻⁸ exceeds 6u ≈ 6.66·10⁻¹⁶ by seven orders of magnitude, so the conclusion stands:
the spare indices absorb the at most six further relative errors u with enormous margin. The argument is therefore
sound; only the stated numeral at the single endpoint w = 2²⁶ is off (remark, not an invalid bound).

One hypothesis the changed passage needs and does not state: the deficit factors above are relative, and the whole
spare-index argument presumes γ̇_w > 0, i.e. w ≥ 1, which `gamma_dot` enforces by `n = max(int(n), 1)`. If w were
0 the exact requirement would be γ̇_0 = 0 and no slack would be needed; the code's floor makes γ̇ ≥ γ_1 > 0, so
the bound is still valid (an upper bound stays an upper bound when enlarged). Noted, no gap.

**Change (2b): Lemma 3 (iii), three roundings per corner and the 8u step.** The monotonicity half is unchanged in
substance and is re-proved here because the statement rests on it: for fixed denominator d > 0 the map
nu ↦ nu/d is increasing in nu; for fixed numerator nu the map d ↦ nu/d is decreasing in d when nu > 0 and
increasing when nu < 0, and constant when nu = 0. The numerator ranges over the interval [N̂ − E_N, N̂ + E_N] and
the denominator over [D̂ − E_D, D̂ + E_D], which lies in (0, ∞) exactly when D̂ − E_D > 0 — the hypothesis the code
tests as `if not den_lo > 0: return None`. On a product of two intervals with the quotient monotone in each
argument separately, the range of the quotient is attained at the corners of the rectangle, so

    { nu/d : nu ∈ [N̂ − E_N, N̂ + E_N], d ∈ [D̂ − E_D, D̂ + E_D] } ⊆ [min of the four corners, max of the four],

with equality of the enclosing interval. Both signs of E_N must be tried precisely because the numerator interval
may straddle 0, so neither corner of the numerator is uniformly extremal. By (i) and (ii), ⟨ψ, Hψ⟩ (or its real
part, when H_ref is not Hermitian — |Re a − Re b| ≤ |a − b| makes the same E_N serve) lies in the numerator
interval and ⟨ψ, ψ⟩ in the denominator interval, so θ lies in the exact-corner hull. Change (1) above shows that
[lo_step, hi_step] contains every exact corner, hence θ ∈ [θ_lo, θ_hi]. This establishes (iii) with the stated
three-rounding count and the 8u step.

One subtlety the changed text's "three roundings" phrasing glosses, and which this leg checks separately: in the
two candidates whose denominator is `den_lo`, the denominator rounding is the one already performed when
`den_lo = den - den_err` was formed, and `den_lo` is then used as a *given* float, so there is no fourth rounding;
in the two candidates whose denominator is `den + den_err`, the sum is rounded in place. Either way each candidate
is `fl(fl(num ± num_err) / fl(den ∓ den_err))`, exactly three roundings from the exact corner (N̂ ∓ E_N)/(D̂ ± E_D).
The count is right. Note that E_N and E_D themselves are already outward (guarded) bounds by (i), (ii), so the
exact numerator/denominator intervals the proof uses are the *stated* ones, not floating-point approximations of
them — the three roundings are purely the corner arithmetic. Correct as written.

**Lemma 3 (ii), unchanged but used.** |⟨ψ, ψ⟩ − D̂| ≤ e_D is the contract of `exact_dot` (H-exactdot) with
D̂ = Re(den_c); for real ψ the inner product is real and Re is the identity, for complex ψ ⟨ψ, ψ⟩ is real so taking
the real part discards nothing. E_D = up(e_D) ≥ e_D. Holds.

**Lemma 3 (iv), the residual, re-derived under the widened interval.** For the exact θ,

    ‖Hψ − θψ‖ ≤ ‖Hψ − θ̂ψ‖ + |θ − θ̂|·‖ψ‖,

so r := ‖Hψ − θψ‖/‖ψ‖ ≤ r̂ + |θ − θ̂| by H-residuals. Both θ and θ̂ lie in [θ_lo, θ_hi]: θ by (iii); θ̂ = fl(N̂/D̂)
because N̂/D̂ is one point of the exact-corner hull (take E_N = E_D = 0 in the rectangle — more precisely,
N̂ ∈ [N̂ − E_N, N̂ + E_N] and D̂ ∈ [D̂ − E_D, D̂ + E_D] since E_N, E_D ≥ 0, so N̂/D̂ is in the range, hence between
the exact corners), and fl of it lies within a relative u, which the 8u step covers a fortiori: by Change (1) the
stepped ends lie outside every exact corner by at least a relative 7u − 8u² > u, and N̂/D̂ lies between the exact
corners, so fl(N̂/D̂) ∈ [θ_lo, θ_hi]. Hence |θ − θ̂| ≤ max(θ_hi − θ̂, θ̂ − θ_lo), giving

    r ≤ r̂ + max(θ_hi − θ̂, θ̂ − θ_lo) ≤ up(r̂ + max(θ_hi − θ̂, θ̂ − θ_lo)) = r_stored,

the one addition and one max being covered by `up`'s guard (the max is exact, the two subtractions
θ_hi − θ̂ and θ̂ − θ_lo each round once, and the addition once: three roundings, (1 − u)³ ≥ 1 − 3u, covered by
(1 + 8u)). Note the widening of the interval from 4u to 8u makes max(θ_hi − θ̂, θ̂ − θ_lo) larger, hence r_stored
larger: the change is in the safe direction for (iv) and for everything downstream that uses r_stored as an upper
bound. Holds.

**Lemma 3 (v) and V1–V3 under the widened corners.** The quoted (v) is re-derived step by step. Δ := H_spec − H_ref
with ‖Δ‖ ≤ σ (the model-shift contract of `certify._builder_shift`, assumed, `appA_model-shift.md`). θ_r :=
Re⟨ψ, H_refψ⟩/⟨ψ, ψ⟩ ∈ [θ_lo, θ_hi] by (i)–(iii). θ_s := ⟨ψ, H_specψ⟩/⟨ψ, ψ⟩ is real because H_spec is Hermitian.
θ_s − θ_r = Re⟨ψ, Δψ⟩/⟨ψ, ψ⟩, and |⟨ψ, Δψ⟩| ≤ ‖Δ‖‖ψ‖² ≤ σ⟨ψ, ψ⟩ by Cauchy–Schwarz, so |θ_s − θ_r| ≤ σ and
θ_s ∈ [θ_lo − σ, θ_hi + σ]. Each of the following then uses the widened θ_lo, θ_hi only through "θ ∈ [θ_lo, θ_hi]
with θ_lo smaller and θ_hi larger than before", which is the direction every one of them needs:

V1: Lemma 1 (Rayleigh–Ritz, no hypothesis on ψ ≠ 0) for the Hermitian H_spec gives λ₁(H_spec) ≤ θ_s ≤ θ_hi + σ.
A larger θ_hi weakens but never falsifies the claim. The code forms it at variational.py 350–351 with `add_up`
and one further `nextafter` outward, both outward. Holds.

V2: ‖H_specψ − θ̂ψ‖ ≤ ‖H_refψ − θ̂ψ‖ + ‖Δψ‖ ≤ (r̂ + σ)‖ψ‖ (θ̂ real, by (iv) θ̂ ∈ [θ_lo, θ_hi], ‖Δψ‖ ≤ σ‖ψ‖).
Theorem 1 at μ = θ̂ for H_spec (cited, not re-derived) places an eigenvalue of H_spec within r̂ + σ of θ̂, hence
inside [θ̂ − r_stored − σ, θ̂ + r_stored + σ] ⊆ [θ_lo − r_stored − σ, θ_hi + r_stored + σ] since θ̂ ∈ [θ_lo, θ_hi]
and r̂ ≤ r_stored. A wider [θ_lo, θ_hi] makes the stated interval wider; still a correct enclosure. The code forms
it at 376 with `sub_down`/`add_up`. Holds.

V3: for Hermitian H_spec and real μ, ‖H_specψ − μψ‖² = ‖H_specψ − θ_sψ‖² + (μ − θ_s)²‖ψ‖² (expand, using that
⟨H_specψ − θ_sψ, ψ⟩ = 0 by definition of θ_s). Hence r_s := ‖H_specψ − θ_sψ‖/‖ψ‖ ≤ ‖H_specψ − θ̂ψ‖/‖ψ‖ ≤ r̂ + σ
≤ r_stored + σ ≤ r. If θ_hi < ρ − σ then θ_s ≤ θ_hi + σ < ρ ≤ λ₂(H_spec), so Proposition 1 applies at θ_s with
this ρ and gives λ₁(H_spec) ≥ θ_s − r_s²/(ρ − θ_s) ≥ θ_s − r²/(ρ − θ_s). The function f(t) = t − r²/(ρ − t) has
f″(t) = −2r²/(ρ − t)³ < 0 on (−∞, ρ), so f is concave there and its minimum over the compact interval
[θ_lo − σ, θ_hi + σ] ⊂ (−∞, ρ) is at an endpoint. Both endpoint values are at least
(θ_lo − σ) − r²/(ρ − θ_hi − σ): at the left endpoint because the subtracted term there is
r²/(ρ − θ_lo + σ) ≤ r²/(ρ − θ_hi − σ) (the denominator is larger, as θ_lo − σ ≤ θ_hi + σ); at the right endpoint
because the first term is larger and the subtracted term is the same. Hence
λ₁(H_spec) ≥ θ_lo − r²/(ρ − σ − θ_hi) − σ, which is the statement. The widened corners move θ_lo down and θ_hi
up, which makes the first term smaller and the denominator ρ − σ − θ_hi smaller (hence the correction larger),
both weakening the bound — the safe direction. The hypothesis θ_hi < ρ − σ becomes *harder* to satisfy with a
larger θ_hi, so no previously-refused case becomes accepted; the code's check at 438 (INCONCLUSIVE otherwise)
remains the gate. Holds.

Rounding directions downstream, re-checked against section 3: `_temple` rounds ρ_eff = ρ − σ down (435), tests
θ_hi < ρ_eff (438), rounds r² up (444, with + ULP_MIN for a subnormal product), rounds the correction up with its
denominator rounded down by `sub_down` (445), rounds lower = θ_lo − correction down (446), subtracts σ (448), and
takes a relative 8u step away from zero (449). Every one is outward for a lower bound. The 8u at 449 is the same
constant as in `rayleigh_interval`; this leg re-derives only that it is ≥ the 3-or-fewer roundings of 444–448 in
the away-from-zero direction, which by the computation of Change (1) it is (8u beats 3.01u + u with margin ~4u).

**Statements that do not use the change.** Lemma 1, Lemma 2 and Proposition 1 are exact-arithmetic statements and
are untouched by the constant; Lemma 4 and Lemma 5 do not involve `rayleigh_interval`'s corners (Lemma 5 uses
r(ψ̂) and ‖ψ̂‖, not θ_lo, θ_hi). V4 is DECLARED and carries nothing. The complex-data clause (Assumption C) feeds
γ̇ in (i) and is used as H-cdot above; the change does not touch it.

## Findings

**F1 — the old 4u step did not dominate the newly stated 3.01u margin (the reviewer's point, confirmed).**
With the step constant c, the stepped lower end is fl(lo − cu·lo) ≤ lo(1 − cu)(1 + u) = lo(1 − (c − 1)u − cu²),
and the requirement from the three-rounding accounting is ≤ lo(1 − 3.01u), i.e. (c − 1)u + cu² ≥ 3.01u, i.e.
c ≥ 4.01 + O(u). At c = 4 this fails. Exact instance of the shortfall (not a counterexample to any *bound*, but
an exact instance of the inequality failing): take lo = 1 exactly; then with c = 4 the stepped end is
fl(1 − 2⁻⁵¹) = 1 − 2⁻⁵¹ exactly (representable), and 1 − 2⁻⁵¹ = 1 − 4u > 1 − 3.01u·(1) is **false** — rather
1 − 4u < 1 − 3.01u, so at this particular lo the old step does suffice. The failure is not at a single value of lo
but in the *worst case over the rounding ε*: take lo such that fl(lo − 4u·lo) rounds upward by nearly a full
relative u, e.g. lo = 1 + 2⁻⁵² (= 1 + 2u, representable), 4u·lo = 2⁻⁵¹(1 + 2u) which rounds to 2⁻⁵¹ (nearest,
since the exact product 2⁻⁵¹ + 2⁻¹⁰³ is below the midpoint of the binade of 2⁻⁵¹) — but this multiplication is
exact only as a power-of-two scaling, so the product is exactly 2⁻⁵¹ + 2⁻¹⁰³ and the subtraction
(1 + 2u) − (4u + 8u²) = 1 − 2u − 8u² rounds to nearest to 1 − 2u (the nearest binary64 below 1 is 1 − u; the value
1 − 2u − 8u² lies between 1 − 2u − u and 1 − 2u, closer to 1 − 2u, which is representable as
1 − 2⁻⁵² = 0.9999999999999998), giving relative step (1 + 2u − (1 − 2u))/(1 + 2u) = 4u/(1 + 2u) ≈ 4u — still above
3.01u. **Counterexample: none** — this leg found no input at which the *old* 4u step actually produced an
interval failing to contain θ, and none at which the *new* 8u step does. The reviewer's objection is correctly
characterized in the changed text as a margin that "was of second order only": with c = 4 the inequality
(c − 1)u + cu² ≥ 3.01u holds only if 3u + 4u² ≥ 3.01u, i.e. 4u ≥ 0.01, false, so the *stated chain of inequalities*
at 3.01u does not go through at c = 4 even though the underlying bound 3u/(1 − u)² does, since
(1 − 4u)(1 + u) = 1 − 3u − 4u² ≤ 1 − 3u/(1 − u)² fails as well (3u/(1 − u)² = 3u + 6u² + O(u³) > 3u + 4u²).
So the old constant was in fact *insufficient at second order*, by the margin 2u² relative ≈ 2.5·10⁻³²: an
adversary would need a corner quotient whose three roundings all land at the extreme and whose step rounding also
lands at the extreme, which the binary64 rounding grid does not realize for any input this leg could construct.
The change to 8u removes the question. Classified as a real (if second-order) defect of the old constant, now
fixed; no live counterexample.

**F2 — `fp.up`'s contract is assumed, not re-derived.** The statement says E_N and E_D are "rounded up by the
guard of `fp.up`" and the argument of (i) uses `up(t) ≥ t·(1 + 8u)` rounded outward for t ≥ 0. The body of `fp.up`
is not given with this change, so this leg takes it as hypothesis H-up. If `up` were merely `nextafter(t, inf)`
the four-rounding argument of (i) would fail (one ULP is a relative ~u, not 8u). Counterexample: none (the
contract is stated in E-05 and in `fp`'s own document, which this leg does not re-derive).

**F3 — the 8u scaling is exact only away from the subnormal range.** `abs(lo) * 8 * U` is `abs(lo) * 2⁻⁵⁰`, which
is exact for normal results but rounds when |lo|·2⁻⁵⁰ is subnormal, i.e. |lo| < 2⁻⁹⁷². Exact instance:
lo = 2⁻¹⁰²² (the smallest normal) gives lo·2⁻⁵⁰ = 2⁻¹⁰⁷² , which is subnormal but *exactly representable*
(2⁻¹⁰⁷² ≥ 2⁻¹⁰⁷⁴), so no error; the first inexactness is at lo = 2⁻¹⁰²² · (1 + 2⁻⁵²) = nextafter(2⁻¹⁰²², inf),
whose scaled value 2⁻¹⁰⁷²(1 + 2⁻⁵²) = 2⁻¹⁰⁷² + 2⁻¹¹²⁴ is below the subnormal grid spacing 2⁻¹⁰⁷⁴ beyond 2⁻¹⁰⁷²
and rounds to exactly 2⁻¹⁰⁷², a *downward* rounding of the step, i.e. the step is slightly smaller than 8u·|lo|.
The relative deficit is 2⁻⁵² of the step, i.e. 8u·2⁻⁵² = 8u·2u relative to lo — second order, and in any case the
statement carries H-nounderflow and `fp.underflow_scan` refuses entries below 2⁻⁹⁰⁰, which makes |lo| this small
unreachable from admissible inputs only indirectly (θ itself can be tiny even with normal entries, e.g. a nearly
null Rayleigh quotient). Reported as an observation at the edge of the hypotheses, not a violation:
**Counterexample: none inside the hypotheses**; the instance above (lo = nextafter(2⁻¹⁰²², inf)) is outside
H-nounderflow for the step intermediate and loses only 2⁻⁵² of the 8u step, leaving ≈ 7.99998u > 3.01u + u.

**F4 — the numeral "≥ 1 + 2⁻²⁵ for w ≤ 2²⁶" is false at the endpoint.** Exact instance: w = 2²⁶ = 67108864, real
data. Then γ̇_{w+2}/γ̇_w = γ_{w+2}/γ_w = ((w + 2)(1 − wu))/(w(1 − (w+2)u)). The stated lower bound of the text is
1 + 2/(w + 6) = 1 + 2/67108870 = 1 + 2.98023194…·10⁻⁸, while 2⁻²⁵ = 2.98023223…·10⁻⁸. So
1 + 2/(w + 6) < 1 + 2⁻²⁵ exactly, by 2⁻²⁵·6/(2²⁶ + 6) ≈ 2.665·10⁻¹⁵·10⁻⁸ — the chain
"2/(w + 6) ≥ 2⁻²⁵ for w ≤ 2²⁶" fails at w = 2²⁶ (it holds for w ≤ 2²⁶ − 6). The *conclusion* is unaffected:
the true ratio at w = 2²⁶ is ≥ 1 + 2/w = 1 + 2⁻²⁵ exactly in the real branch, and ≥ 1 + 2/(w + 4) >
1 + 2⁻²⁵(1 − 2⁻²⁴) in the complex branch, both ≈ 3·10⁻⁸ ≫ 6u ≈ 6.7·10⁻¹⁶. **Counterexample: w = 2²⁶ (and any
w with 2²⁶ − 6 < w ≤ 2²⁶) to the written chain 2/(w + 6) ≥ 2⁻²⁵**; no counterexample to the bound E_N.

**F5 — "three roundings per corner" is right, but the two den_lo corners share their denominator rounding.**
Observation on wording: the code forms `den_lo = den - den_err` once (line 854 region) and reuses it for two
candidates, so across the four candidates there are six, not eight, numerator/denominator roundings; per corner
the count of three is nevertheless correct, which is what the bound needs. Counterexample: none.

**F6 — the monotonicity/corner argument needs D̂ − E_D > 0, which the code tests, but the statement's "⊂ (0, ∞)"
is about the *exact* denominator interval.** The code tests `den_lo > 0` where den_lo = fl(D̂ − E_D) may be a
rounded-up version of the exact D̂ − E_D. Exact instance of the gap in principle: if fl(D̂ − E_D) > 0 while
D̂ − E_D ≤ 0, the corner argument would use a denominator interval touching 0. By the standard model
fl(D̂ − E_D) = (D̂ − E_D)(1 + δ) with |δ| ≤ u, and a product of a nonpositive number with a positive factor is
nonpositive, so fl(D̂ − E_D) > 0 implies D̂ − E_D > 0 **provided the subtraction does not underflow**; under
H-nounderflow for this intermediate the test is exact in sign (and by Sterbenz-type reasoning the subtraction of
two positives of the same sign is in fact exact when they are within a factor 2, so the sign is reliable in the
dangerous regime). Moreover the code then uses den_lo itself as the corner denominator, which is ≥ D̂ − E_D only
up to the rounding — but the corner quotient's three-rounding accounting (iii) is stated relative to the *exact*
corner (N̂ ∓ E_N)/(D̂ ± E_D), and the use of den_lo is exactly the "denominator rounding" counted there. Consistent.
**Counterexample: none.**

**F7 — a non-finite guard sits before the corner formation and is correctly ordered.** The code returns
(nan, nan, nan, inf) when any of num, num_err, den, den_err is non-finite, before dividing, so no inf/inf or 0/0
reaches the corners; callers are stated to make nothing of a nan endpoint (NONFINITE_BOUND). The widened 8u step
cannot create a non-finite endpoint from a finite one except by overflow: `hi + abs(hi)*8u` overflows only if
|hi| > (1 − 8u)·DBL_MAX, i.e. hi within 8u of the overflow threshold. Exact instance: hi = DBL_MAX =
(2 − 2⁻⁵²)·2¹⁰²³ gives hi + hi·2⁻⁵⁰ = DBL_MAX(1 + 2⁻⁵⁰), which rounds to +inf. That turns a finite upper bound
into +inf — outward, hence still a valid (vacuous) upper bound, and V1 would then record +inf. With 4u the same
happens for hi > (1 − 4u)DBL_MAX, so the change only slightly widens the overflow window. Reported as an
observation; the direction is safe. **Counterexample: none (the overflow is outward).**

**F8 — the statement's parenthetical "(4u until review round 17b)" is bookkeeping and matches the code.**
The current code has `8 * U` at the two step lines; section 3's line numbers (enclosure.py 817–867, E_N at 847,
E_D at 848, corners 856–857, the 8u at 862–863, r̂ at 865) are consistent with the listing given, in which the
function begins at 817, the two `num_err`/`den_err` lines precede `den_lo`, the four candidates occupy two source
lines, the three comment lines precede the two step lines, and `residuals` is called after `theta_hat`. The line
numbers could not be checked against the file itself in this leg (only the function body was given); recorded as a
remark. Counterexample: none.

## Verdict

* Change (1), the outward step of 8u in `enclosure.rayleigh_interval` (lo/hi at 862–863): **AGREES** — the step is
  exact as a power-of-two scaling, the single rounding of the subtraction leaves (1 − 8u)(1 + u) = 1 − 7u − 8u²
  < 1 − 3.01u (and the mirror for the upper end and for negative endpoints), so every exact corner is enclosed.
* Change (2a), Lemma 3 (i) guard and spare indices: **AGREES-WITH-REMARKS** — the four guarded roundings are
  covered by (1 + 8u), the monotonicity γ̇_{w+2} ≥ γ̇_w and 1/(1 − γ_{w+1}) ≥ 1/(1 − γ_w) is exact, and the ratio
  bound γ̇_{w+2}/γ̇_w ≥ 1 + 2/(w + 6) is correct in both the real and the complex branch; the further numeral
  "≥ 1 + 2⁻²⁵ for w ≤ 2²⁶" is false at w ∈ (2²⁶ − 6, 2²⁶] (F4) and the conclusion is unaffected. `fp.up`'s
  contract is assumed (F2).
* Change (2b), Lemma 3 (iii), three roundings and |q − q̂| < 3.01u|q̂|: **AGREES** — the three-rounding count is
  right per corner (F5 is wording only), the constant 3u/(1 − u)² < 3.01u is correct, and the 8u step dominates it.
* Lemma 3 (ii): **AGREES** — unchanged, used only through `exact_dot`'s contract.
* Lemma 3 (iv), r_stored: **AGREES** — θ̂ ∈ [θ_lo, θ_hi] follows a fortiori from the widened step, and the widening
  moves r_stored up, the safe direction.
* Lemma 3 (v), V1, V2, V3 (and Proposition 1 as used): **AGREES** — each uses the corners only in the direction in
  which widening weakens the claim; the Temple hypothesis θ_hi < ρ_eff becomes harder, never easier, to meet.
* Section 3 mapping of the changed lines: **AGREES-WITH-REMARKS** — the mapping is consistent with the code given;
  the line numbers themselves were not checked against the file (F8).

**Verdict: AGREES-WITH-REMARKS — the 8u step and the three-rounding accounting of Lemma 3 (iii) are correct and
every downstream statement uses the widened corners in the safe direction; the only defects found are the
endpoint numeral "1 + 2⁻²⁵ for w ≤ 2²⁶" in the spare-index sentence (false for 2²⁶ − 6 < w ≤ 2²⁶, conclusion
unaffected) and two assumed contracts (`fp.up`, the adapter's products) that this leg could not re-derive.**

## Further re-derivation of the changes of review round 17b: the adapter width (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

`E-05_variational.md` is the one other document given that names the adapter width: its notation paragraph fixes
"w the largest number of nonzeros in a row of H (`adapter.width`)". This is the definition for a stored matrix
(`OperatorAdapter`'s `kind == "matrix"` branch, `max_nnz_per_row`), which review round 17b does not touch. For a
spec or matrix-free operator the quantity the code holds in `adapter.width` is not a nonzero count but the
rounding count of Remark 3 or W − 2 of `D-02_matrix-free.md`; the document's phrase is then a description of the
stored-matrix case only, and the operative object in every bound is γ_w or γ̇_w with w whatever the adapter holds.

Every bound of this document that uses w does so through γ_w = wu/(1 − wu) or γ̇_w = `fp.gamma_dot(w)` (γ_w for
real data, 2γ_{w+4} for complex), both strictly increasing in w on the admitted range. Hence replacing w by a
larger value enlarges every such bound: the residual r = ‖Hψ − θψ‖/‖ψ‖ and the energy-variance quantities are
bounded above with these constants, and the variational conclusions are of the form "an eigenvalue lies within
the computed radius of θ", which only weakens as the radius grows. The change from min(3.1 count, W − 2) to
W − 2 is never a decrease, so no bound of E-05 is weakened and none of its statements is at risk. The model shift
σ ≥ ‖H_ref − H_spec‖₂ comes from `certify._builder_shift` and is independent of the width. The H-uf hypothesis of
D-02 and the assumption string of `certify._check_model_fidelity` appear nowhere in this document.

### Findings

**F1.** No statement of E-05 relies on the adapter width being the smaller of the two counts; all are monotone in
w in the safe direction. Counterexample: none.

**F2 (wording).** The notation "w the largest number of nonzeros in a row of H (`adapter.width`)" is literally
true only for the stored-matrix branch. For a matrix-free operator the same symbol denotes W − 2, which is a
rounding count and can exceed any nonzero count of the operator: exact instance, the complex spin-1 one-term
"xy" spec of the D-02 section, where W − 2 = 13 while each row of H_spec has at most 4 nonzeros. The bounds are
unaffected (13 > 4 only enlarges γ_w), so this is a wording remark. Counterexample to any bound: none.

### Verdict

- All statements and steps of E-05 under the changes of round 17b: **AGREES-WITH-REMARKS** — none uses a changed
  part in a way that could fail; every bound is monotone in w and the width only increased. The remark is the
  notation paragraph's description of `adapter.width` as a nonzero count, which does not hold for the matrix-free
  branch (F2).

**Verdict: AGREES-WITH-REMARKS — no bound of E-05 relies on the smaller width; the only remark is that its notation describes adapter.width as a nonzero count, which is the stored-matrix case only.**

## Further re-derivation of the correction of review round 17b (content and mapped functions at d9cce03)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the one changed sentence of section 2 of E-05 — the endpoint numeral of the spare-index
clause of Lemma 3 (i), now "γ̇_{w+2}/γ̇_w ≥ 1 + 2/(w + 6) > 1 + 2⁻²⁶ for w ≤ 2²⁶ (real and complex constants
alike)" where the previous text read "≥ 1 + 2⁻²⁵" — and every step of E-05 that uses it. The reworded preamble
sentence on the meaning of w is noted as it bears on the quantification "for w ≤ 2²⁶", but it is preamble, not
content, and nothing is certified on it here. Nothing else of the content or of the mapped functions changed, so
the re-derivation of the preceding round (the 8u step, the three-rounding count, Lemma 3 (ii)–(v), V1–V3) stands
unaltered and is not repeated; only the sentence and its consumers are re-derived.

**The changed sentence.** Claim: for w ≤ 2²⁶, with γ̇ as `fp.gamma_dot` defines it (γ̇_m = γ_m for real data,
γ̇_m = 2γ_{m+4} for complex data, γ_m = mu/(1 − mu)),

    γ̇_{w+2}/γ̇_w ≥ 1 + 2/(w + 6) > 1 + 2⁻²⁶,

and this exceeds, by a wide margin, the at most six further relative errors u that the spare indices must absorb.

*Hypotheses.* H-guardrange: 1 ≤ w ≤ 2²⁶ (and n ≤ 2²⁶), enforced by `check_guard_range` at the head of
`rayleigh_interval`; this is what makes γ_w, γ_{w+1}, γ_{w+2}, γ̇_{w+2} defined (the guard of `fp.gamma` requires
mu < 1/2, amply satisfied: 2²⁶·2⁻⁵³ = 2⁻²⁷). H-floor: `gamma_dot` applies `n = max(int(n), 1)`, so w ≥ 1 may be
assumed even when the adapter reports 0. No further hypothesis is needed; the claim is a statement about two
exactly defined rational functions of w.

*First inequality, γ̇_{w+2}/γ̇_w ≥ 1 + 2/(w + 6), both branches.* Real branch: γ̇_m = γ_m = mu/(1 − mu), so

    γ_{w+2}/γ_w = ((w + 2)u/(1 − (w+2)u)) · ((1 − wu)/(wu)) = ((w + 2)/w) · ((1 − wu)/(1 − (w+2)u)).

The second factor is > 1 because (w + 2)u > wu and both denominators are positive under H-guardrange, so the
ratio is ≥ (w + 2)/w = 1 + 2/w ≥ 1 + 2/(w + 6). Complex branch: γ̇_m = 2γ_{m+4}, so

    γ̇_{w+2}/γ̇_w = 2γ_{w+6}/(2γ_{w+4}) = γ_{w+6}/γ_{w+4} ≥ (w + 6)/(w + 4) = 1 + 2/(w + 4) ≥ 1 + 2/(w + 6),

by the same two steps with w replaced by w + 4. So the first inequality holds in both branches, with the real
branch strictly stronger (1 + 2/w) and the complex branch also strictly stronger (1 + 2/(w + 4)); the common
lower bound 1 + 2/(w + 6) is what the text states, and it is the weaker of the two, hence correct for both.
The claim "real and complex constants alike" is therefore established.

*Second inequality, 2/(w + 6) > 2⁻²⁶ for w ≤ 2²⁶.* The map w ↦ 2/(w + 6) is strictly decreasing on w > 0, so the
minimum over 1 ≤ w ≤ 2²⁶ is at w = 2²⁶:

    2/(2²⁶ + 6) = 2⁻²⁵/(1 + 6·2⁻²⁶).

Since 1 + 6·2⁻²⁶ < 2, this is > 2⁻²⁵/2 = 2⁻²⁶. Exactly: 2/(2²⁶ + 6) > 2⁻²⁶ ⇔ 2·2²⁶ > 2²⁶ + 6 ⇔ 2²⁶ > 6, true.
The inequality is strict, as the text writes it with ">" rather than "≥", and it is in fact very slack — the
true value 2/(2²⁶ + 6) ≈ 2.980232·10⁻⁸ exceeds 2⁻²⁶ ≈ 1.490116·10⁻⁸ by a factor just under 2. The correction
from "≥ 1 + 2⁻²⁵" to "> 1 + 2⁻²⁶" therefore repairs exactly the defect recorded as F4 of the preceding section:
the old chain asserted 2/(w + 6) ≥ 2⁻²⁵, which fails on 2²⁶ − 6 < w ≤ 2²⁶ (at w = 2²⁶ the left side is
2⁻²⁵/(1 + 6·2⁻²⁶) < 2⁻²⁵), while the new chain asserts 2/(w + 6) > 2⁻²⁶, which holds on the whole range with
roughly a factor 2 to spare. The halving of the constant is the natural repair: it is the largest negative power
of two that 2/(w + 6) clears for every w ≤ 2²⁶, since at w = 2²⁶ the quantity lies strictly between 2⁻²⁶ and
2⁻²⁵.

*The use of the sentence: "far above the at most six further relative errors u".* The sentence is consumed in
Lemma 3 (i) to argue that the step from the exactly required constants (γ̇_w and the factor 1/(1 − γ_w)) to the
constants the code actually forms (γ̇_{w+2} and 1/(1 − γ_{w+1}), each rounded to nearest, with the entrywise
division `absAx_raw / (1 - gw)` rounding twice more) is a step upward even after those roundings. The accounting
is unchanged by the correction and is re-derived here only to confirm that the weaker constant still suffices.
The roundings to be absorbed are: three inside `fp.gamma` for gdw (the product nu, the subtraction 1 − nu, the
quotient; the complex branch's multiplication by 2 is exact), two for the entrywise division (the subtraction
1 − gw and each division), and the effect of gw's own rounding on the factor 1/(1 − gw) — at most three relative
u scaled by γ_{w+1}/(1 − γ_{w+1}) < 1, hence at most 3u. Bounding each by a factor (1 − u) downward, the stored
expression is at least (1 − u)^k times the exactly required one with k ≤ 6, i.e. deficient by at most a relative
1 − (1 − u)⁶ ≤ 6u/(1 − 6u) < 6.1u ≈ 6.77·10⁻¹⁶. The spare indices supply a relative surplus of at least

    γ̇_{w+2}/γ̇_w − 1 ≥ 2/(w + 6) > 2⁻²⁶ ≈ 1.49·10⁻⁸,

which exceeds 6.1u by a factor above 2·10⁷. "Far above" is therefore justified with the corrected numeral just as
it was intended with the old one; the margin shrinks by a factor 2 relative to the (false) 2⁻²⁵ and remains seven
orders of magnitude. Hence E_N as the code forms it dominates the exactly required numerator error bound, before
the guard of `fp.up` is applied to the four roundings of the last line — and that guarded half is untouched by
this change.

*Every step that uses the sentence.* The sentence occurs only inside the parenthetical justification of Lemma 3
(i). Its consumers are: (a) Lemma 3 (i) itself, whose conclusion |⟨ψ, Hψ⟩ − N̂| ≤ E_N is unchanged in statement
and in constants; (b) Lemma 3 (iii), which takes the numerator interval [N̂ − E_N, N̂ + E_N] from (i) — unchanged,
since E_N is unchanged; (c) Lemma 3 (iv) and r_stored, (v) and V1, V2, V3, all of which reach the sentence only
through (i) and (iii). Since the correction alters no quantity the code computes and no constant of any bound —
it replaces one true-but-weaker numeral for a false one in a side remark whose role is to show a surplus is
positive and large — none of these steps changes. The mapped functions are unchanged at d9cce03, so section 3's
line numbers (enclosure.py 817–867; E_N at 847, E_D at 848, corners 856–857, the 8u step at 862–863, r̂ at 865)
stand as re-derived in the preceding section. No new script is needed: the exact ratio check already runs as C7
of `docs/proofs/independent/adversarial_r19_rayleigh.py`, which tests
γ̇_{w+2}/γ̇_w ≥ 1 + 2/(w + 6) over Fraction at w ∈ {1, …, 2²⁶} including the endpoints 2²⁶ − 7, 2²⁶ − 6, 2²⁶ − 1,
2²⁶ and in both branches; the observation it printed about the old "1 + 2⁻²⁵" numeral no longer applies to the
text and may be dropped, but the check itself is unaffected (it tests the first inequality, which did not change).

*The preamble rewording (not content).* The preamble now defines w as "the rounding count of a row of H
(`adapter.width`: the largest number of nonzeros in a row of a stored H; for a matrix-free operator W − 2 of
`D-02_matrix-free.md`, which can exceed the nonzeros of a row)". This bears on the changed sentence only through
the quantification "for w ≤ 2²⁶": the bound 2/(w + 6) > 2⁻²⁶ is a statement about the integer w, whatever
operational meaning w carries, so the re-derivation above is indifferent to the rewording. Two remarks are
recorded. First, the inequality chain and the guard-range check both read the same `adapter.width`, so they are
consistent by construction: `check_guard_range(n=x.size, w=adapter.width, …)` refuses w > 2²⁶ before any bound is
formed, and it is that same w that enters `gamma_dot(adapter.width + 2, cplx)` and `gamma(adapter.width + 1)`.
Second, the rewording makes explicit that for a matrix-free operator w may exceed the nonzero count of a row; the
hypothesis H-matvec of the preceding section (|ŷ − Hψ| ≤ γ̇_w|H||ψ| entrywise) is then to be read with this
larger w, which only enlarges γ̇_w and hence E_N — the safe direction — provided `D-02_matrix-free.md`'s W − 2 is
indeed a valid rounding count for the matrix-free product. That is a cited result of another document and is not
re-derived here; it is named as hypothesis H-mfwidth.

## Findings

**F1 — the corrected numeral is true, and strictly so, over the whole admissible range.** Exact instance at the
tight end: w = 2²⁶ = 67108864 gives 2/(w + 6) = 2/67108870 = 1/33554435, and 1/33554435 > 2⁻²⁶ = 1/67108864
because 2·33554435 = 67108870 > 67108864. The corrected sentence therefore holds where the previous one failed.
Counterexample: none.

**F2 — the repaired defect, for the record.** The previous numeral "≥ 1 + 2⁻²⁵ for w ≤ 2²⁶" was false exactly on
2²⁶ − 6 < w ≤ 2²⁶: at w = 2²⁶, 2/(w + 6) = 2⁻²⁵/(1 + 6·2⁻²⁶) < 2⁻²⁵, and at w = 2²⁶ − 6 the two sides are equal
so the "≥" held there. The correction to "> 1 + 2⁻²⁶" removes the failure with a factor just under 2 of slack and
does not weaken the conclusion. Counterexample to the corrected text: none.

**F3 — the surplus the sentence must establish is still vastly larger than what it must absorb.** 2⁻²⁶ ≈
1.490116·10⁻⁸ against at most 6.1u ≈ 6.77·10⁻¹⁶: a factor above 2.2·10⁷. The wording "far above" is accurate.
Counterexample: none.

**F4 — the first inequality is the one that carries the argument, and it is sharper than stated in both
branches.** γ̇_{w+2}/γ̇_w ≥ 1 + 2/w (real) and ≥ 1 + 2/(w + 4) (complex); the stated 1 + 2/(w + 6) is a common
weakening, correct but slack. The slack is immaterial. Counterexample: none.

**F5 — the correction changes no computed quantity and no bound.** The sentence is a side remark inside the
justification of (i); E_N, E_D, the corners, the 8u step, r_stored, V1, V2 and V3 are formed by the same lines
from the same constants at d9cce03 as at 24b72fa. No re-derivation of them is needed and no script change is
required; C7 of the existing adversarial script already checks the surviving inequality exactly.
Counterexample: none.

**F6 — the preamble's new reading of w is assumed, not re-derived.** That `adapter.width` equals W − 2 of
`D-02_matrix-free.md` for a matrix-free operator, and that this is a valid rounding count for its product, is a
result of that document (hypothesis H-mfwidth). It is named here because the quantification "for w ≤ 2²⁶" and the
guard-range check are stated in terms of the same `adapter.width`; a mismatch between the w of the error analysis
and the w the code passes to `gamma_dot`/`gamma` would be a defect of that document or of the adapter, not of the
sentence re-derived here. Counterexample: none (the preamble is not content and nothing is certified on it).

**Verdict: AGREES — γ̇_{w+2}/γ̇_w ≥ 1 + 2/w (real) and ≥ 1 + 2/(w + 4) (complex), both ≥ 1 + 2/(w + 6), and
2/(w + 6) > 2⁻²⁶ strictly for every w ≤ 2²⁶ (at the tight end 2/(2²⁶ + 6) = 2⁻²⁵/(1 + 6·2⁻²⁶) > 2⁻²⁶); the
corrected numeral repairs the F4 defect of the preceding section, still exceeds the at most six absorbed
relative errors u by a factor above 2·10⁷, and alters no computed quantity, so Lemma 3 (i), (iii), (iv), (v) and
V1–V3 stand unchanged with the same constants.**

## Further re-derivation of the changes of review round 17c (content and mapped functions at 05b3795)

Not a human check. UNVERIFIED (D-12).

Scope of this leg. Re-derived here are (1) the operator-identity gate added to `gap_from_certificate`, with the
subtraction of the certificate's model shift; (2) the passing of the record's operator entry through
`certify_variational` into `_temple` and on to `gap_from_certificate`; (3) the changed content of E-05, namely the
clause added to the statement of V3, the sentences appended to the proof of Lemma 5' (the "ρ bounds λ₂" paragraph
quoted in the diff), the section 3 line numbers at the evidence commit, and the remark that for a spec operator the
quantity of Lemma 5 is the floating-point build H_ref and not H_spec. Also re-derived is every statement and step of
E-05 that uses these: Proposition 1 when ρ comes from a certificate, and the status rule of V3. Section 2 of the
document was not read; the one changed passage that lies in section 2 is quoted in the diff and is used only as the
text whose claim is re-derived here. Lemmas 1, 2, 4, the floating-point content of Lemma 3 (i)–(iv), and statements
V1, V2, V4 are unchanged by this round and are not re-derived; they are used only where named.

Notation. H is the operator of the record: either a stored matrix A (binary64 entries as stored), or the operator
built from a declared spec, for which the floating-point build is H_ref and the mathematical object of the
statements is the Hermitian H_spec with ‖H_ref − H_spec‖₂ ≤ σ, σ the model shift of the record
(`certify._builder_shift`,
section 3). λ₁ ≤ λ₂ ≤ … are the eigenvalues of the Hermitian operator in question, counted with multiplicity. u = 2⁻⁵³.
`sub_down(x, y)` returns a binary64 lower bound on the exact x − y (Lemma N).

### Proofs

**(1a) The gate is sound for a stored matrix: identity of the operator.** The claim to be established is that, when
`gap_from_certificate` returns ok = True for a record whose operator entry has kind `matrix`, the returned ρ is a
lower bound on λ₂ of the stored matrix A of the record. The certificate's own guarantee, taken as given from the
documents of S2/S3 (Corollary 5 and S3's `next_eigenvalue_lower_bound`), is of the form: ρ_cert ≤ λ₂(B), where B is
*the operator the certificate refers to*. Nothing in that guarantee names A. Therefore the step from ρ_cert ≤ λ₂(B)
to ρ_cert ≤ λ₂(A) needs the hypothesis B = A (or a perturbation bound between them), and this is exactly the
hypothesis that was absent before this round. The code supplies it by requiring

    operator["matrix_sha256"] is truthy and equals (subj["operator"] or {})["matrix_sha256"],

so that the certificate's subject records the same SHA-256 digest of the stored matrix as the record does. Under the
hypothesis that `matrix_sha256` is a collision-free digest of the stored matrix in its canonical serialisation — a
hypothesis the document does not state and which this leg names explicitly as **H-hash** — equality of digests gives
B = A and hence ρ_cert ≤ λ₂(A). The refusal when `mine` is falsy (absent, empty) is necessary: without it, two
records that both omit the digest would compare equal under `mine != theirs` alone if both were None, and the gate
would pass with no identity established at all. The code's `if not mine or mine != theirs` covers both.

**(1b) The shift subtraction for a stored matrix.** When the certificate's S2 evidence has
`radius_refers_to == "declared model (spec)"`, its enclosures (and therefore the quantity ρ_cert derived from their
lower endpoints, or from S3's next-eigenvalue bound) refer to H_spec of the certificate's model, not to the stored
matrix B = A that produced them; the two are related by ‖A − H_spec‖₂ ≤ ε, with ε the certificate's recorded
`model_shift`. Then ρ_cert ≤ λ₂(H_spec). Weyl's inequality for Hermitian matrices gives, for every index j,

    |λ_j(A) − λ_j(H_spec)| ≤ ‖A − H_spec‖₂ ≤ ε,

so λ₂(A) ≥ λ₂(H_spec) − ε ≥ ρ_cert − ε. The code computes ρ = `sub_down(ρ_cert, ε)`, which by Lemma N is a binary64
lower bound on the exact ρ_cert − ε; hence ρ ≤ ρ_cert − ε ≤ λ₂(A), the required direction. The guard
`if not math.isfinite(shift) or shift < 0` refuses a non-finite or negative recorded shift, and only ε > 0 triggers
the subtraction; ε = 0 leaves ρ untouched, which is correct since the two operators then coincide in the bound. The
hypothesis needed and **not stated in the changed text** is that the certificate's recorded `model_shift` is an
upper bound on ‖A − H_spec‖₂ in the spectral norm (name: **H-shift-2norm**); if a producer recorded a shift in
another norm, or a shift that bounds only the entrywise difference, the Weyl step fails. The document's phrase "with
‖A − H_spec‖₂ at most its model shift ε" asserts this as part of the meaning of `model_shift`; this leg records it
as a hypothesis on the certificate's producer, not as something the code checks. **This is a GAP in the changed
text as written**, in the weak sense that the hypothesis is assumed of an external artefact and is unchecked — the
inequality itself is correct once it is granted.

Both A and H_spec must moreover be Hermitian for Weyl; A is the stored matrix, which the record's own S-statements
treat as Hermitian, and H_spec is Hermitian by the definition of the model. The changed text does not repeat this;
it is inherited from the surrounding document.

**(1c) The gate for an operator built from a spec.** Here the record's operator has kind `spec`, the record's
mathematical object is H_spec of the record's declared spec, and Proposition 1 is applied to H_spec (Lemma 3 (v)).
The code requires three things jointly:

  (i) `spec is not None` and, from the pre-existing check at the top of the function,
      `subj["spec_sha256"] == spec.sha256()` — the certificate concerns the same declared model;
  (ii) `declared`, i.e. the certificate's S2 radii refer to the declared model — so ρ_cert ≤ λ₂(H_spec) and not
      λ₂ of some floating-point build H_ref of the certificate's producer;
  (iii) `int(n) == int(spec.dim)` — the certificate's claim concerns the whole space of the spec.

Granting (i) and the hypothesis **H-spec-hash** (the spec digest determines the mathematical model H_spec), (ii)
gives ρ_cert ≤ λ₂(H_spec) for *that* model, which by (i) is the record's model. (iii) is needed because a spec can
be block-decomposed: a certificate of a block of dimension n of the same spec would satisfy (i) and (ii) and would
bound λ₂ of the block, which can exceed λ₂(H_spec) (the second eigenvalue of a block is in general not the second
eigenvalue of the whole). With n = spec.dim the only subspace of that dimension is the whole space, so the
certificate's operator is H_spec. Hence ρ_cert ≤ λ₂(H_spec), the quantity of Proposition 1 for a spec record, and no
shift subtraction is required or performed (shift stays 0.0). The exclusion of a sector certificate (`subj["sector"]
is not None` → refuse) is the second, independent half of the same argument and is applied before the kind split, so
it also protects the matrix branch.

Remark on sufficiency of (iii): dimension equality alone would not establish "whole space" if a spec could present
a *proper* invariant block of dimension exactly spec.dim; it cannot, since a proper subspace has dimension < dim. So
(iii) together with the sector refusal is sufficient under the stated reading. The condition is however **stronger
than needed in one direction and weaker in another**: it is stronger in that a certificate of the whole space
recorded with `sector = None` but a dimension field absent would already have passed the earlier dimension check
vacuously (`dim is not None` guard); see Finding F3.

**(1d) The refusal without an operator entry.** `if operator is None: refuse`. This is the step that makes the
preceding arguments available at all: with `operator = None` there is no object against which to compare the
certificate's subject, and the pre-17c behaviour (accept on spec hash and dimension only) is exactly the
unsound path. The refusal is therefore necessary, and since `gap_from_certificate` is public API with
`operator` defaulting to None, an external caller that does not pass it gets a refusal and not a false bound: the
default is fail-closed. This is the correct direction for a safety gate.

**(1e) The unknown-kind branch.** `else: reason = f"unknown operator kind {operator.get('kind')!r}"` and refuse.
Any operator entry that is neither `matrix` nor `spec` yields no bound. Fail-closed, correct.

**(2) The plumbing.** `certify_variational` calls `_temple(..., refers_to, op_rec)` (variational.py 483–484) and
`_temple` calls `gap_from_certificate(gap_certificate, spec, n, operator)` (line 520 of the function body as given).
The argument added at the call site is `op_rec`, the record's operator entry, and it is received by `_temple` as its
new trailing parameter `operator` and forwarded unchanged. Two things must hold for the gate to bite: (a) the new
parameter is positional-last in both signatures and the call sites pass it positionally in the right slot — in
`_temple`'s signature the order is `(th_lo, th_hi, r, sigma, gap_hypothesis, gap_source, gap_certificate, spec, n,
assume, refers_to, operator)` and the call passes `(th_lo, th_hi, r, sigma, gap_hypothesis, gap_source,
gap_certificate, spec, n, assume, refers_to, op_rec)`, which matches slot for slot; (b) `op_rec` is the record's
operator entry, i.e. the dict that carries `kind` and, for a stored matrix, `matrix_sha256`. (b) is not visible in
the given excerpt — `op_rec` is constructed elsewhere in `certify_variational` — so this leg states it as the
hypothesis **H-oprec** and records it as unverified from the given material (Finding F1). Granting H-oprec, the
record's V3 status is governed by the gate of (1a)–(1e).

Note that the defaulting of `operator` to None in `_temple` as well means that any *other* caller of `_temple`
inside the package that was not updated would silently produce `NOT_CHECKED` for V3 (reason: "no operator to compare
the certificate's operator with") rather than a false bound. Again fail-closed; the given excerpt shows one call
site only.

**(3a) Proposition 1 with a certified ρ (stored matrix).** Proposition 1 is unchanged: for Hermitian H with
eigenvalues λ₁ ≤ λ₂ ≤ …, trial vector ψ ≠ 0, θ = ⟨ψ, Hψ⟩/⟨ψ, ψ⟩, r² = ⟨ψ, H²ψ⟩/⟨ψ, ψ⟩ − θ², and any real ρ with
θ < ρ ≤ λ₂,

    λ₁ ≥ θ − r²/(ρ − θ).

The round-17c change does not touch the inequality; it changes only *which* numbers may be substituted for ρ with
status CERTIFIED. Chaining the pieces for a stored matrix A with σ = 0 (no model shift on the record side): the gate
of (1a)–(1b) gives ρ_code ≤ λ₂(A), where ρ_code is the value returned in `g["rho"]`. The code then forms
ρ_eff = ρ_code (σ = 0 branch: `float(rho)`), checks `th_hi < rho_eff`, and since θ ≤ θ_hi < ρ_eff = ρ_code the
hypothesis θ < ρ of Proposition 1 holds with ρ := ρ_code; and ρ_code ≤ λ₂(A) is the second half. The monotone
substitution step — that the bound is non-increasing in ρ when ρ is replaced by a smaller admissible value, so that
using ρ_code ≤ λ₂ in place of λ₂ is safe, and that θ may be replaced by θ_lo ≤ θ and θ_hi ≥ θ in the right places —
is the content of the existing Lemma 3 (v) / Proposition 1 chain and is unchanged. Explicitly: the map
ρ ↦ θ − r²/(ρ − θ) is increasing in ρ on ρ > θ, so a smaller ρ gives a smaller (safer) bound; and
t ↦ t − r²/(ρ_eff − t) is increasing in t on t < ρ_eff, so replacing θ by θ_lo ≤ θ in the first term and by θ_hi ≥ θ
in the denominator's subtrahend both lower the result. Hence

    λ₁(A) ≥ θ − r²/(ρ_code − θ) ≥ θ_lo − r²/(ρ_code − θ_hi),

and the floating-point steps at 546–551 round every piece in the safe direction (r² up at 546, the denominator
`sub_down(rho_eff, th_hi)` down at 547, the quotient up by `nextafter(·, inf)` at 547, the subtraction
`sub_down(th_lo, corr)` down at 548, the relative 8u step away from zero at 551). The arithmetic of 546–551 is
unchanged by this round and is re-derived here only to the extent of confirming the directions; the new content is
solely that ρ_code is now certified to belong to the right operator.

**(3b) Proposition 1 with a certified ρ (spec operator).** With σ > 0 the record's object is H_spec, the gate of
(1c) gives ρ_code ≤ λ₂(H_spec), and the code computes ρ_eff = `sub_down(ρ_code, σ)` at 537. The statement of
Lemma 3 (v) as it stands reads: if θ_hi < ρ − σ with ρ ≤ λ₂(H_spec), then

    λ₁(H_spec) ≥ θ_lo − r²/(ρ − σ − θ_hi) − σ   for any r ≥ r_stored + σ,

and the code passes r = r_stored + σ (line 426). Substituting ρ := ρ_code, which (1c) certifies satisfies
ρ_code ≤ λ₂(H_spec), the hypothesis of Lemma 3 (v) is met exactly when the code's check `th_hi < rho_eff` passes,
since ρ_eff ≤ ρ_code − σ by Lemma N and θ_hi < ρ_eff implies θ_hi < ρ_code − σ. (The implication runs in the safe
direction: the code's ρ_eff is a *lower* bound on ρ_code − σ, so passing the code's check is at least as strong as
the mathematical hypothesis. Conversely the code may refuse where the mathematics would allow — a loss of
completeness, never of soundness.) The subsequent bound uses ρ_eff ≤ ρ_code − σ in the denominator, which by the
monotonicity of (3a) only lowers the result; so the computed `lower` is at most the quantity of Lemma 3 (v), hence
at most λ₁(H_spec). The two subtractions of σ — once inside ρ_eff at 537, once from `lower` at 549–550 — are the two
distinct σ's of the displayed inequality (the shift of the Rayleigh quotient and the shift of the final bound) and
are not a double count: the displayed formula contains ρ − σ − θ_hi in the denominator and a trailing − σ.

Note that for a spec record the gate of (1c) forbids a shift subtraction inside `gap_from_certificate` (shift stays
0.0 there, since the branch that sets it is the `matrix` branch). This is correct and not an omission: the
certificate's radii already refer to the declared model (condition (ii)), so ρ_cert already bounds λ₂(H_spec)
directly, and the record's own σ is applied afterwards by `_temple` at 537. Applying the certificate's model shift
as well would be sound (it would only lower ρ) but is unnecessary; applying *neither* would be the error, and that
is not what happens.

**(3c) The V3 status rule.** The rule as changed reads: status CERTIFIED when ρ is a certified lower bound on λ₂
read from a certificate of a 'lowest' claim on the same operator, "which the code checks (since review round 17c):
the same matrix hash for a stored matrix, the same spec hash and the whole space of the spec with radii that refer
to the declared model for an operator built from a spec, and no sector block"; CERTIFIED_UNDER_HYPOTHESIS with the
named hypothesis `declared_gap` otherwise. Re-deriving the correspondence:

  * CERTIFIED is set in `_temple` only on the path `g = gap_from_certificate(...)`, `if g["ok"]: rho = …;
    certified = True`, and `status = "CERTIFIED" if certified else "CERTIFIED_UNDER_HYPOTHESIS"`. So CERTIFIED
    requires `ok = True`, which by (1a)–(1e) requires exactly: an operator entry present; no sector; kind in
    {matrix, spec}; for matrix, matching truthy `matrix_sha256`; for spec, `spec is not None`, `declared`, and
    n == spec.dim; and, from the pre-existing checks, matching spec hash when a spec is declared, matching dimension
    when the certificate records one, claim kind 'lowest', S2 and S3 CERTIFIED, finite radii. The changed sentence
    of the statement names the first group; it does not name the pre-existing group, which is correct since the
    sentence is about what round 17c added.
  * The "otherwise" branch: if `g["ok"]` is False and `gap_hypothesis` is not None, ρ comes from the declared
    hypothesis, `hyps` gains `{"name": "declared_gap", …}`, status is CERTIFIED_UNDER_HYPOTHESIS and the text
    contains "UNDER THE DECLARED HYPOTHESIS". If `g["ok"]` is False and `gap_hypothesis` is None, ρ stays None and
    the statement is NOT_CHECKED with reason code NEEDS_DEPENDENCY, the reason text including the gate's refusal
    reason. The statement's word "otherwise" therefore covers two outcomes, CERTIFIED_UNDER_HYPOTHESIS and
    NOT_CHECKED, and names only the first. See Finding F2: this is a wording imprecision, not an unsound bound,
    because NOT_CHECKED carries no bound at all.
  * Soundness of the whole rule: on the CERTIFIED path, ρ_code ≤ λ₂ of the record's operator by (1a)–(1c), so the
    emitted bound is a true lower bound on λ₁ by (3a)/(3b) — no hypothesis is left for the reader to discharge, so
    CERTIFIED is the right status. On the CERTIFIED_UNDER_HYPOTHESIS path, ρ is the producer's declared number; the
    bound is true iff ρ ≤ λ₂, and the record names that hypothesis, which is what the status means. The two statuses
    are therefore correctly separated by exactly the predicate "the code established the operator identity".

**(3d) Lemma 5's quantity for a spec operator.** The changed section-3 text reads: "for a spec operator H is the
floating-point build H_ref, not H_spec: `theta_source_vs_contracted` is an audit quantity, not a certified
statement." Lemma 5 bounds |θ(ψ) − θ(ψ̂)| by (2 r(ψ̂)‖ψ̂‖e + (‖H‖ + |θ(ψ̂)|)e²)/(‖ψ̂‖ − e)², where r(ψ̂), θ(ψ̂) and
‖H‖ are formed for the operator that the code actually applies. The code applies the stored build: `residuals` and
`rayleigh_interval` act on H_ref, and the norm bound used at line 452 is the adapter's, i.e. a bound on ‖H_ref‖.
Therefore the inequality the code's `dth` instantiates is Lemma 5 with H := H_ref, and the displayed quantity
θ(ψ), θ(ψ̂) are Rayleigh quotients of H_ref. Writing H_spec there would be an error of two kinds: the residual r(ψ̂)
the code has is the H_ref residual, and the norm bound is the H_ref norm bound; neither is adjusted by σ. The change
therefore removes a mismatch rather than introducing one. Its consequence — that `theta_source_vs_contracted` is an
audit quantity and not a certified statement — follows because the certified statements V1–V3 are about H_spec (for
a spec record) while `dth` is about H_ref, and no σ-correction is applied to `dth`; so `dth` cannot be read as a
statement about H_spec without adding σ-terms, and the document correctly declines to certify it. This leg confirms
that the recorded status of `theta_source_vs_contracted` must not be CERTIFIED; the given excerpt does not show the
line that sets it, so the confirmation is of the document's claim, not of the code (Finding F4).

**(3e) The section 3 line numbers.** The changed section 3 asserts a line mapping "at the evidence commit of
section 6". Checked against the function bodies given here: `gap_from_certificate` is stated as 174–259 and the
given body is headed "lines 174–259"; `_temple` is stated as 507–561 and the given body is headed "lines 507–561".
Within `gap_from_certificate` the claimed sub-ranges are: the operator identity at 197–227, the second smallest
lower endpoint at 243, the k = 1 path at 248–253, the model shift subtracted at 254–256. Counting from 174 at the
`def` line through the given body: the block that begins `if operator is None:` and ends with the `out[
"operator_identity"] = …` assignment occupies the lines that follow the dimension check and precede the 'lowest'
claim check — that is the 17c-added block, and it is the block the document calls "the operator identity". Its
extent in the given text is 31 physical lines, which is consistent with 197–227 only if the two-line
`operator_identity` assignment is counted as the last of the range and the leading `if operator is None:` as the
first; the count 227 − 197 + 1 = 31 matches exactly. `lows = np.sort(sub_down(mu, rad))` / `rho = float(lows[1])`
falls at the position the document calls 243; the `else:` k = 1 path spans six lines, consistent with 248–253; the
`if shift > 0:` block spans three lines, consistent with 254–256. The last line of the function (`return out`) is
then 259. The mapping is **consistent with the given text**, but this leg cannot verify absolute line numbers
without the file: the given excerpts are headed with the ranges they are claimed to occupy, so the check is of
internal consistency only (Finding F5). The same reservation applies to the variational.py numbers 398–417, 425–428,
478, 483–484 and to the enclosure.py numbers 817–867, which no given text pins down.

**(4) The two reproductions of the reviewers' findings, against the new code.** Both are decided here by following
the code path exactly; each is an exact instance a reader can repeat.

*Reproduction A (reviewer A, F17c-A-3).* Record: operator a stored matrix A = diag(0, 1, 2, 3) (n = 4), trial state
ψ = (1, 0.3, 0, 0), no spec (spec = None), σ = 0. Certificate: a 'lowest' claim on B = diag(0, 10, 20, 30) with
S2 and S3 CERTIFIED, k = 2, enclosures centred at 0 and 10 with tiny radii, so the second smallest lower endpoint is
ρ_cert ≈ 10 (exactly: with radii 0, `sub_down(10.0, 0.0) = 10.0`, so ρ_cert = 10.0). The certificate's subject
records `operator = {"dimension": 4, "matrix_sha256": h_B}` and no sector.

  Pre-17c: `spec is None` so the spec-hash check is skipped; `dim = 4 == n`; claim kind 'lowest'; S2/S3 CERTIFIED;
  mu.size = 2 ≥ 2; ρ = 10.0 returned with ok = True. `_temple` with θ_hi ≈ (0·1² + 1·0.3²)/(1 + 0.09) =
  0.09/1.09 = 0.0825688073394495…, r ≈ 0.27…, ρ_eff = 10.0: the check 0.0826 < 10.0 passes, corr ≈ 0.0749/9.917 ≈
  0.00756, lower ≈ 0.0826 − 0.00756 ≈ 0.0750 > 0 = λ₁(A), **status CERTIFIED with a false lower bound** — λ₁(A) = 0
  is below the certified 0.075. This is the reviewers' finding, reproduced exactly: the true second eigenvalue of A
  is λ₂(A) = 1, and Temple with the true ρ = 1 gives 0.0826 − 0.0749/0.9174 ≈ −0.00907 ≤ 0, as it must.

  At 05b3795: `operator` is passed as the record's entry `{"kind": "matrix", "matrix_sha256": h_A}` with h_A ≠ h_B.
  Execution reaches `if operator.get("kind") == "matrix":`, sets `mine = h_A`, `theirs = h_B`, and since
  `mine != theirs` returns with ok = False and reason "the certificate's matrix hash differs from the stored
  operator's (or it records none)". `_temple` then has `g["ok"]` False; with no `gap_hypothesis` the statement is
  NOT_CHECKED (NEEDS_DEPENDENCY) carrying that reason; with a declared `gap_hypothesis = ρ` the statement is
  CERTIFIED_UNDER_HYPOTHESIS and names `declared_gap`. **Exact outcome: no CERTIFIED V3, no bound asserted
  unconditionally. The finding is closed by the change.**

*Reproduction B (reviewer C, F38-C-29).* Record: operator the stored matrix A′ = diag(0, 0.1, 6, 7, 8, 9) (n = 6),
ψ = e₀ + 0.6e₁ = (1, 0.6, 0, 0, 0, 0), σ = 0. Certificate: a 'lowest' claim with k = 2 on B′ = diag(0, 5, 6, 7, 8, 9),
S2/S3 CERTIFIED, enclosures at 0 and 5 with radii 0, so ρ_cert = 5.0; subject records dimension 6, `matrix_sha256`
h_{B′}, no sector.

  Pre-17c: accepted, ρ = 5.0. θ = (0·1 + 0.1·0.36)/(1 + 0.36) = 0.036/1.36 = 0.0264705882352941…; r² = ⟨ψ,H²ψ⟩/⟨ψ,ψ⟩
  − θ² = (0 + 0.01·0.36)/1.36 − θ² = 0.0026470588235294… − 0.00070069… = 0.0019463667820069…; Temple with ρ = 5:
  λ₁ ≥ 0.0264705882 − 0.0019463668/(5 − 0.0264705882) = 0.0264705882 − 0.000391244 = 0.0260793…, i.e. a certified
  λ₁ ≥ 0.026, while λ₁(A′) = 0. **False.** With the true ρ = λ₂(A′) = 0.1 the bound is
  0.0264705882 − 0.0019463668/(0.1 − 0.0264705882) = 0.0264705882 − 0.0264705882 = 0 exactly (the two-level
  equality case of Proposition 1, ψ lying in the span of e₀, e₁), which is the sharp and true statement.

  At 05b3795: the same matrix-hash comparison fires (h_{A′} ≠ h_{B′}), ok = False, reason as above, V3 is
  NOT_CHECKED or CERTIFIED_UNDER_HYPOTHESIS. **Exact outcome: the false CERTIFIED is gone.** Note that this
  instance is the sharper of the two: the true Temple bound with the correct ρ is exactly 0, so any ρ above λ₂
  produces a strictly positive, strictly false lower bound — the gate is doing load-bearing work, not merely
  tightening slack.

  Both reproductions assume H-oprec (the record's operator entry carries kind `matrix` and the stored matrix's
  digest) and H-hash (distinct matrices give distinct digests). Under those hypotheses the outcomes above are forced
  by the code as given.

**(5) Completeness of the gate: what it does not catch.** Re-derived here for the record, since the statement now
claims "which the code checks". The gate establishes operator identity for kind `matrix` (by digest) and for kind
`spec` (by spec digest plus whole-space). It does *not* check that the certificate's trial-space convention,
ordering or basis matches the record's; it relies on the digest covering the canonical serialisation. It does not
check that the certificate's k eigenvalues are the k *lowest* of the record's operator beyond what the 'lowest'
claim and S3 CERTIFIED already assert. And for kind `matrix` with `declared` true, it trusts the certificate's
recorded `model_shift` (H-shift-2norm). These are the hypotheses the changed text leans on; the first two are
inherited from the certificate's own documents and are outside this leg's scope, the third is new with this round
and is recorded as Finding F6.

### Findings

**F1 — `op_rec` is not exhibited (hypothesis H-oprec unverified from the given material).** The call
`_temple(..., refers_to, op_rec)` at variational.py 483–484 passes `op_rec`, but the construction of `op_rec` in
`certify_variational` is not in the given excerpt. The whole soundness argument of (1a)–(1c) rests on `op_rec`
carrying `kind` ∈ {matrix, spec} and, for matrix, the digest of the *stored* matrix of this record. If `op_rec`
were, for instance, built from the certificate's own subject, the gate would compare the certificate with itself and
pass vacuously. Counterexample: none — no instance inside the hypotheses is exhibited; this is an unverified
hypothesis, not a demonstrated failure. Severity: the gate is only as sound as `op_rec`.

**F2 — "otherwise" in the V3 status sentence covers two statuses, only one named.** The changed statement says
status is "CERTIFIED_UNDER_HYPOTHESIS with the named hypothesis `declared_gap` … otherwise". The code's otherwise
splits: with `gap_hypothesis` present → CERTIFIED_UNDER_HYPOTHESIS; with `gap_hypothesis` None → NOT_CHECKED with
reason code NEEDS_DEPENDENCY (`_temple`, the `if rho is None:` branch). Exact instance: a record with
`gap_certificate` a certificate whose matrix hash differs and `gap_hypothesis = None` produces
`{"id": "V3.temple_lower", "status": "NOT_CHECKED", "reason_code": "NEEDS_DEPENDENCY"}`, not
CERTIFIED_UNDER_HYPOTHESIS. No bound is asserted on that path, so no bound is wrong; the statement's wording is
incomplete. Remark only.

**F3 — the dimension check is vacuous when the certificate records no dimension.** `dim = (subj.get("operator") or
{}).get("dimension")`; `if dim is not None and int(dim) != int(n)`. A certificate whose subject omits `dimension`
skips that check. For kind `matrix` this is harmless: the digest comparison then carries the identity, and a digest
match implies the same matrix and hence the same dimension. For kind `spec` the later check `int(n) != int(spec.dim)`
compares n with the *record's* spec dimension, not with the certificate's, so a certificate of the same spec that
omits `dimension` and in fact concerns a block would pass (i) and (iii) — (iii) tests the record's n against
spec.dim, which says nothing about the certificate. The sector refusal is then the only thing standing between such
a certificate and acceptance. Exact instance: spec S with `S.dim = 6`, record n = 6 (whole space); certificate of
the same spec, `subject = {"spec_sha256": S.sha256(), "operator": {}}` (no `dimension`), `sector = None`, S2 radii
"declared model (spec)", concerning in truth a 4-dimensional invariant block of S with second block-eigenvalue 5
while λ₂(H_spec) = 0.1. Then (i) passes, `dim is None` so the dimension check is skipped, `sector is None` so the
sector refusal does not fire, `declared` is true, and `int(n) == int(spec.dim)` is 6 == 6, true. ok = True with
ρ = 5 > λ₂(H_spec) = 0.1 — a false certified bound. Whether such a certificate can be produced by the package is
outside what the given material shows; the producer would have to omit `dimension` and record `sector = None` for a
block. **If the package's own S-certificates always record `sector` for a block, this instance is unreachable and
the finding is an observation about the gate's logic rather than a live defect.** The changed text's parenthesis
"(dimension `spec.dim`, so that no other block of the same spec and dimension qualifies)" asserts the stronger
reading that the certificate's dimension is being compared; the code compares the record's n. **This is a GAP: the
step "the certificate concerns the whole space" is not established by `int(n) == int(spec.dim)` alone.**

**F4 — the status of `theta_source_vs_contracted` is asserted, not shown.** The changed section 3 says it "is an
audit quantity, not a certified statement". The lines that emit it (438–458) are not in the given excerpt, so this
leg re-derives only that it *must not* be CERTIFIED for a spec record (3d) and cannot confirm that the code records
it as such. Counterexample: none.

**F5 — absolute line numbers are self-reported.** Section 3 maps steps to line numbers at the evidence commit. The
given function bodies are headed with the ranges 174–259 and 507–561, so the sub-ranges 197–227, 243, 248–253,
254–256, and the extents of `_temple` at 537, 540, 546, 547, 548, 549–550, 551, are checked only for internal
consistency with those headings — which they satisfy. The numbers 398–417, 425–428, 478, 483–484 (variational.py)
and 817–867 (enclosure.py) are not pinned by any given text. Counterexample: none.

**F6 — the certificate's `model_shift` is trusted in the spectral norm (H-shift-2norm).** For kind `matrix` with
`declared` true, the Weyl step of (1b) needs ‖A − H_spec‖₂ ≤ ε with ε the recorded `model_shift`. The code checks
only that ε is finite and non-negative. Exact instance of the failure mode (outside the hypotheses, hence an
observation): a certificate recording `model_shift = 0.1` where the true spectral distance is 1.0, for
A = diag(0, 1, 2, 3) and H_spec = diag(0, 2, 3, 4) with digest of A recorded; then ρ_cert = λ₂(H_spec) − 0 = 2,
ρ = `sub_down(2.0, 0.1)` = 1.9 > λ₂(A) = 1, and V3 would certify λ₁ ≥ θ − r²/(1.9 − θ) with a ρ above λ₂(A). The
instance violates the meaning of `model_shift`, so it is an observation about an unchecked external hypothesis, not
a counterexample inside the stated hypotheses. The changed text states the hypothesis ("with ‖A − H_spec‖₂ at most
its model shift ε") without marking it as unchecked.

**F7 — no finding against the arithmetic of the shift subtraction.** `sub_down(rho, shift)` rounds down, the safe
direction for a lower bound on λ₂, by Lemma N; `shift > 0` is the only trigger; a shift of exactly 0 leaves ρ alone,
which is correct. Edge case checked: ρ_cert = 1.0, ε = 2⁻¹⁰⁷⁴ (the smallest positive subnormal). Exact arithmetic:
1.0 − 2⁻¹⁰⁷⁴ is not a binary64 number; the two neighbours are `nextafter(1.0, -inf)` = 1 − 2⁻⁵³ and 1.0. Lemma N
gives `sub_down` ≤ the exact value, so the returned value is 1 − 2⁻⁵³ (or smaller), which is below 1 − 2⁻¹⁰⁷⁴.
Direction correct, with slack 2⁻⁵³ − 2⁻¹⁰⁷⁴. Counterexample: none.

**F8 — the shift is subtracted after the k-branch, so it applies to both branches.** The `if shift > 0:` block sits
after both the k ≥ 2 and k = 1 assignments to `rho`, so S3's `next_eigenvalue_lower_bound` is shifted too. This is
required: that bound also refers to the certificate's declared model when `radius_refers_to` says so. Had the
subtraction been placed inside the k ≥ 2 branch only, a k = 1 certificate with a declared-model radius convention
would have given an unshifted ρ. The placement is correct. Counterexample: none.

**F9 — `declared` is read from S2's evidence only.** `s2ev = (cert.statement("S2.eigenpairs") or {}).get("evidence")
or {}` and `declared = s2ev.get("radius_refers_to") == "declared model (spec)"`. The k = 1 path takes ρ from S3's
evidence, whose radius convention is assumed to agree with S2's. If a certificate could record S2 radii against the
stored matrix and an S3 next-eigenvalue bound against the declared model, `declared` would be False, no shift would
be subtracted, and ρ would be a bound for the wrong operator. Exact instance (outside the hypotheses, since the
S2/S3 documents presumably fix one convention per certificate): S2 evidence `radius_refers_to = "stored matrix"`,
S3 evidence `next_eigenvalue_lower_bound = 2.0` referring to H_spec with ‖A − H_spec‖₂ = 0.5 and λ₂(A) = 1.5; then
shift = 0, ρ = 2.0 > 1.5 = λ₂(A). Observation, not a violation inside the stated hypotheses.

**F10 — fail-closed defaults.** `operator: Optional[Dict[str, Any]] = None` in both `gap_from_certificate` and
`_temple`. Any caller that does not pass it gets a refusal, never a bound. The default is the safe one.
Counterexample: none.

### Verdict

* **(1) The operator-identity gate in `gap_from_certificate` (refusal without an operator entry; sector refusal;
  matrix branch by `matrix_sha256`; spec branch by spec hash, whole space and declared-model radii; the shift
  subtraction, rounded down):** AGREES-WITH-REMARKS — the matrix branch, the sector refusal, the None refusal, the
  unknown-kind refusal and the `sub_down` shift subtraction are re-derived with the same constants and the same
  rounding direction; the remarks are the unchecked external hypotheses H-hash and H-shift-2norm (F6) and the
  convention coupling of F9.
* **(1c) The spec branch's "whole space" step as the text states it:** GAP — the code tests `int(n) ==
  int(spec.dim)`, which compares the *record's* dimension with the spec's and does not establish that the
  *certificate* concerns the whole space; the dimension check that would do so is skipped when the certificate's
  subject omits `dimension` (F3). The conclusion is true under the extra hypothesis that a block certificate always
  records a sector, which the changed text does not state.
* **(2) The passing of the record's operator entry (`certify_variational` → `_temple` → `gap_from_certificate`):**
  AGREES-WITH-REMARKS — the signatures and the call line up slot for slot and the forwarding is unchanged; the
  remark is that `op_rec`'s construction is not exhibited (F1), so the chain is sound conditional on H-oprec.
* **(3a)/(3b) Proposition 1 with a certified ρ, stored matrix and spec operator:** AGREES — the monotonicity in ρ
  and in θ, the substitution of ρ_code for λ₂, the two σ's of the spec route and every rounding direction at
  537–551 are re-derived with the same constants; the gate supplies exactly the hypothesis ρ ≤ λ₂ that Proposition 1
  needs.
* **(3c) The V3 status rule:** AGREES-WITH-REMARKS — CERTIFIED iff the gate returned ok, which is exactly the
  predicate the changed sentence describes; the remark is that "otherwise" silently covers NOT_CHECKED as well as
  CERTIFIED_UNDER_HYPOTHESIS (F2), which asserts no bound and so cannot be unsound.
* **(3d) Lemma 5's quantity for a spec operator (H_ref, not H_spec):** AGREES — the code's `dth` is built from the
  H_ref residual and the adapter's H_ref norm bound with no σ-correction, so H_ref is the operator of the
  inequality, and the consequence that `theta_source_vs_contracted` cannot be a certified statement about H_spec
  follows; the emitting lines are not in the given material (F4).
* **(3e) The section 3 line numbers at the evidence commit:** AGREES-WITH-REMARKS — internally consistent with the
  ranges the given excerpts are headed with (174–259, 507–561, and the sub-ranges); the remaining numbers are not
  pinned by any given text (F5).
* **(4) The two reproductions:** AGREES — both reviewers' instances are reproduced exactly and both are refused by
  the new code at the matrix-hash comparison, with V3 falling to NOT_CHECKED or CERTIFIED_UNDER_HYPOTHESIS; the
  second instance shows the gate is load-bearing (the true bound there is exactly 0, so any ρ above λ₂ certifies a
  strictly false positive lower bound).

**Verdict: GAP — the gate closes both reported findings and every re-derived bound rounds in the safe direction, but the spec branch's "whole space" step is not established as the changed text states it: `int(n) == int(spec.dim)` compares the record's dimension, not the certificate's, and the certificate's dimension check is skipped when its subject omits `dimension`, so acceptance of a whole-space certificate rests on the unstated hypothesis that a block certificate always records a sector (F3); the matrix branch, the shift subtraction and Proposition 1 with a certified ρ are AGREES.**
