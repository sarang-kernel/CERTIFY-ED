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
