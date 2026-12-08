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
