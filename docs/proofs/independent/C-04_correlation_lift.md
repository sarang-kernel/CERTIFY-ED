# Independent re-derivation: C-04 (lift of observables through the sector isometry)

Not a human check. Written from sections 1 and 3 of `docs/proofs/C-04_correlation_lift.md` only (section 2 read
afterwards; the comparison is at the end). Notation: V (n × d_s) the producer's sector basis, ι ≥ ‖VᴴV − I‖₂ with ι < 1,
H_s the supplied block, P_s the spectral projector of H_s on the cluster (rank g), O Hermitian on the full space, Õ :=
VᴴOV, Õ_h the stored Hermitian part of fl(Vᴴ fl(OV)), Π_V := V P_s Vᴴ, Π_Q := Q P_s Qᴴ with V = QM the polar
decomposition, δ := 1 − √(1 − ι). Classical facts used: Higham (2002) Lemma 3.1 (any summation order), Lemma 3.3 (γ_j +
γ_k + γ_jγ_k ≤ γ_{j+k}), Lemma 3.5 (complex product: |fl(xy) − xy| ≤ √2 γ₂ |x||y|), §3.6; the polar decomposition; ‖AB‖₁
≤ ‖A‖₁‖B‖₂ and |tr(AB)| ≤ ‖A‖₁‖B‖₂ (Hölder for Schatten norms); ‖Z‖₁ ≤ rank(Z)·‖Z‖₂.

## Proofs

**Polar factor.** The eigenvalues of VᴴV lie in [1 − ι, 1 + ι] ⊂ (0, 2), so M := (VᴴV)^{1/2} is Hermitian positive
definite with spectrum in [√(1−ι), √(1+ι)] and Q := VM⁻¹ satisfies QᴴQ = M⁻¹VᴴVM⁻¹ = I, range Q = range V.
‖M − I‖₂ = max(1 − √(1−ι), √(1+ι) − 1) = 1 − √(1−ι) = δ because t ↦ √t is concave (the chord from 1−ι to 1+ι lies
below the graph, so 1 − √(1−ι) ≥ √(1+ι) − 1). ‖M‖₂ ≤ √(1+ι).

**Lemma 0.** tr(P_s VᴴOV) = tr(V P_s Vᴴ O) = tr(Π_V O) (cyclicity). Π_Q² = Q P_s (QᴴQ) P_s Qᴴ = Π_Q, Π_Qᴴ = Π_Q,
rank Π_Q = rank P_s = g (Q is injective, Qᴴ surjective onto ℂ^{d_s}), range Π_Q ⊂ range Q = range V. If ι = 0 then
M = I, V = Q; if moreover ν = 0 then HV = VH_s, so range V is H-invariant, H restricted to range V is V H_s Vᴴ, and
its spectral projector on the cluster is V P_s Vᴴ = Π_V = Π_Q. ∎

**Lemma 1 (compression rounding).** Write W := fl(OV) and Õ_fl := fl(VᴴW).
(a) Entry (OV)_{ik} = Σ_j O_{ij}V_{jk} is an inner product with at most w_O nonzero terms (the nonzeros of row i
of O); zero terms are added exactly. Real data: |W − OV| ≤ γ_{w_O} |O||V| entrywise (Higham eq. (3.5), valid for
every summation order). Complex data: each product carries a relative error ≤ √2 γ₂ ≤ γ₃ (Lemma 3.5) and the
recursive summation of m complex terms carries factors (1 + θ), |θ| ≤ γ_{m−1} (complex addition is rounded
componentwise, so |fl(z) − z| ≤ u|z| and Lemma 3.1 applies verbatim), hence |W − OV| ≤ c_{w_O} |O||V| with
c_m := (1 + γ₃)(1 + γ_{m−1}) − 1 ≤ γ_{m+2} (Lemma 3.3).
(b) Entry (VᴴW)_{lk} = Σ_i conj(V_{il}) W_{ik} has at most w_V nonzero terms (nonzeros of column l of V), so
|Õ_fl − VᴴW| ≤ c_{w_V} |V|ᵀ|W| with c_m = γ_m (real) or ≤ γ_{m+2} (complex).
(c) Õ_fl − Õ = Vᴴ(W − OV) + (Õ_fl − VᴴW), so entrywise
|Õ_fl − Õ| ≤ (c_{w_O} + c_{w_V}(1 + c_{w_O})) |V|ᵀ|O||V| = ((1 + c_{w_O})(1 + c_{w_V}) − 1) |V|ᵀ|O||V|.
Real: (1+γ_a)(1+γ_b) − 1 ≤ γ_{a+b} = γ̇_{a+b}. Complex: ≤ (1+γ_{a+2})(1+γ_{b+2}) − 1 ≤ γ_{a+b+4} ≤ 2γ_{a+b+4} = γ̇_{a+b}.
Hence ‖Õ_fl − Õ‖_F ≤ γ̇_{w_O+w_V} ‖ |V|ᵀ|O||V| ‖_F (the Frobenius norm is monotone in the absolute entries).
*Caution for the complex case:* the shortcut "γ̇_a + γ̇_b + γ̇_aγ̇_b ≤ γ̇_{a+b}" is false for the project's
γ̇_m = 2γ_{m+4} (a = b = 1: 2γ₅ + 2γ₅ ≈ 20u > 2γ₆ ≈ 12u); the composition has to be done with Higham's constants,
as above, and then the stated constant holds with room to spare (γ_{a+b+4} ≤ γ̇_{a+b}/2).
(d) Hermitian part. Õ is exactly Hermitian (O Hermitian as stored). Õ_h = fl((Õ_fl + Õ_flᴴ)/2): the halving is
exact (no underflow), the addition is rounded componentwise, so Õ_h = 𝓗(Õ_fl) + E₃ with |E₃| ≤ u |𝓗(Õ_fl)| entrywise,
where 𝓗(Z) = (Z + Zᴴ)/2. Since 𝓗 is linear, 𝓗(Õ) = Õ and ‖𝓗(Z)‖_F ≤ ‖Z‖_F,
‖Õ_h − Õ‖_F ≤ ‖𝓗(Õ_fl − Õ)‖_F + ‖E₃‖_F ≤ ‖Õ_fl − Õ‖_F + u ‖Õ_fl‖_F ≤ γ̇_{w_O+w_V} ‖|V|ᵀ|O||V|‖_F + u ‖Õ_fl‖_F,
which is ≤ r_c as stated (the factor (1 + u) is slack); ‖·‖₂ ≤ ‖·‖_F. Exact Hermiticity of Õ_h: rounding commutes
with conjugation and with the swap of the two summands, so fl((a + b̄)/2) and fl((b + ā)/2) are conjugate; the
diagonal fl((a + ā)/2) = Re a is exact. ∎

**Proposition 1 (isometry term).** Π_V − Π_Q = Q(M P_s M − P_s)Qᴴ and M P_s M − P_s = (M − I)P_s M + P_s(M − I).
For any Z, |tr(Q Z Qᴴ O)| = |tr(Z QᴴOQ)| ≤ ‖Z‖₁ ‖QᴴOQ‖₂ ≤ ‖Z‖₁ ‖O‖₂ (QᴴOQ is a compression by an isometry).
Both summands have rank ≤ g, so ‖(M − I)P_s M‖₁ ≤ g δ √(1+ι) and ‖P_s(M − I)‖₁ ≤ g δ, giving

    |tr(Π_V O) − tr(Π_Q O)| ≤ g ‖O‖₂ δ (1 + √(1+ι)) ≤ 2g ‖O‖₂ δ (1 + √(1+ι)).

The stated bound therefore holds with a factor 2 to spare (it is what one gets from rank(Π_V − Π_Q) ≤ 2g and
‖Π_V − Π_Q‖₂ ≤ ‖M P_s M − P_s‖₂ ≤ δ(1 + √(1+ι))). ∎

**Conclusion.** b₆ is a hypothesis (Theorem 6 in the block, for the stored Hermitian Õ_h with the norm bound
‖Õ_h‖₂ ≤ `inf_norm_upper(Õ_h)`): |v − tr(P_s Õ_h)| ≤ b₆. Then |tr(P_s Õ_h) − tr(P_s Õ)| ≤ ‖P_s‖₁ ‖Õ_h − Õ‖₂ = g ‖Õ_h − Õ‖₂
≤ g r_c (Lemma 1), and tr(P_s Õ) = tr(Π_V O) (Lemma 0): |v − tr(Π_V O)| ≤ b₆ + g r_c = b_V. Adding Proposition 1:
|v − tr(Π_Q O)| ≤ b_V + 2g‖O‖₂δ(1 + √(1+ι)) = b. The identification of range Π_Q with an eigenspace of H is not
claimed (it would need ν = 0, Lemma 0); the record states this. Non-Hermitian O: O = H + iK exactly (C-05 check),
tr(Π O) = tr(Π H) + i tr(Π K), the two real bounds add (|a + ib − (a' + ib')| ≤ |a − a'| + |b − b'|). ∎

## Code (current `certify_ed/correlations.py`)

Section 3 cites the line numbers of `track/new-statements`; in the current file `compress_operator` is 287–309,
`_isometry_term` 312–317, `certify_observable_lifted` 320–371, `certify_correlations_lifted` 374–419.
* Lemma 1: `OV = O @ V`, `Ot = V.conj().T @ OV` (sparse binary64, any accumulation order — covered); w_O = max row
  nonzeros of O (300), w_V = max column nonzeros of V (301, via csc); `absprod` = |V|ᵀ(|O||V|) computed in floating
  point with nonnegative data, so its entries are ≥ exact·(1 − γ_{w_O+w_V}) ≥ exact·(1 − γ̇_{w_O+w_V}): the factor
  `up(1/(1 − g_abs))` (305) restores an upper bound; `g_abs = gamma_dot(w_O + w_V, cplx)` is γ̇ (for the absolute
  product γ_{w_O+w_V} would do — conservative). `fro_upper` is an upper bound on the Frobenius norm of the stored
  data. Hermitian part 306 (`(Ot + Ot.conj().T) * 0.5`, exactly Hermitian; `eliminate_zeros` only drops stored
  zeros); rounding term `U * fro_upper(Ot) * (1 + 4U)` (308) = u‖Õ_fl‖_F with slack; the sum guarded by `up`
  (1 + 8u, covering the ≤ 5 unguarded roundings of 304–308: two in γ, two products, one addition).
  Returns `inf_norm_upper(Oh)` ≥ ‖Õ_h‖₂ (Hermitian).
* Proposition 1: `_isometry_term` (312–317): ∞ when ι ≥ 1; δ = `up(1 − sqrt(1 − ι)) + 4U` — the three roundings of
  1 − √(1 − ι) have absolute error ≤ 2u (1 − ι is exact for ι ≥ 1/2, else relatively accurate to u/2; √ correctly
  rounded; the final subtraction is exact by Sterbenz), so the +4U absolute term and the guard cover them; result
  `up(2 g O_norm δ (1 + sqrt(1 + ι)) (1 + 4U))` — 4 roundings covered by (1 + 4u)(1 + 8u).
* Conclusion: `certify_observable_lifted`: Hermiticity test `abs(Oc − Oc.conj().T).max() == 0` (331), i.e. O exactly
  Hermitian as stored; `certify_observable(ec, X, Oh, …, O_norm=Oh_norm)` (334) is b₆ with v = tr(XᴴÕ_hX) (its own
  rounding term inside); `O_norm = inf_norm_upper(Oc)` ≥ ‖O‖₂ (336); `bound_V = add_up(b₆, up(g·rnd))` (337),
  `bound = add_up(bound_V, iso_term)` (339). Non-Hermitian: `hermitian_parts` (347), recursion on the two parts,
  `add_up` of the bounds (357), `INCONCLUSIVE` when the parts were not formed exactly (362–365). All directions
  outward; `value` and the `statement` intervals are display only.
* `certify_correlations_lifted`: O_iO_j symmetrised as (O + Oᴴ)/2 for i ≠ j — exact only when O_iO_j is already
  Hermitian (commuting Hermitian factors on different sites: the product is Hermitian, so (O + Oᴴ)/2 = O with the
  halving of a doubled value exact; for a two-letter operator the Hermitian decomposition path is used).

### Comparison with section 2 (read after the above)

Lemma 0, Proposition 1 (via rank 2g), the Conclusion and the ‖O‖₂ ≤ ‖O‖_∞ remark agree with my derivation.
Lemma 1 (i), (iii), (iv) and the treatment of the floating-point absolute product agree.

**GAP (proof of Lemma 1 (ii), complex data).** Section 2 composes the two stages with "(1 + γ̇_a)(1 + γ̇_b) ≤ 1 + γ̇_{a+b},
the same for γ̇ since it is γ of a shifted index times a constant ≥ 1 applied consistently". For the project's
complex constant γ̇_m = 2γ_{m+4} this is false: with a = b = 1, (1 + γ̇₁)² − 1 = 4γ₅ + 4γ₅² ≈ 20u while
γ̇₂ = 2γ₆ ≈ 12u (checked numerically with `fp.gamma_dot`; the inequality fails for every pair of widths I tried,
e.g. (100, 100): 416u vs 408u). The doubling and the index shift do not commute with the composition. The
*statement* of Lemma 1 is nevertheless true: composing Higham's own constants (product error √2γ₂ ≤ γ₃, summation
γ_{m−1}, so each stage is ≤ γ_{m+2} relative to |·|-products) gives (1 + γ_{a+2})(1 + γ_{b+2}) − 1 ≤ γ_{a+b+4} ≤
γ̇_{a+b}/2 — see my proof of Lemma 1 (c). For real data the step is Higham's Lemma 3.3 and is correct. No
certified bound is affected (the constant in the code, `gamma_dot(w_O + w_V, cplx)`, is the one the corrected
proof justifies, with a factor 2 to spare); the correction is to the proof text only.

**Remarks.** (1) Proposition 1 holds with g in place of 2g (the two summands of M P_s M − P_s each have trace norm
≤ g‖·‖₂; my adversarial run confirms the sharper bound on 150 cases) — the code's 2g is conservative. (2) Section 3
line numbers are those of `track/new-statements`; current positions are listed above. (3) In Lemma 1 the code
applies γ̇ (complex) also to the absolute product's underestimation, where γ (real) suffices — conservative.

**Verdict: GAP** (invalid step in the proof of Lemma 1 for complex data; statement true by a different argument;
certified bounds unaffected).

### Runs

* `python docs/proofs/verify_C-04.py 5` (positional seed; fixed sizes): A 60, B 110, C 44, D 40; TOTAL 254 cases,
  0 violations (62 s).
* `python docs/proofs/independent/adversarial_C-04_correlation_lift.py --cases 150 --seed 61`: Lemma 1 150 cases
  (exact rationals; real/complex; ±1 cancellation rows, 1 ± 2⁻⁵², 0/1 sector bases, scales 10^±40, 2⁻⁴⁰), 0
  violations and Õ_h exactly Hermitian in all; Proposition 1 150 cases with the true ι up to 0.999 and g = d_s, 0
  violations for both the stated 2g bound and the sharper g bound; end to end `certify_observable_lifted` 47 cases
  (3 skipped: η ≥ 1 or ι ≥ 1), Hermitian and exactly decomposable non-Hermitian O, exact 0/1 and perturbed V, scales
  10^±30 and 2^±90, 0 violations (94 s).

## Re-derivation of the completion (2026-12-08)

Not a human check. Written from the current statement and the code of branch docs/d62-proofs only; the author's
completed proof not read; the comparison follows below once written.

### Proofs

**Lemma 1 (compression rounding), stage 1: Y := fl(OV).** Fix an output entry (i, k) of OV. The code forms
`O @ V` with O csr and V csr (line 302), so Y_ik is the sum of at most w_O products o_ij v_jk, each product and
each addition rounded once, in some order. Higham 2002 §3.1 (Lemma 3.1 plus Eq. 3.5) gives, for a real inner
product of a terms, |fl(Σ) − Σ| ≤ γ_a Σ|terms|. For complex data a complex product costs γ_2 in modulus beyond
the exact product and a complex addition is two real additions (one rounding each component, modulus bound
γ_1); Higham §3.6 gives |fl(Σ_{j≤a} p_j q_j) − Σ p_j q_j| ≤ √2 γ_{2a+2} Σ|p_j||q_j| ≤ γ_{a+4} Σ|p_j||q_j| for
a ≥ 1 and au ≤ 1/8 — I use only the weaker form γ_{a+4}, which is what the project's γ̇_a = 2γ_{a+4} dominates
(2γ_{a+4} ≥ γ_{a+4}). So in both cases, with the project constant,

    |Y_ik − (OV)_ik| ≤ γ̇_{w_O}/2 · (|O||V|)_ik ≤ h_{w_O} (|O||V|)_ik,  h_a := γ_{a+4} (complex), γ_a (real).

**Lemma 1, stage 2 and the composition.** Entry (k, l) of fl(VᴴY) (line 303) is a sum of at most w_V products
v̄_jk Y_jl, so |fl(VᴴY)_kl − (VᴴY)_kl| ≤ h_{w_V} (|V|ᵀ|Y|)_kl, and |Y| ≤ |O||V| + h_{w_O}|O||V| entrywise.
Writing Z := |V|ᵀ|O||V| ≥ 0,

    |fl(Vᴴ fl(OV))_kl − Õ_kl| ≤ [h_{w_V}(1 + h_{w_O}) + h_{w_O}] Z_kl.

The earlier finding is about exactly this step. For the real case h_a = γ_a and the standard identity
(1 + γ_a)(1 + γ_b) ≤ 1 + γ_{a+b} (Higham Lemma 3.3, valid for (a+b)u < 1) gives the composed factor ≤ γ_{w_O+w_V},
which is γ̇_{w_O+w_V} for real data: the real case needs nothing new. For complex data the product of the two
*project* constants γ̇_a γ̇_b is **not** what is needed; what is needed is the product of the two *Higham*
constants, (1 + γ_{w_O+4})(1 + γ_{w_V+4}) ≤ 1 + γ_{w_O+w_V+8}, and then

    γ_{w_O+w_V+8} ≤ 2γ_{w_O+w_V+4} = γ̇_{w_O+w_V}

whenever (w_O+w_V+8)u ≤ 1/2, because 2γ_{m+4} = 2(m+4)u/(1−(m+4)u) ≥ (m+8)u/(1−(m+8)u) = γ_{m+8} reduces to
2(m+4)(1−(m+8)u) ≥ (m+8)(1−(m+4)u), i.e. 2m+8 ≥ m+8 + (m+4)(m+8)u − 2(m+4)(m+8)u, i.e. m ≥ −(m+4)(m+8)u, true
for m ≥ 0. So the composed complex factor is ≤ γ̇_{w_O+w_V} with the project's own definition, by routing through
the Higham constants rather than by composing the doubled ones. The earlier finding (the doubled constants do not
compose: 20u vs 12u at a = b = 1) is correct as a criticism of that one line and is answered by this route; the
constant in the statement is unchanged. **Hypotheses needed:** (w_O+w_V+8)u < 1/2 (the code's `gamma` raises
below that); no underflow (stated); each product/addition rounded once (stated); for complex data the project's
γ̇ definition of `fp.gamma_dot`.

**Lemma 1, the Hermitian part and the u-term.** Õ is Hermitian, so for any M, ‖(M+Mᴴ)/2 − Õ‖_F ≤ ‖M − Õ‖_F
(the Hermitian part is the orthogonal projection of M onto the Hermitian subspace in the Frobenius inner
product, and Õ lies in it). Forming (Ot + Otᴴ)·0.5 in binary64 (line 311) rounds each entry once (the ·0.5 is
exact), so Õ_h = (M+Mᴴ)/2 + Δ with |Δ_kl| ≤ u |fl((M+Mᴴ)/2)_kl| ≤ u(|M_kl| + ...)/... — bounded entrywise by
u‖Õ_fl‖_F in Frobenius norm after summation, giving the term u‖Õ_fl‖_F(1 + u) of the statement, where Õ_fl := Ot.
This is the only place a (1 + u) appears; the code uses (1 + 4u) (line 313), which is larger. **Verdict on the
statement: the bound r_c holds.**

**The code's r_c is an upper bound on the statement's r_c.** The code never evaluates Z exactly; it evaluates
fl(|V|ᵀ(|O||V|)) (line 307) from upper moduli (abs_up). By the corollary of fp_modulus-up.md (moduli cost no
rounding count) the computed `absprod` is ≥ (1 − γ_{w_O+w_V}) Z entrywise, hence `fro_upper(absprod)`/(1 − g_abs)
with g_abs = γ̇_{w_O+w_V} ≥ γ_{w_O+w_V} is ≥ ‖Z‖_F, and line 310 multiplies by g_abs: `rnd` ≥ γ̇_{w_O+w_V}‖Z‖_F.
Line 313 adds U·fro_upper(Ot)·(1+4U) ≥ u‖Õ_fl‖_F(1+u) and applies `up` (one further ×(1+8u)). So the returned
`rnd` ≥ r_c. **Hypothesis needed and not stated:** no product m_ij m_j underflows, or else the corollary's
w·2⁻¹⁰⁷⁵ term; the statement says "no underflow", which covers it.

**Proposition 1 (isometry term).** Π_V − Π_Q = QMP_sMQᴴ − QP_sQᴴ = Q(MP_sM − P_s)Qᴴ. Write M = I + Δ,
‖Δ‖₂ ≤ δ. Then MP_sM − P_s = ΔP_s + P_sΔ + ΔP_sΔ, a matrix of rank ≤ 2g, with ‖·‖₂ ≤ 2δ + δ² = δ(2 + δ).
|tr(NO)| ≤ rank(N)‖N‖₂‖O‖₂ gives |tr(Π_V O) − tr(Π_Q O)| ≤ 2g‖O‖₂ δ(2 + δ). Since δ = 1 − √(1−ι) ≤ 1 and
√(1+ι) ≥ 1, the statement's δ(1 + √(1+ι)) is **not** ≥ δ(2 + δ) in general: at ι → 1, δ → 1 and
1 + √2 ≈ 2.414 ≥ 3 is false. With the *larger* of the two polar deviations, δ' := max(1−√(1−ι), √(1+ι)−1) = δ,
one still gets 2 + δ. The earlier finding recorded "Prop 1 holds with g instead of 2g"; my re-derivation gives
2g δ(2 + δ) and does **not** reproduce 2g δ(1 + √(1+ι)) for ι close to 1. For ι ≤ 0.6 one has
δ(2+δ) ≤ δ(1+√(1+ι)) iff 1 + δ ≤ √(1+ι), which fails for every ι > 0 (δ > 0, √(1+ι) < 1 + ι/2 < 1 + δ only when
ι/2 < δ, i.e. ι/2 < 1−√(1−ι), true for all ι ∈ (0,1)). So the statement's factor is **smaller** than mine for
every ι ∈ (0,1): a genuine shortfall of a factor (2+δ)/(1+√(1+ι)) ≤ 2/(1+√2) ≈ 0.83 at the top, i.e. the
statement can be as much as ~20 % below what my route proves. I cannot close it; this is a GAP (the statement may
still be true by a sharper route using P_s M P_s rather than ‖M−I‖₂ alone, which I did not complete).
Proposition 1 is out of the named scope of this completion; I record it as unchanged from the earlier finding.

### Code

| step | code | check |
|---|---|---|
| widen, sum repeats | correlations.py 299–300 | exact conversion, repeated entries summed before products |
| the two products | 302 (`O @ V`), 303 (`V.conj().T @ OV`) | the two inner-product stages of Lemma 1 |
| w_O, w_V | 304, 305 | row width of O, column width of V (csc for V) |
| upper moduli | 306 (`abs_up(V)`), 307 (`abs_up(O)`) | moduli are upper bounds, no rounding count (corollary) |
| `absprod` | 307 | fl(|V|ᵀ(|O||V|)) ≥ (1 − γ_{w_O+w_V}) ‖Z‖ entrywise |
| γ̇ | 309 (`gamma_dot(w_O + w_V, cplx)`) | γ_m real, 2γ_{m+4} complex, matching the statement |
| undo the underestimate | 310 (`up(1.0/(1.0 - g_abs))`) | divides by (1 − g_abs) ≤ (1 − γ_{w_O+w_V}), rounded up |
| Hermitian part | 311–312 | (Ot + Otᴴ)/2, exactly Hermitian after the rounding |
| the u-term | 313 (`U * fro_upper(Ot) * (1 + 4*U)`) | ≥ u‖Õ_fl‖_F(1+u), then `up` |
| return | 314 | `rnd` ≥ r_c; `norm_upper` from `inf_norm_upper(Oh)` |

Remark: `cplx` (line 301) is set from either operand being complex, so a real O with complex V takes the complex
γ̇ — the conservative direction. Line 310 uses `up(1.0/(1.0 - g_abs))` and multiplies; the multiplication itself
is rounded once more, covered by the `up` of line 313.

### Comparison with section 2 (read after the above)

The author's Lemma 1 and my re-derivation agree on the architecture and on the constants, and they agree on the
one point that was the earlier finding. The author defines c_m := γ_m (real) and c_m := (1 + γ₃)(1 + γ_{m−1}) − 1
≤ γ_{m+2} (complex); I used h_a := γ_{a+4} (complex), a weaker constant from Higham §3.6. Both compose to the same
conclusion: the author gets (1 + γ_{w_O+2})(1 + γ_{w_V+2}) − 1 ≤ γ_{w_O+w_V+4} ≤ 2γ_{w_O+w_V+4} = γ̇_{w_O+w_V} with
"a factor 2 to spare"; I got γ_{w_O+w_V+8} ≤ 2γ_{w_O+w_V+4} = γ̇_{w_O+w_V} with no factor to spare, needing the
extra inequality 2γ_{m+4} ≥ γ_{m+8} (proved above for all m ≥ 0 with (m+8)u < 1/2). The author's route is the
sharper one; mine reaches the same stated constant by a longer path. Both route the composition through the
Higham constants, and the author states explicitly that composing the doubled γ̇ directly is false, citing the
same a = b = 1 instance (≈20u against ≈12u) that the earlier finding gave. The earlier finding and the author's
text are therefore the same objection with the same resolution; the statement's constant is unchanged.

Stage ordering. The author's (i)–(ii) and my stages 1–2 are the same two inner-product stages with the same
widths w_O, w_V; the author adds the first-stage error multiplied by |V|ᵀ before composing, which is the step I
wrote as |Y| ≤ |O||V| + h_{w_O}|O||V|. Same inequality.

Hermitian part. The author's (iii) uses Õ_h^exact − Õ = ((Õ_fl − Õ) + (Õ_fl − Õ)ᴴ)/2 and the triangle
inequality; I used the orthogonal-projection property of the Hermitian part in the Frobenius inner product.
Both give ‖Õ_h^exact − Õ‖_F ≤ ‖Õ_fl − Õ‖_F; the author's argument is elementary and does not need the inner-
product structure. The author's (iv) bounds the rounding of the addition by u‖(|Õ_fl| + |Õ_flᴴ|)/2‖_F ≤ u‖Õ_fl‖_F,
which is the step I sketched less carefully ("bounded entrywise by u‖Õ_fl‖_F ... after summation"); the author's
version is the correct derivation of the same term and I adopt it. The code's (1 + 4u) at line 313 exceeds the
needed (1 + u) in both accounts.

Proposition 1 — my GAP is wrong and the author's proof closes it. I bounded ‖MP_sM − P_s‖₂ by writing
MP_sM − P_s = ΔP_s + P_sΔ + ΔP_sΔ with Δ := M − I, giving 2δ + δ² = δ(2 + δ). The author uses the sharper
split MP_sM − P_s = (M − I)P_sM + P_s(M − I), whose two terms give ‖M − I‖₂‖P_s‖₂‖M‖₂ + ‖P_s‖₂‖M − I‖₂ ≤
δ√(1+ι) + δ = δ(1 + √(1+ι)). The identity is exact (expand: MP_sM − P_sM + P_sM − P_s), each term has rank ≤ g,
and ‖M‖₂ ≤ √(1+ι) because the eigenvalues of M lie in [√(1−ι), √(1+ι)]. My expansion kept a third term ΔP_sΔ
that the author's split avoids, which is exactly the factor I could not close. The author also shows
‖M − I‖₂ ≤ δ = 1 − √(1−ι) by concavity of √ (2 − √(1−ι) − √(1+ι) ≥ 0), which my text asserted without proof.
So the statement's δ(1 + √(1+ι)) is correct and strictly better than my δ(2 + δ): my Finding 3 and the GAP
verdict were an artefact of a lossy expansion, not of the statement. The author's closing remark (each summand
has rank ≤ g, so g in place of 2g would hold) matches my earlier recorded finding and the code's conservative 2g.

Lemma 0 and the Conclusion are outside what I derived; I note only that the Hölder step
|tr(P_s(Õ_h − Õ))| ≤ ‖P_s‖₁‖Õ_h − Õ‖₂ = g r_c uses ‖P_s‖₁ = g, which is correct for a rank-g orthogonal
projector, and that ‖·‖₂ ≤ ‖·‖_F is the step that lets Lemma 1's Frobenius bound serve there.

### Runs

C-04 Lemma 1 (compress_operator): checked 1866, observations 0, violations 0, exceptions 0. No case inside the
hypotheses had rnd below ‖Õ_h − VᴴOV‖_F.

Negative controls.

- `c04_no_u_term` (the u‖Õ_fl‖_F term removed): detected 0 of 1240. **Informational, not ill-posed.** The bound
  has genuine slack there: rnd is dominated by g_abs·‖|V|ᵀ|O||V|‖_F, and the u-term is an addition of relative
  size ~u on top. Detection requires a case where the first term is itself within u of the true error, i.e.
  where the compression rounding attains its worst case entrywise and the Hermitian-part rounding is the only
  remaining margin. The tightest ratio seen was true/bound = 0.348744 — a factor ~3 of slack, far above u. The
  cancelling family the script builds does not reach that regime, and I do not know an input that does: the
  control is sound in design (removing the term does weaken the bound) but cannot fire at this slack.
- `c04_gamma_minus_one` (γ̇_{w_O+w_V} lowered to γ̇_{w_O+w_V−1}): detected 0 of 1240, tightest ratio 0.348744.
  **Informational, not ill-posed.** The two constants differ by ~u/(wu) relative; with the true error three
  times below either, neither variant is violated on the family generated. Firing it needs an input attaining
  γ̇_{w_O+w_V} to within one count, which binary64 inputs with these widths do not supply here.

Both C-04 controls therefore record slack, not an error in the control. No control for Proposition 1 was in the
script (it is a norm statement about exact quantities, not a floating-point bound).

### Findings

1. **Lemma 1 composition for complex data — RESOLVED, and the author's route is sharper.** The statement's
   γ̇_{w_O+w_V} is reached by the author as (1 + γ_{w_O+2})(1 + γ_{w_V+2}) − 1 ≤ γ_{w_O+w_V+4} ≤ γ̇_{w_O+w_V}
   with a factor 2 to spare; my γ_{w_O+w_V+8} ≤ 2γ_{w_O+w_V+4} reaches it with none. Same conclusion, same
   constant. Counterexample: none.
2. **Hypothesis (w_O+w_V+8)u < 1/2 is not stated** (mine; the author needs only (w_O+w_V+4)u < 1 for Λ2 and the
   γ̇ definition). `gamma` raises below 1/2, so the code fails closed. Observation. none.
3. **Proposition 1 — my earlier GAP is WITHDRAWN.** The author's split (M − I)P_sM + P_s(M − I) gives
   δ(1 + √(1+ι)) exactly as stated; my δ(2 + δ) came from the lossier expansion ΔP_s + P_sΔ + ΔP_sΔ. At
   ι = 0.5 the author's route gives δ(1 + √1.5) ≈ 0.6515, which is the stated value and is correct; my 0.6716
   was an upper bound on it, not a lower bound on the truth. No counterexample existed and none exists: none.
4. **The ×(1 − g_abs)⁻¹ at line 310 uses γ̇, not γ.** Safe direction (larger result); the author's text uses the
   same γ̇ in the division. none.
5. **Both C-04 negative controls detected nothing.** Slack of the bound (ratio 0.348744 at the tightest), not
   ill-posed controls. Observation. none.

### Verdict

- **Lemma 1 (compression rounding):** AGREES — the earlier GAP is **RESOLVED** (constants unchanged; the
  author's composition through γ_{m+2} is sharper than my γ_{m+4} route and reaches the same γ̇).
- **Proposition 1 (isometry term):** AGREES — my GAP is **WITHDRAWN**; the author's rank-≤ g split proves
  δ(1 + √(1+ι)) and the code's 2g is conservative.

**Verdict: Lemma 1 AGREES (earlier finding RESOLVED); Proposition 1 AGREES (my GAP withdrawn).** UNVERIFIED (D-12)

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**The change.** The only change of this document since 036e388 is the last paragraph of the code mapping, which names
seven items of the package that the statements and the proof rely on: `fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`,
`fp._GUARD`, `fp.fro_upper`, `fp.gamma`, `fp.gamma_dot`. The changed part is therefore the claim *that the statements
rely on these items*, and for each item the implicit claim that it does what the statements assume. Each item is
treated below: which statement uses it, what that statement assumes of it, and whether the code delivers that.

**`fp.U` (line 34, `U = 2.0 ** -53`).** Used by Lemma 1 (the term u‖Õ_fl‖_F(1 + u), written in code as
u·fro_upper(Õ_fl)(1 + 4u)), by Proposition 1 (δ = up(1 − √(1−ι)) + 4u and the factor (1 + 4u)) and by `_GUARD`,
`gamma`, `gamma_dot`, which every bound of the document passes through. What is assumed: U is exactly the binary64
unit roundoff u of the standard model, so that fl(a ∘ b) = (a ∘ b)(1 + d), |d| ≤ u, for ∘ ∈ {+, −, ×, ÷} with no
underflow. Binary64 has a 53-bit significand; round to nearest, ties to even, has relative error at most half an ulp,
i.e. 2⁻⁵³ relative, so u = 2⁻⁵³. The literal `2.0 ** -53` is an exact binary64 number (a power of two inside the
normal range, exponent −53 ≥ −1022), so U = u exactly, with no rounding in its construction. Hypothesis needed and
present: round to nearest binary64, results not underflowing. **Holds as assumed.**

**`fp._GUARD` (line 35, `_GUARD = 1.0 + 8 * U`).** Used through `fp.up` by every upper bound of the document:
r_c (Lemma 1, the sum guarded with `fp.up`), the isometry term of Proposition 1 (guarded), b_V and b of the
Conclusion (through `add_up` and `up`). What is assumed: `up(x) = fl(x · _GUARD)` is an upper bound on the exact
value of a nonnegative computed quantity x that carries at most a bounded number of roundings beyond what the
formula already accounts for; concretely that one `up` absorbs at least four roundings with relative error u each.
Compute: 8U = 2⁻⁵⁰ is exact (a power of two), and 1.0 + 2⁻⁵⁰ is exactly representable in binary64 (it needs 51
significand bits), so _GUARD = 1 + 8u exactly, no rounding. Then up(x) = fl(x(1 + 8u)) ≥ x(1 + 8u)(1 − u) ≥
x(1 + 6.99u) for x ≥ 0 finite, since (1 + 8u)(1 − u) = 1 + 7u − 8u² > 1 + 6u. So one `up` dominates (1 + u)⁶ ≥
a product of six roundings (as (1 + u)⁶ ≤ 1 + 6.1u for u = 2⁻⁵³), hence certainly the four it is used for. Two
hypotheses are needed and are not stated in the document: **x ≥ 0** (for negative x the multiplication by a factor
> 1 moves the value *down*, away from an upper bound) and **x finite and x(1 + 8u) not overflowing** (on overflow
the result is +∞, which is still a valid upper bound, so only the sign hypothesis bites). The code's docstring
states "for a non-negative computed quantity"; every use in this document is on a quantity that is manifestly
nonnegative (a Frobenius norm bound, a product of nonnegative factors, a sum of nonnegative bounds), so the
hypothesis is met at each call site, but it is a hypothesis the statements do not name. **Holds as assumed, with
the unstated nonnegativity hypothesis.**

**`fp.gamma` (lines 95–100).** Used by `gamma_dot`, hence by Lemma 1's γ̇_{w_O+w_V}, and directly by the factor
up(1/(1 − γ̇_{w_O+w_V})) of the code's r_c. What is assumed: gamma(n) ≥ γ_n = nu/(1 − nu), the standard Higham
constant for which |∏_{i≤n}(1 + d_i)^{±1} − 1| ≤ γ_n whenever |d_i| ≤ u and nu < 1. The code computes
nu = fl(n·U) and returns fl(nu/(1 − nu)). Three roundings enter: n·U, 1 − nu, and the division. Each is at most a
relative u in the direction of either sign, so the returned value can be *below* the exact γ_n by a relative factor
(1 − u)³ ≥ 1 − 3u. **This is a gap in the item as used in isolation**: `gamma` is not an upward-rounded helper. In
this document it is never used bare as a certified bound: in r_c it appears inside γ̇ which is then multiplied by
fro_upper(absprod) and by up(1/(1 − γ̇)), and the whole sum is guarded by `fp.up`, whose (1 + 8u) absorbs the three
roundings of `gamma` (3u) together with those of the product. So Lemma 1's bound stands, but it stands *because of*
the guard, not because `gamma` is itself an upper bound; the statement does not say this. Note also the guard
nu ≥ 0.5 → ValueError (line 98–99): for n·u ≥ 1/2 the constant is refused rather than returned as a negative or
huge number. For n·u ∈ [1/2, 1) the exact γ_n is finite and positive but the code refuses; this is conservative
(a refusal, not a wrong bound). For n·u ≥ 1 the exact γ_n is negative or undefined and the refusal is necessary.
The threshold 1/2 is thus safe and strictly stronger than needed. **Holds as a bound only in combination with the
guard; flagged under Findings.**

**`fp.gamma_dot` (lines 103–111).** Used by Lemma 1: γ̇_{w_O + w_V}, "γ_m for real data, 2γ_{m+4} for complex data",
exactly as the statement says. What is assumed: for an inner product of at most m nonzero terms evaluated in
binary64, the computed value satisfies |fl(xᴴy) − xᴴy| ≤ γ̇_m Σ|x_k||y_k|. Real case: the standard result (Higham
2002, eq. 3.5) gives γ_m for m products and m − 1 additions, and `gamma_dot` returns `gamma(m)` — with the caveat
of the previous paragraph that `gamma` may round down by ≤ 3u relative. Complex case: a complex product is four real
products and two real additions, a complex sum two real additions; the standard complex inner-product analysis
(Higham 2002, §3.6) gives a constant of the form √2 γ_{2m+2}/(1 − ...) or similar, and 2γ_{m+4} dominates it for
all m ≥ 1 with u = 2⁻⁵³: indeed 2γ_{m+4} ≥ 2(m+4)u ≥ √2(2m+2)u/(1−·) for m ≥ 1, since 2(m+4) ≥ 2m + 8 >
√2(2m+2)·(1+ε) for m ≥ 1 and ε small. The margin is large (the comment calls it "deliberately conservative"), so
the ≤ 3u downward rounding of `gamma` inside is dominated many times over. Line 110, `n = max(int(n), 1)`: the
clamp to at least 1 is safe *upward* only if the true count never exceeds the clamped value; it raises small or
nonpositive counts to 1, which can only increase the constant, so it is in the safe direction. `int(n)` truncates
toward zero — for a float n the truncation *lowers* the index, which lowers γ̇; in this document the index
w_O + w_V is an integer count of nonzeros, so no truncation occurs, but the helper does not guarantee upward
rounding for a non-integral index. **Holds as assumed for integral indices; the truncation of `int(n)` is a
direction hazard that this document does not exercise.**

**`fp.fro_upper` (lines 480–488).** Used by Lemma 1 twice, as the code mapping says: r_c = γ̇ · fro_upper(absprod)
· up(1/(1 − γ̇)), and the second term u·fro_upper(Õ_fl)(1 + 4u). What is assumed: fro_upper(A) ≥ ‖A‖_F, the exact
Frobenius norm of the matrix A *as it is meant* (for absprod, the computed |V|ᵀ|O||V|; for Õ_fl, the computed
compressed matrix). The code delegates to `norm2_upper` on the ravelled stored values, so the assumption reduces to
norm2_upper(v) ≥ ‖v‖₂ exactly, which is the contract of that helper (not itself newly named in this document's
mapping). Two further points the code handles and the statement does not mention. (i) Repeated entries: a sparse
matrix with two stored 1's at one position has stored-value norm √2 but represents the entry 2, norm 2; the code
calls `needs_summing`/`summed` first (lines 485–486) so the norm refers to the summed matrix, i.e. to the matrix
the product actually is. Without that step the result would be *below* the true norm — the code's docstring states
exactly this, and the guard is present. (ii) Narrow dtypes are widened to binary64 exactly before summing (line
486), so no value is lost. (iii) Padding past nnz and DIA padding is not read (docstring), so no spurious values
inflate or deflate the norm. Hypothesis needed: the argument is a stored dense or sparse array of a numeric dtype
convertible exactly to binary64, and `norm2_upper` is applied to at most 2²⁶ entries (its own range guard). The
second hypothesis is not named by Lemma 1 and bites for very large compressed blocks; above it `norm2_upper`
raises `GuardRangeError` before computing, which is a refusal rather than a wrong bound. **Holds as assumed, with
the unstated size hypothesis of `norm2_upper`.**

**`fp.ULP_MIN` (line 44, `ULP_MIN = 2.0 ** -1074`).** The code mapping names it; no step of section 1 of this
document uses it. Lemma 1, Proposition 1 and the Conclusion as stated contain no additive subnormal term, and the
code lines cited for them (`compress_operator` 290–314, `_isometry_term` 317–322, `certify_observable_lifted`
325–377) do not reference it in the mapping's own description. The value itself is correct as described: 2⁻¹⁰⁷⁴ is
the smallest positive binary64 number, exactly representable (the least subnormal), and it equals 2·u_min with
u_min = 2⁻¹⁰⁷⁵ the half-ulp at the subnormal grid, as the comment says. Its only plausible role here is indirect,
through helpers (`norm2_upper`'s `norm_underflow_term`, `exact_dot`'s TINY_BOUND) that this document reaches via
`fro_upper`. **Correct as a constant; its listing as relied upon is not supported by any step of section 1 —
flagged under Findings as over-listing, which is harmless.**

**`fp.UNDERFLOW_THRESHOLD` (line 52, `= 2.0 ** -900`).** Same situation. Section 1 of this document states no
underflow scan; it says "Under the standard model (`docs/theory.md` §1, no underflow)" in Lemma 1, which is a
hypothesis, not a scan. The threshold is used by the package's `underflow_scan` to *detect* violations of that
hypothesis and mark statements INCONCLUSIVE, and the lift inherits whatever S1/S4 did. The constant is exact
(a power of two, normal range). Whether 2⁻⁹⁰⁰ is the right threshold is a question for the documents that scan;
for this document the only assumption is that *some* mechanism establishes the no-underflow hypothesis of Lemma 1,
and naming the constant records which. **Correct as a constant; relied upon only indirectly.**

**What the four live items give, together.** Lemma 1's r_c as coded is
fl-level γ̇_{w_O+w_V}·fro_upper(absprod)·up(1/(1 − γ̇)) + u·fro_upper(Õ_fl)(1 + 4u), the whole guarded by `up`.
With U = u exactly, γ̇ the Higham constant up to ≤ 3u relative shortfall, fro_upper ≥ the exact Frobenius norms,
and one `up` worth ≥ 6.99u relative slack, the computed r_c is at least the exact
γ̇_{w_O+w_V}‖|V|ᵀ|O||V|‖_F + u‖Õ_fl‖_F(1 + u) of the statement: the three roundings of each `gamma` call (≤ 3u),
the rounding of the product and of the sum (≤ 2u) total ≤ 5u < 6.99u. The statement's (1 + u) against the code's
(1 + 4u) on the second term is slack in the safe direction. **The named items support Lemma 1 as written.**

### Code

Line numbers as given in the task's listing of the newly named items (`certify_ed/fp.py`) and in section 3 of the
document (`certify_ed/correlations.py`, numbering at 8a60887).

| newly named item | definition | statements that use it | where used |
|---|---|---|---|
| `fp.U` | fp.py:34 | Lemma 1 (u‖Õ_fl‖_F term), Proposition 1 (δ, 4u), all via `_GUARD`/`gamma` | correlations.py 290–314, 317–322 |
| `fp._GUARD` | fp.py:35 | Lemma 1 (r_c guarded), Proposition 1 (guarded), Conclusion (b_V, b) | 290–314, 317–322, 343, 344–345 |
| `fp.gamma` | fp.py:95–100 | Lemma 1, through `gamma_dot` and through up(1/(1 − γ̇)) | 290–314 |
| `fp.gamma_dot` | fp.py:103–111 | Lemma 1, γ̇_{w_O + w_V} | 290–314 |
| `fp.fro_upper` | fp.py:480–488 | Lemma 1, both terms of r_c | 290–314 |
| `fp.ULP_MIN` | fp.py:44 | no step of section 1 | — (indirect, via `norm2_upper`) |
| `fp.UNDERFLOW_THRESHOLD` | fp.py:52 | no step of section 1 (hypothesis only) | — (indirect, via the S1/S4 scans) |

Rounding directions, checked line by line:

* fp.py:34 — `2.0 ** -53` exact; U = u. No direction question.
* fp.py:35 — `1.0 + 8 * U`: 8*U = 2⁻⁵⁰ exact, 1.0 + 2⁻⁵⁰ exact (51 significand bits). _GUARD = 1 + 8u, no rounding.
  Direction: multiplicative, upward for nonnegative arguments only.
* fp.py:97–100 — `nu = n * U` (one rounding, either direction), `1.0 - nu` (one rounding), `nu / (1.0 - nu)` (one
  rounding). Net: the result may be below γ_n by a relative factor ≥ (1 − u)³. **Not upward-rounded.** The refusal
  at 98–99 (`nu >= 0.5`) is a conservative guard.
* fp.py:110 — `max(int(n), 1)`: clamp upward at 1 (safe); `int(n)` truncates toward zero (downward, a hazard for
  non-integral n, not exercised here).
* fp.py:111 — `2.0 * gamma(n + 4)` for complex, `gamma(n)` for real: the index shift n + 4 is upward; the factor 2
  is exact.
* fp.py:484–487 — `needs_summing`/`summed` before the norm (so repeated entries are summed, line 485–486); the
  stored values are ravelled and passed to `norm2_upper` (487), whose contract is upward. For dense input, line 488.
* correlations.py 290–314 — the two `fro_upper` calls, γ̇ with index w_O + w_V, the factor up(1/(1 − γ̇)), the
  u·fro_upper(Õ_fl)(1 + 4u) term, the final `fp.up`.
* correlations.py 317–322 — δ = up(1 − √(1−ι)) + 4u, the factor (1 + 4u), guarded; ∞ when ι ≥ 1 (a refusal).
* correlations.py 343 — b_V = `add_up`(b₆, g·r_c); 344–345 — b = `add_up`(b_V, isometry term).

### Findings

1. **`fp.gamma` is not an upward-rounded helper.** Three roundings (fp.py:97 `n * U`, 99 `1.0 - nu`, 100 the
   division) can each round down, so the returned value can be below the exact γ_n = nu/(1 − nu) by a relative
   factor as small as (1 − u)³. Exact counterexample: n = 3, u = 2⁻⁵³. Then nu = 3·2⁻⁵³ is exact (3 fits in the
   significand), 1 − 3·2⁻⁵³ is exact, and the quotient 3·2⁻⁵³/(1 − 3·2⁻⁵³) = 3/(2⁵³ − 3) is **not** a binary64
   number: its exact value is 3·2⁻⁵³(1 + 3·2⁻⁵³ + 9·2⁻¹⁰⁶ + …), and the nearest binary64 to it is
   3·2⁻⁵³ + 9·2⁻¹⁰⁶ rounded to the grid of ulp 2⁻¹⁰⁵ at that magnitude (3·2⁻⁵³ ∈ [2⁻⁵², 2⁻⁵¹), ulp = 2⁻¹⁰⁴).
   The exact excess over 3·2⁻⁵³ is 9·2⁻¹⁰⁶ = 2.25·2⁻¹⁰⁴, which rounds to 2·2⁻¹⁰⁴ (nearest even multiple being
   2·2⁻¹⁰⁴ versus 3·2⁻¹⁰⁴ at distance 0.25 and 0.75 ulp respectively), so `gamma(3)` returns
   3·2⁻⁵³ + 2⁻¹⁰³ < γ₃ = 3/(2⁵³ − 3). The shortfall is 0.25·2⁻¹⁰⁴ = 2⁻¹⁰⁶, a relative 2⁻⁵³·(2⁻⁵³/3) ≈ 3.7·10⁻³³
   of γ₃ — far below one `up`'s 6.99u ≈ 7.8·10⁻¹⁶ of slack. **Not a violation of any statement of this document**
   (every use is inside a guarded expression with ≥ 6.99u of slack against ≤ 5u of accumulated rounding), but the
   statement's wording "γ̇ is `fp.gamma_dot`" invites the reader to take the helper as an exact or upward value,
   which it is not. Recorded as a remark, not an error.
2. **`fp.gamma_dot`'s `int(n)` truncates toward zero** (fp.py:110). For a non-integral index n = m + f with
   0 < f < 1 the returned constant is γ_m, not γ_{m+f} ≥ γ_m — a bound below the one the caller asked for. Exact
   counterexample at the contract level: `gamma_dot(2.5, False)` returns γ₂ = 2u/(1 − 2u), while the index 2.5
   asks for γ_{2.5} = 2.5u/(1 − 2.5u) > γ₂; the ratio is 1.25·(1 − 2u)/(1 − 2.5u) > 1.25. **No statement of this
   document is affected**: Lemma 1's index w_O + w_V is an integer count of nonzeros, so `int` is the identity
   there. Reported as an observation on the helper's contract, outside this document's hypotheses.
3. **`fp.up`'s nonnegativity hypothesis is not stated** by Lemma 1, Proposition 1 or the Conclusion, although
   `fp.up` (fp.py:232–234) is a multiplication by 1 + 8u, which is an upper bound only for x ≥ 0. Exact
   counterexample at the contract level: up(−1.0) = −1.0·(1 + 2⁻⁵⁰) = −(1 + 2⁻⁵⁰) < −1.0, a *lower* bound. **No
   statement of this document is affected**: r_c, the isometry term, b₆, g·r_c and b are all nonnegative by
   construction (norms, products of nonnegative factors, sums of nonnegative bounds). Reported as a missing
   hypothesis in the wording, not a defect of any bound.
4. **`fp.fro_upper` inherits a size hypothesis that Lemma 1 does not state.** `norm2_upper` (fp.py:451–461) calls
   `check_guard_range(n=n, …)` at line 459 and raises `GuardRangeError` above 2²⁶ entries; its guard
   (1 + γ_{n+2})(1 + 8u) is established only for 1 ≤ n ≤ 2²⁶ (its docstring). A compressed block with more than
   2²⁶ = 67 108 864 stored values makes `fro_upper` raise rather than return. This is a refusal, so no bound is
   ever reported too small, but Lemma 1 as written contains no size restriction. Reported as a missing hypothesis.
5. **`fp.ULP_MIN` and `fp.UNDERFLOW_THRESHOLD` are listed as relied upon but no step of section 1 uses them.**
   Lemma 1, Proposition 1 and the Conclusion contain no subnormal additive term and no scan. Both constants are
   correct as values (2⁻¹⁰⁷⁴ is the least positive binary64; 2⁻⁹⁰⁰ is exactly representable). Over-listing is
   harmless — it names more of the dependency surface than the statements need — but a reader checking "which
   statements use each newly named item" finds none for these two. Reported as an observation.
6. **Direction of every live item:** `fp.U` exact, `fp._GUARD` exact and ≥ (1 + u)⁶ in effect, `fp.gamma_dot`
   upward by a wide margin in the complex branch and up to 3u short in the real branch (covered by the guard),
   `fp.fro_upper` upward (through `norm2_upper`) with the repeated-entry correction present at fp.py:485–486.
   No item returns a value below what the statements assume once the guard of the call site is counted. none
   beyond items 1–5.

### Verdict

**`fp.U` (used by Lemma 1, Proposition 1, and every guarded bound):** AGREES — U = 2⁻⁵³ exactly, the unit roundoff
of binary64 round-to-nearest, exactly as the standard model of `docs/theory.md` §1 assumes.
**`fp._GUARD` (used by Lemma 1, Proposition 1, the Conclusion, through `fp.up`):** AGREES-WITH-REMARKS — the value
1 + 8u is exact and absorbs ≥ 6 roundings; the nonnegativity hypothesis of `up` is met at every call site of this
document but is not stated by the statements (Finding 3).
**`fp.gamma` (used by Lemma 1, through `gamma_dot` and the factor up(1/(1 − γ̇))):** AGREES-WITH-REMARKS — the
value can fall below the exact γ_n by ≤ 3u relative (Finding 1, with an exact counterexample at n = 3); every use
in this document is inside an expression guarded by `fp.up`, whose slack exceeds the shortfall, so Lemma 1's bound
stands. The statement's wording does not record that the helper is not itself an upper bound.
**`fp.gamma_dot` (used by Lemma 1, γ̇_{w_O + w_V}):** AGREES-WITH-REMARKS — the real branch is Higham eq. 3.5 up to
the ≤ 3u of Finding 1; the complex branch 2γ_{n+4} dominates the §3.6 constants with a wide margin; the clamp at 1
is upward; `int(n)`'s truncation (Finding 2) is a hazard not exercised, since w_O + w_V is an integer.
**`fp.fro_upper` (used by Lemma 1, both terms of r_c):** AGREES-WITH-REMARKS — ≥ the exact Frobenius norm of the
summed matrix, with the repeated-entry summation present (fp.py:485–486) and padding not read; carries the
unstated ≤ 2²⁶-entry hypothesis of `norm2_upper` (Finding 4), above which it refuses rather than under-bounds.
**`fp.ULP_MIN` (listed; used by no step of section 1):** AGREES-WITH-REMARKS — the constant is exactly the least
positive binary64, as described, but no statement of this document relies on it (Finding 5).
**`fp.UNDERFLOW_THRESHOLD` (listed; used by no step of section 1):** AGREES-WITH-REMARKS — exact as a value; the
document states the no-underflow hypothesis but performs no scan, so the reliance is indirect (Finding 5).

**Verdict: AGREES-WITH-REMARKS — every newly named item does what the statements of C-04 assume of it, with the
remarks that `fp.gamma` is not itself upward-rounded (covered by the guard at every call site), that `fp.up`'s
nonnegativity and `fro_upper`'s size hypotheses are unstated, and that `fp.ULP_MIN` and `fp.UNDERFLOW_THRESHOLD`
are named without a step of section 1 using them.**

## Further re-derivation of the merged changes: certify.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, for C-04, only the twelve changed module-level items of `certify_ed/certify.py` between
1e0fff0 and 3cd2d34, and every statement or step of C-04 that uses them. C-04's code mapping names
`certify.py` as a file ("Hooks in `certify.py`: `_correlations(..., audit=audit)` …"), so every function and
constant in it counts as mapped; the question this leg answers is which of the twelve a C-04 statement or step
actually uses.

### Items C-04 uses

C-04's section 1 consists of Hypotheses (H1)–(H3), Lemma 0, Lemma 1, Proposition 1 and the Conclusion. The
quantities in them are ι, ν, δ, s, η, g, r_c, b₆, ‖O‖₂ and v. None is produced by a changed item:

* (H1) ι and ν come from S1's sector audit, i.e. from `audit_sector` via `_check_model_fidelity`'s sector
  branch. That branch is moved verbatim from `check_model_fidelity` and gains two things: the
  `_spec_not_hermitian` test (which can make S1 FAILED before the audit is formed) and the computation of
  `bshift` before the test rather than after. Neither changes ι or ν.
* (H2) s and η come from S4 (`eigenspace`, `davis_kahan`), unchanged.
* (H3), Lemma 0, Lemma 1, Proposition 1, the Conclusion: pure matrix statements plus `fp.gamma_dot`,
  `eigenspace.certify_observable` and the lift hooks, none of which is changed.

So **no statement of C-04's section 1 uses a changed item**. The mapped hook `_correlations(..., audit=audit)`
is not among the twelve changed items either. The changed items touch C-04 only through the dispatch
conditions that decide whether the lifted path runs at all, which is a step of the mapping rather than of a
statement. Those are treated below.

The twelve: `Claim.__post_init__`, `_NORMAL_MIN`, `_NOT_HERMITIAN_ACTION`, `_builder_shift`,
`_builder_underflow_terms`, `_certify`, `_check_model_fidelity`, `_declared_drop`, `_declared_model_crosses`,
`_pair_record`, `_spec_not_hermitian`, `check_model_fidelity`. Of these, `_check_model_fidelity`,
`check_model_fidelity` and `_certify` affect the availability of the audit that (H1) names; the other nine
affect no C-04 statement and no C-04 step.

## Proofs

**(H1) and the sector audit after the change.** C-04's (H1) is "S1's audit passed with ι < 1 and ν recorded",
and the mapping says `_correlations` "returns NOT_CHECKED (DEPENDENCY_NARROWED) when S1 produced no audit and
INCONCLUSIVE when the audit failed (the lift's hypotheses H1 are not established)". The step C-04 needs is: the
`audit` object that reaches `_correlations` is the one whose `isometry_defect` is ι and whose
`invariance_defect` is ν, and it is present exactly when S1's sector audit was formed and passed.

In the new `_check_model_fidelity` the sector branch is, in order:

1. `red = restrict_to_u1(...)`, setting `H_full_ref`, `V_audit`, `st_u1` and `ev["audit_space"]`, or
   `H_full_ref = build_bitwise(spec)` with the full-space `audit_space`.
2. **new:** `bshift = _builder_shift(spec, st_u1 if red is not None else None)` and
   `nh = _spec_not_hermitian(spec, …, H_full_ref, bshift, opts)`; if `nh is not None`, return a FAILED S1 with
   `spec_not_hermitian` evidence and `_NOT_HERMITIAN_ACTION`, and **no audit** (the returned triple's third
   element is None).
3. `H_full_ref = hermitian_part(H_full_ref)`, the producer-block Hermitian part, `audit = audit_sector(...)`,
   `ev["model_shift_bound"] = bshift if bshift is not None else _builder_shift(...)`, the status and summary.

Two consequences for C-04.

*The audit is unchanged when it exists.* `audit_sector(H_full_ref, V_audit, Hs, …)` is called with the same
three arguments as at 1e0fff0: the same `hermitian_part(H_full_ref)`, the same `V_audit` and the same
Hermitian part `Hs` of the producer block. `_spec_not_hermitian` does not mutate `Hb` (it builds
`A = sp.csr_matrix(Hb)` and `D = (A - A.conj().T).tocsr()` and reads them), and `_builder_shift` constructs its
own `SpecOperator`. So ι, ν and the compression defect are bit-for-bit what they were, and Lemma 0,
Proposition 1 and the Conclusion hold with the same ι, ν, δ.

*A new route to "no audit".* When the declared model is not Hermitian, S1 is now FAILED with audit = None where
at 1e0fff0 it would have proceeded to `audit_sector`. `_correlations` then takes its "S1 produced no audit"
branch and returns NOT_CHECKED (DEPENDENCY_NARROWED), so the lift is not performed. This is correct and in the
direction C-04 needs: Lemma 0's "Π_V = Π_Q is the spectral projector of H …" and Proposition 1's trace
identities are statements about a Hermitian operator; with a non-Hermitian declared model, (H1) is not
established and C-04's conclusion should not be drawn. The new behaviour withholds it.

*The order of `bshift`.* At 1e0fff0 `ev["model_shift_bound"] = _builder_shift(spec, …)` was computed after
`audit_sector`; now the same call is made before `_spec_not_hermitian` and its value reused
(`bshift if bshift is not None else _builder_shift(...)`). `_builder_shift` is a pure function of
(spec, states), so the two calls would return the same value; the fallback covers the path on which
`"audit_space" not in ev`, i.e. `H_full_ref` was supplied by the caller, where `bshift` stays None and
`_spec_not_hermitian` is not run at all. On that path no Hermiticity test is performed, which this leg records
as a finding: the caller-supplied-`H_full_ref` sector path reaches `audit_sector` without the test that the
other two sector paths now perform. No C-04 statement is invalidated — (H1) is about the audit, not about
Hermiticity — but Lemma 0's identification of Π_Q with a spectral projector silently needs it.

**The dispatch of the lifted path and `_certify`'s changed branches.** C-04's hook sentence also covers "in the
S4 observable loop a full-space matrix observable fo…". The S4 loop of `_certify` gained, before its body:

* `elif nonfinite and X is not None and opts.eigenspaces != "none"`: S4 NOT_CHECKED (NOT_APPLICABLE) when the
  claim contains non-finite values. Previously such a claim fell through to the
  `elif enc is None or opts.eigenspaces == "none"` branch and got NOT_CHECKED with NEEDS_EIGENVECTORS, which
  the new `no_vectors` computation now reserves for the case that really has no vectors. Either way S4 is
  NOT_CHECKED and the observable loop does not run, so no C-04 lift is formed. The change is in the reason
  code and in the summary only.
* `elif not math.isfinite(eps_s3)`: S4 INCONCLUSIVE with NONFINITE_BOUND when the model shift of S1 is not
  finite. Previously a non-finite `eps_s3` reached the loop (the old `_certify` took `model_shift` only from a
  CERTIFIED S1, and `check_model_fidelity` left a CERTIFIED S1 CERTIFIED even with a +inf shift, so
  `eps_s3` could be +inf there). Running the loop with `eps_s3 = +inf` would have produced cluster records
  whose separation and projector bounds are not finite, and the C-04 lift would have been formed on top of them
  with b = b_V + 2g‖O‖₂δ(1 + √(1+ι)) using a δ read from such a record. Withholding S4 is conservative and is
  what C-04's (H2) needs ("S4 certified the cluster in the block").

Neither branch changes a constant of C-04; both only withhold the lift in cases where (H1) or (H2) is not
established.

**The `declared` / `_declared_model_crosses` block of the S4 loop.** The new `s4_ref`, `crosses`,
`exact_cache`, `_declared_model_crosses` and the `labels_hook(..., model_shift=eps_s3)` call all live in the
exact-symmetry and approximate-symmetry parts of the S4 loop (`certify_quantum_numbers`, `labels_hook`). C-04's
statements concern tr(Π_Q O) for an observable O, not quantum-number labels; `certify_correlations_lifted` and
`structure_factor` read `eigenspace.certify_observable`'s bound b₆ and the audit's ι, ν, δ, none of which is
touched by that block. So no C-04 statement or step uses `_declared_model_crosses`, `_NOT_HERMITIAN_ACTION`'s
text, or the `commutation_note` field.

**`_pair_record`, `_declared_drop`, `Claim.__post_init__`, `_NORMAL_MIN`, `_builder_underflow_terms`,
`_builder_shift`.** `_pair_record` is evidence formatting for `_spec_not_hermitian`. `_declared_drop` and
`Claim.__post_init__` validate a producer's declared record of dropped imaginary parts; C-04 reads no such
field. `_NORMAL_MIN` and `_builder_underflow_terms` are internal to `_builder_shift`. `_builder_shift` itself
produces the model shift σ, which C-04's section 1 does not name: Lemma 1's r_c, Proposition 1's isometry term
and the Conclusion's b₆ and b are all about the stored Õ_h, V, X and the audit defects. The model shift enters
C-04 only through `eps_s3` deciding whether S4 runs, treated above.

## Findings

**F1 (a non-Hermitian declared model now withholds the lift).** `_spec_not_hermitian` makes S1 FAILED with
audit = None on the sector path when it is run, so `_correlations` returns NOT_CHECKED
(DEPENDENCY_NARROWED) and no C-04 record is produced. At 1e0fff0 the audit was formed and, if it passed, the
lift was computed — with Lemma 0's "Π_V = Π_Q is the spectral projector of H" resting on a Hermiticity that did
not hold.
Exact instance of the old behaviour: a two-site spin-1/2 spec with the single term `'+-'` and coupling 1 on
sites (0, 1), i.e. H = S⁺₀S⁻₁ alone (no conjugate partner), restricted to the U(1) block with one up spin
(dimension 2). The exact matrix on the ordered block states (|↑↓⟩, |↓↑⟩) is [[0, 0], [1, 0]] in the spec's
convention — not Hermitian. At 3cd2d34, `_spec_not_hermitian` is reached with n = 2 ≤ `exact_max_dim`,
`checker.is_hermitian_exact` is False, `first_non_hermitian_pair` returns the pair, S1 is FAILED with
`_NOT_HERMITIAN_ACTION` ("write every term that is not Hermitian on its own together with its conjugate
term…"), and `_correlations` gives NOT_CHECKED. At 1e0fff0 S1 would have run `audit_sector` on that block.

**F2 (the caller-supplied-`H_full_ref` sector path skips the Hermiticity test).** In
`_check_model_fidelity`'s sector branch, `bshift` and `_spec_not_hermitian` run only under
`if "audit_space" in ev`, and `"audit_space"` is set only when `red is not None` or when `H_full_ref is None`.
When the caller passes `H_full_ref` and `restrict_to_u1` is therefore not attempted (`red = None` because
`H_full_ref is not None`), neither key is set, `bshift` stays None, no test runs, and
`ev["model_shift_bound"]` falls to the second `_builder_shift(spec, st_u1 if red is not None else None)` =
`_builder_shift(spec, None)`. So on that path S1 can be CERTIFIED for a non-Hermitian declared model, the audit
is formed, and C-04's lift proceeds with (H1) satisfied but Lemma 0's spectral-projector reading unsupported.
Exact instance: the same `'+-'` spec of F1, with `certify` called so that `H_full_ref` is supplied by the
caller (the `_certify` path that passes the full reference built earlier). The test is skipped and S1 does not
FAIL. Recorded as an asymmetry between the three sector paths; C-04's own stated hypotheses (H1)–(H3) do not
include Hermiticity of the declared model, so this is not a false C-04 statement, but Lemma 0's second
sentence needs it.

**F3 (the non-finite-`eps_s3` branch withholds S4, and with it the lift).** The new
`elif not math.isfinite(eps_s3)` branch of the S4 dispatch makes S4 INCONCLUSIVE (NONFINITE_BOUND) instead of
running the cluster loop with an infinite shift. C-04's (H2) is then not established and no lift record is
produced. At 1e0fff0 a CERTIFIED S1 with a +inf `model_shift_bound` set `model_shift = inf` and the loop ran.
Exact instance of the old behaviour: a spec whose `_builder_shift` overflows, e.g. a two-site spin-1/2 spec
with term `'zz'` and coupling 2¹⁰²³, so that `row*col` overflows and the 3.3.1 formula returns +inf.
At 3cd2d34 `check_model_fidelity` makes S1 INCONCLUSIVE with shift +inf, `_certify` sets `model_shift = inf`,
and S4 is INCONCLUSIVE with NONFINITE_BOUND.

**F4 (no statement of C-04's section 1 uses a changed item).** Hypotheses (H1)–(H3), Lemma 0, Lemma 1,
Proposition 1 and the Conclusion are statements about ι, ν, δ, s, η, g, r_c, b₆, ‖O‖₂ and v, all produced
outside the twelve changed items. The changed items reach C-04 only by deciding whether the audit exists and
whether S4 runs.
Counterexample: none.

**F5 (nine changed items used by no C-04 statement and no C-04 step).** `Claim.__post_init__`, `_NORMAL_MIN`,
`_NOT_HERMITIAN_ACTION`, `_builder_shift`, `_builder_underflow_terms`, `_declared_drop`,
`_declared_model_crosses`, `_pair_record` and `_spec_not_hermitian` (the last only through F1/F2, which is a
dispatch effect, not a step of a statement) appear in no C-04 statement and in no step of its proof.
Counterexample: none.

## Verdict

* `_check_model_fidelity` (the sector branch that produces the audit of (H1)): **AGREES-WITH-REMARKS** — the
  audit is formed from the same three arguments and ι, ν are bit-identical; the new `_spec_not_hermitian` gate
  can withhold it, which is conservative for C-04 (F1); the remark is that the caller-supplied-`H_full_ref`
  path skips the gate (F2).
* `check_model_fidelity`: **AGREES** — a wrapper that converts a CERTIFIED S1 with a non-finite shift into
  INCONCLUSIVE; it cannot narrow ι or ν, and it only withholds the lift.
* `_certify` (the S4 dispatch on which the observable loop and the lift hook sit): **AGREES-WITH-REMARKS** —
  the new NOT_APPLICABLE and NONFINITE_BOUND branches withhold S4, hence the lift, in cases where (H1) or (H2)
  is not established (F3); no C-04 constant changes.
* `Claim.__post_init__`, `_NORMAL_MIN`, `_NOT_HERMITIAN_ACTION`, `_builder_shift`,
  `_builder_underflow_terms`, `_declared_drop`, `_declared_model_crosses`, `_pair_record`,
  `_spec_not_hermitian`: **AGREES** — used by no statement and no step of C-04.

**Verdict: AGREES-WITH-REMARKS — no statement of C-04 uses a changed item; the changed items only withhold the
lift (a non-Hermitian declared model, a non-finite model shift, a non-finite claim), which is the conservative
direction, and the remark is the sector path that skips the Hermiticity gate.**

## Further re-derivation of the changes at 218ff9c (content and mapped functions at 218ff9c)

Not a human check. UNVERIFIED (D-12).

The change to C-04 is one added paragraph at the end of section 1, "**Complex data (Assumption C).**", stating
that for complex data the constants γ̇ of `fp.gamma_dot` assume that the sparse and BLAS kernels form and round
each complex product before adding it (Assumption C of `docs/proofs/labels_underflow.md`), that the library does
not check the order of evaluation, and that a kernel accumulating the real products of different terms in one
running sum would need √2γ_{2m} for m terms. No statement, constant, code line or mapping of C-04 is changed.

### Proofs

**Part 1 (the added hypothesis is what C-04's complex constants need).** C-04 bounds the lift of a sector
quantity tr(Π_Q O) and its rounding through quantities of the form fl(Bz) and fl(uᴴv) with B one of the stored
matrices and z, u, v stored vectors, with every floating-point error carried by the constants γ̇_k = `fp.gamma_dot(k)`.
Write γ̇_k = 2γ_{k+4} for complex data and γ̇_k = γ_k for real data; this is the definition used by `fp.gamma_dot`
and reproduced in `fp.gamma_dot_up` (`m = n + 4 if complex_arith else n`; `2.0 * g if complex_arith else g`).
A dot product of k terms, aᴴb = Σ_{j≤k} ā_j b_j, evaluated in binary64 complex arithmetic, satisfies
|fl(aᴴb) − aᴴb| ≤ c_k Σ_j |a_j||b_j| for a constant c_k that depends on the evaluation order of the kernel. The
re-derivation of the three evaluation orders:

(i) *Each complex product formed and rounded first.* A single complex product fl(a_j b_j) satisfies
|fl(a_j b_j) − a_j b_j| ≤ √2 γ₂ |a_j||b_j|: each of the four real products and the two real sums carries a relative
error of at most u, so the real part has error ≤ γ₂(|a_r b_r| + |a_i b_i|) and the imaginary part ≤
γ₂(|a_r b_i| + |a_i b_r|), and the modulus of the error vector is at most
γ₂ √((|a_r b_r|+|a_i b_i|)² + (|a_r b_i|+|a_i b_r|)²) ≤ √2 γ₂ |a||b| by the inequality
(|a_r b_r| + |a_i b_i|)² + (|a_r b_i| + |a_i b_r|)² ≤ 2 |a|²|b|², which is the Cauchy–Schwarz-type bound quoted in
Assumption C. (With an FMA the four real products are at worst rounded once each the same way, so the same constant
holds.) Summing k such rounded products componentwise in any order gives, per real component, a relative error of
at most γ_{k−1} of Σ_j |t_j| with t_j = fl(a_j b_j), and by Minkowski the modulus of the two-component error is at
most γ_{k−1} Σ_j |t_j|. With |t_j| ≤ (1 + √2γ₂)|a_j||b_j| this gives, for k ≥ 2,
c_k ≤ √2γ₂ + γ_{k−1}(1 + √2γ₂) = √2γ₂ + γ_{k−1} + √2γ₂γ_{k−1}, and for k = 1, c_1 = √2γ₂. This is exactly the chain
quoted in Assumption C; the chain continues c_k ≤ γ_{k+2} ≤ √2γ_{k+1}. (The step √2γ₂ + γ_{k−1} + √2γ₂γ_{k−1} ≤
γ_{k+2} uses only γ_p + γ_q + γ_pγ_q = γ_{p+q} with p, q counted in units of u/(1−·), together with √2γ₂ ≤ γ₃, which
holds since √2·2u/(1−2u) ≤ 3u/(1−3u) for u = 2⁻⁵³. The last step γ_{k+2} ≤ √2γ_{k+1} holds since γ_{k+2}/γ_{k+1} =
((k+2)/(k+1))·((1−(k+1)u)/(1−(k+2)u)) ≤ 2·(1+O(u)) ≤ √2 only for k ≥ 2; for k = 1, γ₃ ≤ √2γ₂ requires
3u/(1−3u) ≤ √2·2u/(1−2u), i.e. 3(1−2u) ≤ 2√2(1−3u), i.e. 3 − 6u ≤ 2.8284 − 8.485u, which is **false**. See the
Findings.)

(ii) *The four real sums accumulated separately.* Here Σ_j a_r b_r, Σ_j a_i b_i, Σ_j a_r b_i, Σ_j a_i b_r are each a
real dot product of k terms, hence within γ_k Σ_j |a_j||b_j| componentwise of the exact real sum; the two
combinations at the end add one rounding each. The modulus bound uses the same inequality
(|a_r b_r| + |a_i b_i|)² + (|a_r b_i| + |a_i b_r|)² ≤ 2|a|²|b|², giving c_k ≤ √2 γ_{k+1}. This re-derivation agrees
with the constant stated.

(iii) *One chain of 2k real products and sums per component.* Each real component is then a dot product of 2k real
terms, so its error is bounded by γ_{2k} of the sum of the moduli of those 2k terms, and the modulus of the
two-component error is at most √2 γ_{2k} Σ_j |a_j||b_j|; this is the stated c_k = √2γ_{2k}.

The constant the package uses is γ̇_k = 2γ_{k+4}. The re-derivation of the comparison: for the admitted orders (i)
and (ii), c_k ≤ √2γ_{k+1}, and √2γ_{k+1} ≤ 2γ_{k+4} holds since √2 ≤ 2 and γ is increasing in its index; so
c_k ≤ γ̇_k, and every bound of C-04 that carries γ̇ is valid. For the excluded order (iii), c_k = √2γ_{2k}, and
√2γ_{2k} > 2γ_{k+4} as soon as √2·2k·(1 + O(u)) > 2(k+4), i.e. (√2 − 1)k > 4 + O(u), i.e. k ≥ 10 (k = 10 gives
√2·10 = 14.142 > 14 = k + 4; k = 9 gives 12.728 < 13). The document's claim "above the 2γ_{k+4} of `gamma_dot` for
k ≥ 10" is therefore exactly right, and so is C-04's wording "would need √2γ_{2m} for m terms instead". Hence the
hypothesis added is precisely the hypothesis C-04's complex constants need: it is the statement that order (iii)
does not occur, which is exactly what is required for c_k ≤ γ̇_k, and it is not needed for real data, where
c_k = γ_k = γ̇_k in any order by Higham's Lemma 3.1 with no assumption.

**Part 2 (placement).** C-04's γ̇ constants enter through the statements of section 1 (the lift's rounding terms),
not only through its proof; the hypothesis is placed at the end of section 1, before "## 2 Proof", so it is
stated where the statements use it. Since the paragraph is an added hypothesis and not a weakening, every
statement of C-04 remains at least as strong as before for real data (where the paragraph is vacuous) and is now
correctly qualified for complex data. No constant in C-04 is changed, so no bound moves.

### Findings

**F1 (the chain quoted in Assumption C is not valid at k = 1).** The chain "c_1 = √2γ₂ and, for k ≥ 2,
c_k ≤ … ≤ γ_{k+2} ≤ √2γ_{k+1}" closes with the final inequality γ_{k+2} ≤ √2γ_{k+1}, which the text uses for
k ≥ 2 only, and separately asserts c_1 = √2γ₂, which is the k = 1 case of "c_k ≤ √2γ_{k+1}" with equality. So the
summary "c_k = √2 γ_{k+1}" is consistent at k = 1 and the chain is only invoked for k ≥ 2; the re-derivation
confirms γ_{k+2} ≤ √2γ_{k+1} for k ≥ 2 and finds it false at k = 1, where the text does not use it. This is a
remark on the quoted passage of `labels_underflow.md`, not on C-04, whose paragraph quotes only the conclusion.
Exact instance of the failure of the unused step at k = 1, u = 2⁻⁵³: γ₃ = 3u/(1 − 3u) and √2γ₂ = √2·2u/(1 − 2u);
γ₃/(√2γ₂) = (3(1 − 2u))/(2√2(1 − 3u)) = 1.06066017… > 1. Counterexample: this is an instance, affecting a step of
`labels_underflow.md` that C-04 does not use.

**F2 (the paragraph does not name the index convention).** C-04's paragraph says "a kernel that added the real
products of different terms in one running sum would need √2γ_{2m} for m terms instead", without saying that this
exceeds γ̇_m only from m ≥ 10 on, so a reader might take the clause as asserting failure for every m. The
re-derivation finds the clause true as a statement of what the constant would be, and the comparison with γ̇ is
given in `labels_underflow.md`. Counterexample: none.

**F3 (the unchecked hypothesis is named as unchecked).** The paragraph states that the library does not check the
order of evaluation. The re-derivation confirms no code path in the mapped functions inspects the BLAS kernel; for
SciPy's sparse products the order is order (i) by their implementation, so the hypothesis is discharged there and
is a genuine assumption only on the dense BLAS path. The paragraph's wording covers both. Counterexample: none.

### Verdict

* Added hypothesis paragraph (Assumption C, end of section 1): AGREES-WITH-REMARKS — the hypothesis is exactly
  c_k ≤ √2γ_{k+1} ≤ γ̇_k, which is what every complex γ̇ of C-04 needs, and it is placed where the statements use
  it; the remarks F1 and F2 concern the quoted passage of `labels_underflow.md` and the omitted index threshold,
  not any bound of C-04.

**Verdict: AGREES-WITH-REMARKS — the added hypothesis is exactly what C-04's complex γ̇ constants require and is
placed in section 1 where the statements use it; no constant or code mapping changes, and the remarks concern only
the wording of the quoted chain and the omitted threshold m ≥ 10.**

## Further re-derivation of the changes of review round 17b: the S1 string (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Of the functions that `C-04_correlation_lift.md` maps, exactly one changed in review round 17b:
`certify._check_model_fidelity`, and in it only the text of one element of the `assumptions` list of the S1
matrix-free record — the entry `"docs/proofs/D-02_matrix-free.md (derived, independent re-derivation pending)"`
is replaced by `"docs/proofs/D-02_matrix-free.md (derived; no product of the matrix-free passes below 2^-1022,
assumed and not scanned; independent re-derivations: docs/proofs/VERDICTS.md)"`. The change is confined to the
string literal: the branch condition (`opts.matrix_free and op is None`), the evidence dictionary `ev`, the
status `"CERTIFIED"`, the summary line (which concatenates `hyp["statement"]`, unchanged), the elapsed time and
the three returned values are all identical before and after. The other changed functions of round 17b —
`enclosure.OperatorAdapter.__init__`, `localops.LocalSpace.shift_components`, `localops.LocalSpace.matrix` and
the content of D-02, thm1 and `certify._NOT_HERMITIAN_ACTION` — are not among this document's mapped functions;
no statement of C-04 names them.

Does a statement or step of C-04 use the changed function? Only through its record, and only through numerical
and status fields. The passage of C-04 that the material gives is its appearance in the `fp_modulus-up` table:
`correlations.compress_operator` (Lemma 1) forms |O||X| and |V|ᵀ|O||V| with upper moduli. That is a rounding-
direction statement about moduli and does not touch `certify._check_model_fidelity` at all. Lemma 1 and the lift
it supports take as data the compressed operator, the isometry defect and the S2/S3 enclosures; they read
statuses and numbers from the certificate, never the text of an `assumptions` entry. This leg finds no statement
and no step of C-04 whose hypothesis, conclusion or constant depends on the wording of that entry, and none
whose value could change: the string is not parsed, compared, hashed into any bound, or branched on anywhere a
C-04 quantity is formed. The change is therefore inert for this document. For the record, the new wording is
also the accurate one with respect to D-02 as it now stands: "no product of the matrix-free passes below
2^-1022" is hypothesis H-uf verbatim, and "assumed and not scanned" is D-02's own statement that the code does
not check it, so a reader of a C-04 certificate now sees the hypothesis under which the matrix-free S1 record
was issued, where before the entry said only that a re-derivation was pending.

### Findings

**F1.** `certify._check_model_fidelity` is the only mapped function of C-04 that changed in round 17b, and only
in the text of one assumption string; every numerical field, status and return value of the matrix-free branch
is unchanged. Counterexample: none.

**F2.** No statement or step of C-04 uses the text of that string: Lemma 1 and the correlation lift consume
numerical quantities (moduli, defects, enclosures) and statuses, never an `assumptions` entry. Counterexample:
none.

**F3 (observation, not a violation).** The string is part of the certificate record, so a consumer comparing two
certificates byte for byte across versions would see a difference in the `assumptions` list of a matrix-free S1
statement. That is a record-format observation; no bound, status or numerical field of C-04 changes.
Counterexample: none.

### Verdict

- All statements and steps of C-04 under the changes of round 17b: **AGREES** — the one changed mapped function
  changed only in the text of an assumption string, which no statement or step of C-04 uses.

**Verdict: AGREES — only `certify._check_model_fidelity` changed among C-04's mapped functions, and only in the text of an assumption string that no statement or step of C-04 uses.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived: cyclicity; ||V P V^H - Q P Q^H||_1 <= g delta(1 + sqrt(1 + iota)), half the stated bound; compression error with c_{w_O}, c_{w_V} composed. Same as section 2. Test 120 lifts, scales 2^-1070 to 2^600, fields and printed intervals for Pi_V and Pi_Q: 0 wrong, largest ratio 0.15. B S6 and C C4-1 are resolved. The scripts' missing controls (C) are still open and do not touch the statement.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES-WITH-REMARKS |
| 8ba080c | AGREES |
| 9941aa8 | AGREES-WITH-REMARKS |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Carried over; no change in the document or its functions.

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES |
| 33c1719 | AGREES |
| d854f86 | AGREES |
