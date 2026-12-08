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
