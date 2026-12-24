import CertifyMathlib.Enclosure.Cluster

/-!
# Theorem 2, sharp form (clusters with non-orthonormal vectors)

`docs/proofs/thm2_polar-factor.md`. `X : F → E` (the `n × g` matrix of claimed vectors) satisfies
`σ ‖z‖ ≤ ‖X z‖` with `σ > 0`, `Λ` is symmetric on `F` with eigenvalues `μ_j`, and
`‖A X z - X Λ z‖ ≤ nR ‖z‖`. Then there are `g` distinct indices with `|λ_{i_j} - μ_j| ≤ nR / σ`
(Kahan 1967; Cao, Xie and Li 1996). With `‖Xᴴ X - I‖ ≤ η < 1` one may take `σ = √(1 - η)`.

The proof is that of the document. `P` is the spectral projector of `A` onto the eigenvalues outside
the enlarged interval, `S` the span of the eigenvectors of `Λ` in the interval, `m` the norm of
`P X` on `S`. If the enlarged interval held too few eigenvalues, a nonzero `z ∈ S` would have
`P X z = X z`, so `m ≥ σ`; and `(A - c) P X z = P R z + P X (Λ - c) z` with `(Λ - c) z ∈ S` bounds
`m` below that. The matching on the line is `exists_strictMono_matching` of `Kahan.lean`.
-/

open scoped InnerProductSpace ComplexConjugate
open Module Finset

namespace CertifyMathlib.Enclosure

variable {𝕜 : Type*} [RCLike 𝕜] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace 𝕜 E]
  {F : Type*} [NormedAddCommGroup F] [InnerProductSpace 𝕜 F]

section Projector

variable {A : E →ₗ[𝕜] E} {ι : Type*} [Fintype ι] [DecidableEq ι] (D : EigenData A ι)

/-- The spectral projector of `A` onto the eigenvectors with index outside `s`. -/
noncomputable def outside (s : Finset ι) : E →ₗ[𝕜] E :=
  diagMap D.basis fun i => if i ∈ s then 0 else 1

theorem repr_outside (s : Finset ι) (y : E) (i : ι) :
    D.basis.repr (outside D s y) i = if i ∈ s then 0 else D.basis.repr y i := by
  rw [outside, repr_diagMap]
  split_ifs <;> simp

theorem outside_norm_le (s : Finset ι) (y : E) : ‖outside D s y‖ ≤ ‖y‖ := by
  have h := (diagEigenData D.basis fun i => if i ∈ s then (0 : ℝ) else 1).norm_apply_le
    (diagMap_isSymmetric D.basis _) (M := 1) zero_le_one (fun i => by
      simp only [diagEigenData]
      split_ifs <;> simp) y
  simpa [outside] using h

theorem outside_comm (hA : A.IsSymmetric) (s : Finset ι) (y : E) :
    A (outside D s y) = outside D s (A y) := by
  apply D.basis.repr.injective
  refine PiLp.ext fun i => ?_
  rw [D.repr_apply hA, repr_outside, repr_outside, D.repr_apply hA]
  split_ifs <;> simp

theorem outside_eq_self (s : Finset ι) {y : E} (h : ∀ i ∈ s, D.basis.repr y i = 0) :
    outside D s y = y := by
  apply D.basis.repr.injective
  refine PiLp.ext fun i => ?_
  rw [repr_outside]
  split_ifs with hi
  · exact (h i hi).symm
  · rfl

/-- `A - c` is bounded below by `d` on the range of the projector when the eigenvalues outside `s`
have distance at least `d` from `c`. -/
theorem le_norm_outside (hA : A.IsSymmetric) (s : Finset ι) {c d : ℝ} (hd : 0 ≤ d)
    (h : ∀ i, i ∉ s → d ≤ |D.eig i - c|) (y : E) :
    d * ‖outside D s y‖ ≤ ‖A (outside D s y) - (c : 𝕜) • outside D s y‖ := by
  refine (pow_le_pow_iff_left₀ (mul_nonneg hd (norm_nonneg _)) (norm_nonneg _) two_ne_zero).mp ?_
  rw [D.norm_sub_smul_sq hA, mul_pow, D.norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [repr_outside]
  split_ifs with hi
  · simp
  · refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
    rw [← sq_abs (D.eig i - c)]
    exact pow_le_pow_left₀ hd (h i hi) 2

end Projector

/-- **Interval lemma for vectors that are not orthonormal**:
`#{μ_l ∈ [a, b]} ≤ #{λ_i ∈ [a - r, b + r]}` with `r σ = nR`. -/
theorem sharp_interval_count [FiniteDimensional 𝕜 E] {A : E →ₗ[𝕜] E} (hA : A.IsSymmetric)
    {ι : Type*} [Fintype ι] [DecidableEq ι] (D : EigenData A ι) {Λ : F →ₗ[𝕜] F}
    (hΛ : Λ.IsSymmetric) {κ : Type*} [Fintype κ] (DΛ : EigenData Λ κ) (X : F →ₗ[𝕜] E)
    {σ nR r : ℝ} (hσ : 0 < σ) (hX : ∀ z, σ * ‖z‖ ≤ ‖X z‖) (hr0 : 0 ≤ r) (hr : r * σ = nR)
    (hR : ∀ z, ‖A (X z) - X (Λ z)‖ ≤ nR * ‖z‖) {a b : ℝ} (hab : a ≤ b) :
    (univ.filter fun l => a ≤ DΛ.eig l ∧ DΛ.eig l ≤ b).card ≤
      (univ.filter fun i => a - r ≤ D.eig i ∧ D.eig i ≤ b + r).card := by
  classical
  set T := univ.filter fun l => a ≤ DΛ.eig l ∧ DΛ.eig l ≤ b with hT
  set s := univ.filter fun i => a - r ≤ D.eig i ∧ D.eig i ≤ b + r with hs
  set S := DΛ.span T with hS
  set c : ℝ := (a + b) / 2 with hc
  set h : ℝ := (b - a) / 2 with hh
  have hh0 : 0 ≤ h := by rw [hh]; linarith
  have : FiniteDimensional 𝕜 F := DΛ.basis.toBasis.finiteDimensional_of_finite
  -- a distance `d > h + r` of all eigenvalues outside the enlarged interval from its centre
  obtain ⟨d, hd, hdist⟩ : ∃ d, h + r < d ∧ ∀ i, i ∉ s → d ≤ |D.eig i - c| := by
    have hout : ∀ i, i ∉ s → h + r < |D.eig i - c| := by
      intro i hi
      by_contra hle
      push Not at hle
      rw [abs_le] at hle
      apply hi
      rw [hs, Finset.mem_filter]
      refine ⟨Finset.mem_univ _, ?_, ?_⟩ <;> rw [hc, hh] at hle <;> linarith [hle.1, hle.2]
    by_cases hne : (sᶜ).Nonempty
    · obtain ⟨i₀, hi₀, hmin⟩ := Finset.exists_min_image sᶜ (fun i => |D.eig i - c|) hne
      exact ⟨|D.eig i₀ - c|, hout i₀ (Finset.mem_compl.mp hi₀),
        fun i hi => hmin i (Finset.mem_compl.mpr hi)⟩
    · refine ⟨h + r + 1, by linarith, fun i hi => ?_⟩
      exact absurd ⟨i, Finset.mem_compl.mpr hi⟩ hne
  have hd0 : 0 ≤ d := by linarith
  by_contra hlt
  -- a nonzero `z ∈ S` with `P X z = X z`
  have hXinj : Function.Injective X := by
    intro z w hzw
    have h0 : σ * ‖z - w‖ ≤ 0 := by
      have := hX (z - w)
      rwa [map_sub, hzw, sub_self, norm_zero] at this
    have h1 : ‖z - w‖ = 0 := le_antisymm (by
      by_contra hp
      push Not at hp
      linarith [mul_pos hσ hp]) (norm_nonneg _)
    exact sub_eq_zero.mp (norm_eq_zero.mp h1)
  have hY : finrank 𝕜 (S.map X) = T.card := by
    rw [← DΛ.finrank_span]
    exact (LinearEquiv.finrank_eq (Submodule.equivMapOfInjective X hXinj _)).symm
  obtain ⟨z₀, hz₀S, hz₀, hz₀P⟩ : ∃ z ∈ S, z ≠ 0 ∧ outside D s (X z) = X z := by
    by_contra hno
    push Not at hno
    apply hlt
    rw [← hY]
    apply D.finrank_le_card_of_support (S.map X) s
    intro y hy hzero
    obtain ⟨z, hz, rfl⟩ := Submodule.mem_map.mp hy
    by_contra hne
    exact hno z hz (fun h0 => hne (by rw [h0, map_zero])) (outside_eq_self D s hzero)
  -- the norm `m` of `P X` on `S`
  let B : S →L[𝕜] E := LinearMap.toContinuousLinearMap ((outside D s ∘ₗ X) ∘ₗ S.subtype)
  have hB : ∀ z : S, B z = outside D s (X z) := fun z => rfl
  have hmσ : σ ≤ ‖B‖ := by
    have h1 := B.le_opNorm ⟨z₀, hz₀S⟩
    rw [hB] at h1
    simp only at h1
    rw [hz₀P] at h1
    exact le_of_mul_le_mul_right ((hX z₀).trans h1) (norm_pos_iff.mpr hz₀)
  have hkey : ∀ z : S, d * ‖B z‖ ≤ (nR + ‖B‖ * h) * ‖z‖ := by
    intro z
    have hz := z.2
    -- `(Λ - c) z ∈ S`, of norm at most `h ‖z‖`
    have hΛS : Λ (z : F) - (c : 𝕜) • (z : F) ∈ S := by
      refine S.sub_mem ?_ (S.smul_mem _ hz)
      have : S ≤ S.comap Λ := by
        rw [hS, EigenData.span, Submodule.span_le]
        rintro _ ⟨⟨j, hj⟩, rfl⟩
        show Λ (DΛ.basis j) ∈ DΛ.span T
        rw [DΛ.apply_basis]
        exact Submodule.smul_mem _ _ (DΛ.basis_mem_span hj)
      exact this hz
    have hΛn : ‖Λ (z : F) - (c : 𝕜) • (z : F)‖ ≤ h * ‖(z : F)‖ :=
      DΛ.norm_sub_smul_le hΛ hh0 (fun l hl => by
        have hls : a ≤ DΛ.eig l ∧ DΛ.eig l ≤ b := by
          by_contra hns
          exact hl (DΛ.repr_eq_zero_of_mem_span hz (by simpa [hT] using hns))
        rw [abs_le, hc, hh]
        constructor <;> linarith [hls.1, hls.2])
    have e : A (outside D s (X z)) - (c : 𝕜) • outside D s (X z) =
        outside D s (A (X z) - X (Λ z)) + B ⟨_, hΛS⟩ := by
      rw [hB, outside_comm D hA]
      simp only [map_sub, map_smul]
      abel
    have h1 := le_norm_outside D hA s hd0 hdist (X z)
    rw [e] at h1
    have h2 : ‖B ⟨_, hΛS⟩‖ ≤ ‖B‖ * (h * ‖(z : F)‖) :=
      (B.le_opNorm _).trans (mul_le_mul_of_nonneg_left hΛn (norm_nonneg _))
    have h3 := (outside_norm_le D s (A (X z) - X (Λ z))).trans (hR z)
    calc d * ‖B z‖ ≤ _ := h1
      _ ≤ _ := norm_add_le _ _
      _ ≤ nR * ‖(z : F)‖ + ‖B‖ * (h * ‖(z : F)‖) := add_le_add h3 h2
      _ = (nR + ‖B‖ * h) * ‖z‖ := by rw [Submodule.norm_coe]; ring
  have hnR0 : 0 ≤ nR := by rw [← hr]; exact mul_nonneg hr0 hσ.le
  have hdpos : 0 < d := by linarith
  have hBle : ‖B‖ ≤ (nR + ‖B‖ * h) / d := by
    refine B.opNorm_le_bound (div_nonneg (by positivity) hd0) fun z => ?_
    rw [div_mul_eq_mul_div, le_div_iff₀ hdpos]
    linarith [hkey z]
  rw [le_div_iff₀ hdpos] at hBle
  -- `(d - h) σ ≤ (d - h) m ≤ nR = r σ < (d - h) σ`
  have h4 : (d - h) * σ ≤ (d - h) * ‖B‖ := mul_le_mul_of_nonneg_left hmσ (by linarith)
  have h5 : r * σ < (d - h) * σ := mul_lt_mul_of_pos_right (by linarith) hσ
  linarith

/-- **Theorem 2, sharp form**, eigenvalues in increasing order. -/
theorem cluster_sharp_monotone [FiniteDimensional 𝕜 E] {N g : ℕ} {A : E →ₗ[𝕜] E}
    (hA : A.IsSymmetric) (D : EigenData A (Fin N)) (hD : Monotone D.eig) {Λ : F →ₗ[𝕜] F}
    (hΛ : Λ.IsSymmetric) (DΛ : EigenData Λ (Fin g)) (hDΛ : Monotone DΛ.eig) (X : F →ₗ[𝕜] E)
    {σ nR : ℝ} (hσ : 0 < σ) (hX : ∀ z, σ * ‖z‖ ≤ ‖X z‖) (hnR : 0 ≤ nR)
    (hR : ∀ z, ‖A (X z) - X (Λ z)‖ ≤ nR * ‖z‖) :
    ∃ τ : Fin g → Fin N, StrictMono τ ∧ ∀ j, |D.eig (τ j) - DΛ.eig j| ≤ nR / σ := by
  apply exists_strictMono_matching hD
  intro j k hjk
  have h1 := sharp_interval_count hA D hΛ DΛ X hσ hX (div_nonneg hnR hσ.le)
    (div_mul_cancel₀ nR hσ.ne') hR (hDΛ hjk)
  refine le_trans ?_ h1
  have hsub : Finset.Icc j k ⊆
      univ.filter fun l => DΛ.eig j ≤ DΛ.eig l ∧ DΛ.eig l ≤ DΛ.eig k := by
    intro l hl
    rw [Finset.mem_Icc] at hl
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨hDΛ hl.1, hDΛ hl.2⟩
  have h2 := Finset.card_le_card hsub
  rw [Fin.card_Icc] at h2
  have h3 : (j : ℕ) ≤ k := Fin.le_iff_val_le_val.mp hjk
  omega

/-- **Theorem 2, sharp form**, in Mathlib's order (eigenvalues decreasing). -/
theorem cluster_sharp [FiniteDimensional 𝕜 E] {N g : ℕ} {A : E →ₗ[𝕜] E}
    (hA : A.IsSymmetric) (D : EigenData A (Fin N)) (hD : Antitone D.eig) {Λ : F →ₗ[𝕜] F}
    (hΛ : Λ.IsSymmetric) (DΛ : EigenData Λ (Fin g)) (hDΛ : Antitone DΛ.eig) (X : F →ₗ[𝕜] E)
    {σ nR : ℝ} (hσ : 0 < σ) (hX : ∀ z, σ * ‖z‖ ≤ ‖X z‖) (hnR : 0 ≤ nR)
    (hR : ∀ z, ‖A (X z) - X (Λ z)‖ ≤ nR * ‖z‖) :
    ∃ τ : Fin g → Fin N, StrictMono τ ∧ ∀ j, |D.eig (τ j) - DΛ.eig j| ≤ nR / σ := by
  have hm : Monotone (D.reindex Fin.revPerm).eig := by
    intro i j h
    simp only [EigenData.reindex, Function.comp_apply, Fin.revPerm_symm, Fin.revPerm_apply]
    exact hD (Fin.rev_le_rev.mpr h)
  have hmΛ : Monotone (DΛ.reindex Fin.revPerm).eig := by
    intro i j h
    simp only [EigenData.reindex, Function.comp_apply, Fin.revPerm_symm, Fin.revPerm_apply]
    exact hDΛ (Fin.rev_le_rev.mpr h)
  obtain ⟨τ, hτ, hb⟩ := cluster_sharp_monotone hA (D.reindex Fin.revPerm) hm hΛ
    (DΛ.reindex Fin.revPerm) hmΛ X hσ hX hnR hR
  refine ⟨fun j => Fin.rev (τ (Fin.rev j)), ?_, ?_⟩
  · intro j j' h
    exact Fin.rev_lt_rev.mpr (hτ (Fin.rev_lt_rev.mpr h))
  · intro j
    have := hb (Fin.rev j)
    simpa [EigenData.reindex, Fin.revPerm_symm, Fin.revPerm_apply] using this

/-- `√(1 - η) ‖z‖ ≤ ‖X z‖` when the Gram map is within `η` of the identity. -/
theorem sqrt_mul_norm_le {X : F →ₗ[𝕜] E} {G : F →ₗ[𝕜] F}
    (hG : ∀ u v, ⟪X u, X v⟫_𝕜 = ⟪G u, v⟫_𝕜) {η : ℝ} (hη1 : η < 1)
    (hη : ∀ z, ‖G z - z‖ ≤ η * ‖z‖) (z : F) : √(1 - η) * ‖z‖ ≤ ‖X z‖ := by
  refine (pow_le_pow_iff_left₀ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))
    (norm_nonneg _) two_ne_zero).mp ?_
  rw [mul_pow, Real.sq_sqrt (by linarith)]
  have h1 : ‖X z‖ ^ 2 = ‖z‖ ^ 2 + RCLike.re ⟪G z - z, z⟫_𝕜 := by
    rw [← inner_self_eq_norm_sq (𝕜 := 𝕜) (X z), hG, inner_sub_left, map_sub,
      inner_self_eq_norm_sq (𝕜 := 𝕜) z]
    ring
  have h2 : |RCLike.re ⟪G z - z, z⟫_𝕜| ≤ ‖G z - z‖ * ‖z‖ :=
    (RCLike.abs_re_le_norm _).trans (norm_inner_le_norm _ _)
  have h3 : ‖G z - z‖ * ‖z‖ ≤ η * ‖z‖ * ‖z‖ :=
    mul_le_mul_of_nonneg_right (hη z) (norm_nonneg _)
  have h4 := (abs_le.mp h2).1
  rw [h1]
  nlinarith

/-- **Theorem 6, steps 1 and 2** (`docs/proofs/thm6_projector.md`): the part of the claimed vectors
outside the cluster. The eigenvalues of `Λ` lie in `[c - h, c + h]`, the eigenvalues of `A` with
index outside `s` have distance at least `h + dist` from `c`; then `‖(1 - P) X z‖ ≤ (nR / dist) ‖z‖`,
with `1 - P` the projector `outside D s`. -/
theorem outside_apply_le {A : E →ₗ[𝕜] E} (hA : A.IsSymmetric) {ι : Type*} [Fintype ι]
    [DecidableEq ι] (D : EigenData A ι) {Λ : F →ₗ[𝕜] F} (hΛ : Λ.IsSymmetric) {κ : Type*}
    [Fintype κ] (DΛ : EigenData Λ κ) (X : F →ₗ[𝕜] E) {nR c h dist : ℝ} (hh : 0 ≤ h)
    (hdist : 0 < dist) (hnR : 0 ≤ nR) (hin : ∀ j, |DΛ.eig j - c| ≤ h) (s : Finset ι)
    (hout : ∀ i, i ∉ s → h + dist ≤ |D.eig i - c|)
    (hR : ∀ z, ‖A (X z) - X (Λ z)‖ ≤ nR * ‖z‖) (z : F) :
    ‖outside D s (X z)‖ ≤ nR / dist * ‖z‖ := by
  have : FiniteDimensional 𝕜 F := DΛ.basis.toBasis.finiteDimensional_of_finite
  let B : F →L[𝕜] E := LinearMap.toContinuousLinearMap (outside D s ∘ₗ X)
  have hB : ∀ z : F, B z = outside D s (X z) := fun z => rfl
  have hkey : ∀ z : F, (h + dist) * ‖B z‖ ≤ (nR + ‖B‖ * h) * ‖z‖ := by
    intro z
    have e : A (outside D s (X z)) - (c : 𝕜) • outside D s (X z) =
        outside D s (A (X z) - X (Λ z)) + B (Λ z - (c : 𝕜) • z) := by
      rw [hB, outside_comm D hA]
      simp only [map_sub, map_smul]
      abel
    have h1 := le_norm_outside D hA s (by linarith) hout (X z)
    rw [e] at h1
    have h2 : ‖B (Λ z - (c : 𝕜) • z)‖ ≤ ‖B‖ * (h * ‖z‖) :=
      (B.le_opNorm _).trans (mul_le_mul_of_nonneg_left
        (DΛ.norm_sub_smul_le hΛ hh (fun l _ => hin l)) (norm_nonneg _))
    have h3 := (outside_norm_le D s (A (X z) - X (Λ z))).trans (hR z)
    calc (h + dist) * ‖B z‖ ≤ _ := h1
      _ ≤ _ := norm_add_le _ _
      _ ≤ nR * ‖z‖ + ‖B‖ * (h * ‖z‖) := add_le_add h3 h2
      _ = (nR + ‖B‖ * h) * ‖z‖ := by ring
  have hpos : 0 < h + dist := by linarith
  have hBle : ‖B‖ ≤ (nR + ‖B‖ * h) / (h + dist) := by
    refine B.opNorm_le_bound (div_nonneg (by positivity) hpos.le) fun z => ?_
    rw [div_mul_eq_mul_div, le_div_iff₀ hpos]
    linarith [hkey z]
  rw [le_div_iff₀ hpos] at hBle
  have hBd : ‖B‖ ≤ nR / dist := by
    rw [le_div_iff₀ hdist]
    linarith
  exact (B.le_opNorm z).trans (mul_le_mul_of_nonneg_right hBd (norm_nonneg _))

/-- The same bound for the polar factor `Q̂` of `X`: `‖(1 - P) Q̂ z‖ ≤ (ρ / dist) ‖z‖` with
`ρ = nR / √(1 - η)`. This is the hypothesis `‖(1 - P) Q̂‖ ≤ s` of the later steps of Theorem 6. -/
theorem outside_polarQ_le {A : E →ₗ[𝕜] E} (hA : A.IsSymmetric) {ι : Type*} [Fintype ι]
    [DecidableEq ι] (D : EigenData A ι) {Λ : F →ₗ[𝕜] F} (hΛ : Λ.IsSymmetric) {κ : Type*}
    [Fintype κ] (DΛ : EigenData Λ κ) (X : F →ₗ[𝕜] E) {G : F →ₗ[𝕜] F} {κ' : Type*} [Fintype κ']
    [DecidableEq κ'] (DG : EigenData G κ') {η : ℝ} (hη1 : η < 1)
    (hη : ∀ z, ‖G z - z‖ ≤ η * ‖z‖) {nR c h dist : ℝ} (hh : 0 ≤ h) (hdist : 0 < dist)
    (hnR : 0 ≤ nR) (hin : ∀ j, |DΛ.eig j - c| ≤ h) (s : Finset ι)
    (hout : ∀ i, i ∉ s → h + dist ≤ |D.eig i - c|)
    (hR : ∀ z, ‖A (X z) - X (Λ z)‖ ≤ nR * ‖z‖) (z : F) :
    ‖outside D s (polarQ DG X z)‖ ≤ nR / √(1 - η) / dist * ‖z‖ := by
  have h1 := outside_apply_le hA D hΛ DΛ X hh hdist hnR hin s hout hR (polarMinv DG z)
  have h2 := mul_le_mul_of_nonneg_left (polarMinv_le DG hη1 hη z) (div_nonneg hnR hdist.le)
  have e : nR / √(1 - η) / dist * ‖z‖ = nR / dist * ((√(1 - η))⁻¹ * ‖z‖) := by
    rw [div_right_comm, div_eq_mul_inv (nR / dist), mul_assoc]
  rw [e]
  exact h1.trans h2

/-- A strictly increasing map between `Fin` types of the same size keeps the values. -/
theorem strictMono_fin_val {N g : ℕ} (hN : g = N) {τ : Fin g → Fin N} (hτ : StrictMono τ)
    (j : Fin g) : (τ j : ℕ) = j := by
  subst hN
  have h := Subsingleton.elim (hτ.orderIsoOfSurjective _
    (Finite.surjective_of_injective hτ.injective)) (OrderIso.refl _)
  have := congrArg (fun f : Fin g ≃o Fin g => (f j : ℕ)) h
  simpa using this

/-! ### Matrix form -/

open Matrix

variable {n m : Type*} [Fintype n] [DecidableEq n] [Fintype m] [DecidableEq m]

/-- **Theorem 2** for matrices: `A` Hermitian `n × n`, `X` an `n × m` matrix of claimed vectors with
`‖Xᴴ X - I‖ ≤ η < 1`, `Λ` Hermitian `m × m`, `nR ≥ ‖A X - X Λ‖`. The eigenvalues of `Λ` are matched
to distinct eigenvalues of `A` within `ρ = nR / √(1 - η)` (both in Mathlib's sorted order). -/
theorem cluster_enclosure_sharp {A : Matrix n n 𝕜} (hA : A.IsHermitian) {X : Matrix n m 𝕜}
    {Λ : Matrix m m 𝕜} (hΛ : Λ.IsHermitian) {η nR : ℝ} (hη1 : η < 1) (hnR : 0 ≤ nR)
    (hη : ∀ z, ‖toEuclideanLin (Xᴴ * X) z - z‖ ≤ η * ‖z‖)
    (hR : ∀ z, ‖toEuclideanLin (A * X - X * Λ) z‖ ≤ nR * ‖z‖) :
    ∃ τ : Fin (Fintype.card m) → Fin (Fintype.card n), StrictMono τ ∧
      ∀ j, |hA.eigenvalues₀ (τ j) - hΛ.eigenvalues₀ j| ≤ nR / √(1 - η) :=
  cluster_sharp (isSymmetric_of_isHermitian hA) (sortedEigenData hA) hA.eigenvalues₀_antitone
    (isSymmetric_of_isHermitian hΛ) (sortedEigenData hΛ) hΛ.eigenvalues₀_antitone
    (toEuclideanLin X) (Real.sqrt_pos.mpr (by linarith))
    (sqrt_mul_norm_le (inner_toEuclideanLin_gram X) hη1 hη) hnR
    (fun z => by simpa [map_sub, Matrix.toLpLin_mul_same] using hR z)

/-- **Theorem 8, comparison of the spectra** (`docs/proofs/thm8_rho.md`): when `X` has as many columns
as `A` has rows (the stacked sector isometries `W`, with `Λ` the block matrix `B`), the sorted
eigenvalues of `A` and of `Λ` with the same index differ by at most `nR / √(1 - η)`. -/
theorem spectrum_sharp {A : Matrix n n 𝕜} (hA : A.IsHermitian) {X : Matrix n m 𝕜}
    {Λ : Matrix m m 𝕜} (hΛ : Λ.IsHermitian) {η nR : ℝ} (hη1 : η < 1) (hnR : 0 ≤ nR)
    (hcard : Fintype.card m = Fintype.card n)
    (hη : ∀ z, ‖toEuclideanLin (Xᴴ * X) z - z‖ ≤ η * ‖z‖)
    (hR : ∀ z, ‖toEuclideanLin (A * X - X * Λ) z‖ ≤ nR * ‖z‖) (j : Fin (Fintype.card m)) :
    |hA.eigenvalues₀ (Fin.cast hcard j) - hΛ.eigenvalues₀ j| ≤ nR / √(1 - η) := by
  obtain ⟨τ, hτ, hb⟩ := cluster_enclosure_sharp hA hΛ hη1 hnR hη hR
  have h : τ j = Fin.cast hcard j := Fin.ext (by simpa using strictMono_fin_val hcard hτ j)
  rw [← h]
  exact hb j

end CertifyMathlib.Enclosure
