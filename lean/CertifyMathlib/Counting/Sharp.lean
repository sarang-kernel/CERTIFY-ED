import CertifyMathlib.Counting.Compose
import CertifyMathlib.Counting.Theorem6
import CertifyMathlib.Enclosure.ClusterSharp

/-!
# Theorems 6 and 8 with the sharp radius `ρ = ‖R‖ / √(1 - η)`

* `thm6_sharp`: Theorem 6, first bound, `‖Q̂ Q̂ᴴ - P‖ ≤ ρ / dist` with `ρ = ‖A X - X Λ‖ / √(1 - η)`
  and `dist` the distance of the other eigenvalues from the interval of the claimed values. The other
  two bounds are `thm6_X` and `thm6_trace`, which take any `s`.
* `thm8_sharp`: Theorem 8 with `ρ = ‖H W - W B‖ / √(1 - η)`, for the matrix `W = [V_1 ⋯ V_m]` of the
  sector bases, as `compose.certify_low_energy` computes it.
-/

namespace CertifyMathlib.Counting

open Matrix
open scoped InnerProductSpace

variable {𝕜 : Type*} [RCLike 𝕜]

section Projector

variable {n g : Type*} [Fintype n] [DecidableEq n] [Fintype g] [DecidableEq g]
  {A : Matrix n n 𝕜} (hA : A.IsHermitian)

/-- **Theorem 6**, first bound, with `s = nR / √(1 - η) / dist < 1`. -/
theorem thm6_sharp (T : Finset n) {X : Matrix n g 𝕜} {η : ℝ} (hη1 : η < 1)
    (hη : ∀ z, ‖toEuclideanLin (Xᴴ * X) z - z‖ ≤ η * ‖z‖) {Λ : Matrix g g 𝕜}
    {c w dist nR : ℝ} (hdist : 0 < dist) (hw : 0 ≤ w) (hnR : 0 ≤ nR)
    (hΛ : ∀ z, ‖toEuclideanLin (Λ - (c : 𝕜) • (1 : Matrix g g 𝕜)) z‖ ≤ w * ‖z‖)
    (hgap : ∀ i, i ∉ T → w + dist ≤ |hA.eigenvalues i - c|)
    (hR : ∀ z, ‖toEuclideanLin (A * X - X * Λ) z‖ ≤ nR * ‖z‖)
    (hcard : T.card = Fintype.card g) (hs1 : nR / √(1 - η) / dist < 1)
    (v : EuclideanSpace 𝕜 n) :
    ‖toEuclideanLin (polarMat X * (polarMat X)ᴴ - specProj hA T) v‖ ≤
      nR / √(1 - η) / dist * ‖v‖ := by
  have hY : ∀ z, ‖toEuclideanLin ((1 - specProj hA T) * polarMat X) z‖ ≤
      nR / √(1 - η) / dist * ‖z‖ := fun z => by
    have h1 := sinTheta hA T X hdist hw hΛ hgap hR (toEuclideanLin (polarSqrtInv X) z)
    have h2 := mul_le_mul_of_nonneg_left (polarSqrtInv_le hη1 hη z)
      (div_nonneg hnR hdist.le)
    have e : nR / √(1 - η) / dist * ‖z‖ = nR / dist * ((√(1 - η))⁻¹ * ‖z‖) := by
      rw [div_right_comm, div_eq_mul_inv (nR / dist), mul_assoc]
    rw [e, polarMat_eq, ← Matrix.mul_assoc, toEuclideanLin_mul_apply]
    exact h1.trans h2
  have hs0 : 0 ≤ nR / √(1 - η) / dist :=
    div_nonneg (div_nonneg hnR (Real.sqrt_nonneg _)) hdist.le
  rw [← eigCols_mul_conjTranspose hA T] at hY ⊢
  exact proj_sub_le (eigCols hA T) (polarMat X) (eigCols_conjTranspose_mul hA T)
    (polarMat_conjTranspose_mul hη1 hη) (by rw [Fintype.card_coe, hcard]) hs0 hs1 hY v

end Projector

section Counts

variable {n p : Type*} [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p]

theorem cntLt_eq_sorted {A : Matrix n n 𝕜} (hA : A.IsHermitian) (t : ℝ) :
    cntLt hA t = (Finset.univ.filter fun j => hA.eigenvalues₀ j < t).card := by
  unfold cntLt
  exact Finset.card_equiv (Fintype.equivOfCardEq (Fintype.card_fin _)).symm
    (fun i => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      exact Iff.rfl)

theorem cntLe_eq_sorted {A : Matrix n n 𝕜} (hA : A.IsHermitian) (t : ℝ) :
    cntLe hA t = (Finset.univ.filter fun j => hA.eigenvalues₀ j ≤ t).card := by
  unfold cntLe
  exact Finset.card_equiv (Fintype.equivOfCardEq (Fintype.card_fin _)).symm
    (fun i => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      exact Iff.rfl)

/-- Counts of two matrices whose sorted eigenvalues differ by at most `ρ`. -/
theorem cntLt_shift {A : Matrix n n 𝕜} (hA : A.IsHermitian) {B : Matrix p p 𝕜}
    (hB : B.IsHermitian) (hcard : Fintype.card p = Fintype.card n) {ρ : ℝ}
    (h : ∀ j, |hA.eigenvalues₀ (Fin.cast hcard j) - hB.eigenvalues₀ j| ≤ ρ) (t : ℝ) :
    cntLt hA t ≤ cntLt hB (t + ρ) := by
  rw [cntLt_eq_sorted, cntLt_eq_sorted]
  refine Finset.card_le_card_of_injOn (Fin.cast hcard.symm) ?_
    (fun a _ b _ hab => Fin.cast_injective _ hab)
  intro j hj
  simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at hj ⊢
  have h1 := (abs_le.mp (h (Fin.cast hcard.symm j))).1
  simp only [Fin.cast_cast, Fin.cast_eq_self] at h1
  linarith

theorem cntLe_shift {A : Matrix n n 𝕜} (hA : A.IsHermitian) {B : Matrix p p 𝕜}
    (hB : B.IsHermitian) (hcard : Fintype.card p = Fintype.card n) {ρ : ℝ}
    (h : ∀ j, |hA.eigenvalues₀ (Fin.cast hcard j) - hB.eigenvalues₀ j| ≤ ρ) (t : ℝ) :
    cntLe hB t ≤ cntLe hA (t + ρ) := by
  rw [cntLe_eq_sorted, cntLe_eq_sorted]
  refine Finset.card_le_card_of_injOn (Fin.cast hcard) ?_
    (fun a _ b _ hab => Fin.cast_injective _ hab)
  intro j hj
  simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at hj ⊢
  have h1 := (abs_le.mp (h j)).2
  linarith

end Counts

section Sectors

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ι → Type*} [∀ s, Fintype (m s)]
  [∀ s, DecidableEq (m s)] {κ : ι → Type*} [∀ s, Fintype (κ s)]
  {n : Type*} [Fintype n] [DecidableEq n]

/-- **Theorem 8** with `ρ = D / √(1 - η)`, `D ≥ (Σ_s ‖H V_s - V_s H_s‖_F²)^{1/2}` and
`W = [V_1 ⋯ V_m]`, `‖Wᴴ W - 1‖ ≤ η < 1`. -/
theorem thm8_sharp {Hspec Hb : Matrix n n 𝕜} (hHs : Hspec.IsHermitian) (hHb : Hb.IsHermitian)
    (mb : ℝ) (hm : ∀ z : EuclideanSpace 𝕜 n, ‖toEuclideanLin (Hb - Hspec) z‖ ≤ mb * ‖z‖)
    (V : ∀ s, Matrix n (m s) 𝕜) (hcard : Fintype.card (Σ s, m s) = Fintype.card n) {η : ℝ}
    (hη1 : η < 1)
    (hη : ∀ z, ‖toEuclideanLin ((blockColumns V)ᴴ * blockColumns V) z - z‖ ≤ η * ‖z‖)
    (H : ∀ s, Matrix (m s) (m s) 𝕜) (hH : ∀ s, (H s).IsHermitian) {D : ℝ}
    (hD : √(∑ s, frob (Hb * V s - V s * H s)) ≤ D)
    (c : ∀ s, κ s → ℝ) (r : ℝ) (φ : ∀ s, κ s → m s) (hφ : ∀ s, Function.Injective (φ s))
    (hrad : ∀ s l, |(hH s).eigenvalues (φ s l) - c s l| ≤ r) (Ecut : ℝ) (β : ι → ℝ)
    (βmax : ℝ) (hβ : ∀ s, β s ≤ βmax)
    (hν : ∀ s, cntLt (hH s) (Ecut - β s) ≤ Fintype.card (κ s))
    (hcut : ∀ s l, c s l + r < Ecut - βmax) :
    cntLt hHs (Ecut - βmax - (D / √(1 - η) + mb)) ≤ Fintype.card (Σ s, κ s) ∧
    (∀ x, (Finset.univ.filter fun q : (Σ s, κ s) => c q.1 q.2 ≤ x).card ≤
      cntLe hHs (x + r + (D / √(1 - η) + mb))) ∧
    (∀ x, x - r ≤ Ecut - βmax →
      cntLt hHs (x - r - (D / √(1 - η) + mb)) ≤
        (Finset.univ.filter fun q : (Σ s, κ s) => c q.1 q.2 < x).card) := by
  obtain ⟨hB1, hB2, hB3⟩ := thm8_blocks H hH c r φ hφ hrad Ecut β βmax hβ hν hcut
  have hD0 : 0 ≤ D := (Real.sqrt_nonneg _).trans hD
  have hR : ∀ z, ‖toEuclideanLin (Hb * blockColumns V - blockColumns V * blockDiagonal' H) z‖ ≤
      D * ‖z‖ := fun z => by
    refine (norm_toEuclideanLin_le_frob _ z).trans ?_
    rw [frob_blockColumns]
    exact mul_le_mul_of_nonneg_right hD (norm_nonneg _)
  have hsp := Enclosure.spectrum_sharp hHb (isHermitian_blockDiagonal' H hH) hη1 hD0 hcard hη hR
  have hmq := abs_qf_le_of_toEuclideanLin _ mb hm
  have hmq' : ∀ x, |qf (Hspec - Hb) x| ≤ mb * nsq x := fun x => by
    rw [abs_qf_sub_comm]
    exact hmq x
  set ρ := D / √(1 - η) with hρ
  refine ⟨?_, fun x => ?_, fun x hx => ?_⟩
  · have h1 := weyl_cntLt hHs hHb mb hmq' (Ecut - βmax - (ρ + mb))
    have h2 := cntLt_shift hHb _ hcard hsp (Ecut - βmax - (ρ + mb) + mb)
    rw [show Ecut - βmax - (ρ + mb) + mb + ρ = Ecut - βmax by ring, hB1] at h2
    exact h1.trans h2
  · have h1 := cntLe_shift hHb _ hcard hsp (x + r)
    have h2 := weyl_cntLe hHb hHs mb hmq (x + r + ρ)
    rw [show x + r + ρ + mb = x + r + (ρ + mb) by ring] at h2
    exact (hB2 x).trans (h1.trans h2)
  · have h1 := weyl_cntLt hHs hHb mb hmq' (x - r - (ρ + mb))
    have h2 := cntLt_shift hHb _ hcard hsp (x - r - (ρ + mb) + mb)
    rw [show x - r - (ρ + mb) + mb + ρ = x - r by ring] at h2
    exact h1.trans (h2.trans (hB3 x hx))

end Sectors

end CertifyMathlib.Counting
