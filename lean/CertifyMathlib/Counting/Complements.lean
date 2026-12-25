import Mathlib.Topology.Order.IntermediateValue
import CertifyMathlib.Counting.Labels
import CertifyMathlib.Enclosure.Residual
import CertifyMathlib.Enclosure.FloatModel
import CertifyMathlib.NonHermitian.BauerFike

/-!
# Parts of E-02, E-04 and E-07

* `c12_prop2_a`: E-07, Proposition 2 (a): from `‖[A, S] Q‖ ≤ c` every eigenvalue of the
  compression `Qᴴ S Q` to a cluster has an eigenvalue of `S` within `c / sep`; `c12_label` is the
  combined bound `D = (2 s + 2 s² + η) ‖S‖ + c / sep`.
* `e07_lemma5_entry`, `e07_lemma5_fidelity`: E-07, Lemma 5, the entries of the computed commutator
  (a) and the squared norm of the overlap matrix (c).
* `eigAsc_continuous`, `e04_crossing`: E-04, crossings: two eigenvalue branches of affine
  families in opposite order at the ends of an interval are equal inside it.
* `e02_lemma1`, `e02_lemma1_left`: E-02, Lemma 1 with the exact norm of the backward error, for a
  right and for a left residual; `e02_lemma3`: Lemma 3 with the formula for the inverse;
  `e02_thm4a`: Theorem 4 (a), the characteristic polynomials agree.
-/

namespace CertifyMathlib.Counting

open Matrix

variable {𝕜 : Type*} [RCLike 𝕜] {n : Type*} [Fintype n] [DecidableEq n]

section Labels

variable {A S : Matrix n n 𝕜} (hA : A.IsHermitian) (hS : S.IsHermitian) (T : Finset n)

/-- `A Q = Q Λ` for `Q` the eigenvectors with index in `T`, `Λ = diag(λ)`. -/
theorem mul_eigCols : A * eigCols hA T = eigCols hA T * dg fun k : T => hA.eigenvalues k := by
  ext i k
  have h := congrFun (hA.mulVec_eigenvectorBasis k.1) i
  simp only [eigCols, dg, mul_diagonal]
  simpa [Matrix.mul_apply, mulVec, dotProduct, eigCols, mul_comm, RCLike.real_smul_eq_coe_mul]
    using h

/-- Proposition 2 (a) for an orthonormal basis `Q` of the range of the projector on `T` with
`A Q = Q diag(d)`. -/
theorem c12_core {g : Type*} [Fintype g] [DecidableEq g] {Q : Matrix n g 𝕜} (hQ : Qᴴ * Q = 1)
    (hP : Q * Qᴴ = specProj hA T) {d : g → ℝ} (hAQ : A * Q = Q * dg d) {c c₀ w sep : ℝ}
    (hsep : 0 < sep) (hw : 0 ≤ w) (hin : ∀ k, |d k - c₀| ≤ w)
    (hout : ∀ i, i ∉ T → w + sep ≤ |hA.eigenvalues i - c₀|)
    (hcomm : ∀ v, ‖toEuclideanLin (A * S - S * A) v‖ ≤ c * ‖v‖) {m : ℝ}
    {y : EuclideanSpace 𝕜 g} (hy : y ≠ 0)
    (hm : toEuclideanLin (Qᴴ * S * Q) y = (m : 𝕜) • y) :
    ∃ i, |hS.eigenvalues i - m| ≤ c / sep := by
  have hΛ : ∀ z, ‖toEuclideanLin (dg d - (c₀ : 𝕜) • (1 : Matrix g g 𝕜)) z‖ ≤ w * ‖z‖ := by
    intro z
    rw [← dg_const, ← dg_sub]
    exact norm_dg_le _ hw hin z
  have hres : ∀ z, ‖toEuclideanLin (A * (S * Q) - S * Q * dg d) z‖ ≤ c * ‖z‖ := by
    intro z
    have e : A * (S * Q) - S * Q * dg d = (A * S - S * A) * Q := by
      rw [Matrix.mul_assoc S, ← hAQ, Matrix.sub_mul]
      simp only [Matrix.mul_assoc]
    rw [e, toEuclideanLin_mul_apply, ← norm_apply_of_isometry Q hQ z]
    exact hcomm _
  have h1 := sinTheta hA T (S * Q) hsep hw hΛ hout hres y
  have hφn : ‖toEuclideanLin Q y‖ = ‖y‖ := norm_apply_of_isometry Q hQ y
  have hφ0 : toEuclideanLin Q y ≠ 0 := by
    rw [← norm_ne_zero_iff, hφn]
    exact norm_ne_zero_iff.mpr hy
  have h2 : toEuclideanLin S (toEuclideanLin Q y) - (m : 𝕜) • toEuclideanLin Q y =
      toEuclideanLin ((1 - specProj hA T) * (S * Q)) y := by
    have h3 : toEuclideanLin (specProj hA T * (S * Q)) y = (m : 𝕜) • toEuclideanLin Q y := by
      have e : specProj hA T * (S * Q) = Q * (Qᴴ * S * Q) := by
        rw [← hP]
        simp only [Matrix.mul_assoc]
      rw [e, toEuclideanLin_mul_apply, hm, map_smul]
    rw [Matrix.sub_mul, Matrix.one_mul, map_sub, LinearMap.sub_apply, h3, toEuclideanLin_mul_apply]
  obtain ⟨i, hi⟩ := Enclosure.residual_enclosure hS m hφ0
  refine ⟨i, hi.trans ?_⟩
  rw [div_le_iff₀ (norm_pos_iff.mpr hφ0), h2, hφn]
  exact h1

/-- **E-07, Proposition 2 (a)** (C-12). The cluster `T` lies within `w` of `c₀`, every other
eigenvalue of `A` at distance at least `w + sep` from `c₀`, and `‖(A S - S A) v‖ ≤ c ‖v‖`. Every
eigenvalue `m` of `Qᴴ S Q` has an eigenvalue of `S` within `c / sep`. -/
theorem c12_prop2_a {c c₀ w sep : ℝ} (hsep : 0 < sep) (hw : 0 ≤ w)
    (hin : ∀ i ∈ T, |hA.eigenvalues i - c₀| ≤ w)
    (hout : ∀ i, i ∉ T → w + sep ≤ |hA.eigenvalues i - c₀|)
    (hcomm : ∀ v, ‖toEuclideanLin (A * S - S * A) v‖ ≤ c * ‖v‖) {m : ℝ}
    {y : EuclideanSpace 𝕜 T} (hy : y ≠ 0)
    (hm : toEuclideanLin ((eigCols hA T)ᴴ * S * eigCols hA T) y = (m : 𝕜) • y) :
    ∃ i, |hS.eigenvalues i - m| ≤ c / sep :=
  c12_core hA hS T (eigCols_conjTranspose_mul hA T) (eigCols_mul_conjTranspose hA T)
    (mul_eigCols hA T) hsep hw (fun k => hin k.1 k.2) hout hcomm hy hm

/-- The combined label bound of C-12. -/
theorem c12_label {mhat m q c sep s η nS : ℝ} (h1 : |mhat - m| ≤ (2 * s + 2 * s ^ 2 + η) * nS)
    (h2 : |q - m| ≤ c / sep) : |mhat - q| ≤ (2 * s + 2 * s ^ 2 + η) * nS + c / sep := by
  have : mhat - q = (mhat - m) - (q - m) := by ring
  rw [this]
  exact (abs_sub _ _).trans (add_le_add h1 h2)

end Labels

/-- **E-07, Lemma 5 (a)**, one entry: `p`, `q` are computed inner products with errors at most
`γ_a P` and `γ_b Q'`, `|x| ≤ P`, `|y| ≤ Q'`; the rounded difference is within
`γ_{a+1} P + γ_{b+1} Q'` of `x - y`. -/
theorem e07_lemma5_entry (R : Enclosure.FP.Rounding ℝ) (h0 : R.eta = 0) {a b : ℕ}
    (ha : ((a + 1 : ℕ) : ℝ) * R.u < 1) (hb : ((b + 1 : ℕ) : ℝ) * R.u < 1) {x y p q P Q' : ℝ}
    (hP : |x| ≤ P) (hQ : |y| ≤ Q') (hp : |p - x| ≤ Enclosure.FP.gam R.u a * P)
    (hq : |q - y| ≤ Enclosure.FP.gam R.u b * Q') :
    |R.rnd (p - q) - (x - y)| ≤
      Enclosure.FP.gam R.u (a + 1) * P + Enclosure.FP.gam R.u (b + 1) * Q' := by
  have hP0 : 0 ≤ P := (abs_nonneg _).trans hP
  have hQ0 : 0 ≤ Q' := (abs_nonneg _).trans hQ
  have ga := mul_le_mul_of_nonneg_right (Enclosure.FP.gam_succ R.u_nonneg ha) hP0
  have gb := mul_le_mul_of_nonneg_right (Enclosure.FP.gam_succ R.u_nonneg hb) hQ0
  have h1 := R.err (p - q)
  rw [h0, add_zero, Real.norm_eq_abs, Real.norm_eq_abs] at h1
  have h2 : |p - q| ≤ (1 + Enclosure.FP.gam R.u a) * P + (1 + Enclosure.FP.gam R.u b) * Q' := by
    have e : p - q = (p - x) + x - ((q - y) + y) := by ring
    rw [e]
    refine (abs_sub _ _).trans ?_
    have := abs_add_le (p - x) x
    have := abs_add_le (q - y) y
    linarith
  have h3 := mul_le_mul_of_nonneg_left h2 R.u_nonneg
  have e : R.rnd (p - q) - (x - y) = (R.rnd (p - q) - (p - q)) + ((p - x) - (q - y)) := by ring
  rw [e]
  have h4 := abs_add_le (R.rnd (p - q) - (p - q)) ((p - x) - (q - y))
  have h5 := abs_sub (p - x) (q - y)
  linarith

/-- **E-07, Lemma 5 (c)**: `|‖Ĉ‖² - ‖C‖²| ≤ (2 ‖Ĉ‖ + e) e` when `‖Ĉ - C‖ ≤ e`. -/
theorem e07_lemma5_fidelity {V : Type*} [SeminormedAddCommGroup V] {Ch C : V} {e : ℝ}
    (h : ‖Ch - C‖ ≤ e) : |‖Ch‖ ^ 2 - ‖C‖ ^ 2| ≤ (2 * ‖Ch‖ + e) * e := by
  have h1 := (abs_norm_sub_norm_le Ch C).trans h
  have h2 : ‖C‖ ≤ ‖Ch‖ + e := by linarith [(abs_le.mp h1).1]
  have e1 : ‖Ch‖ ^ 2 - ‖C‖ ^ 2 = (‖Ch‖ + ‖C‖) * (‖Ch‖ - ‖C‖) := by ring
  rw [e1, abs_mul, abs_of_nonneg (add_nonneg (norm_nonneg _) (norm_nonneg _))]
  have he : 0 ≤ e := (norm_nonneg _).trans h
  exact mul_le_mul (by linarith) h1 (abs_nonneg _)
    (add_nonneg (mul_nonneg zero_le_two (norm_nonneg _)) he)

section Crossing

/-- An eigenvalue branch of an affine family is continuous. -/
theorem eigAsc_continuous {H₀ H₁ : Matrix n n 𝕜} {B c₀ : ℝ}
    (hF : ∀ c : ℝ, (H₀ + ((c - c₀ : ℝ) : 𝕜) • H₁).IsHermitian)
    (hB : ∀ x, |qf H₁ x| ≤ B * nsq x) (j : Fin (Fintype.card n)) :
    Continuous fun c => eigAsc (hF c) j := by
  have hlip : ∀ c c', |eigAsc (hF c) j - eigAsc (hF c') j| ≤ B * |c - c'| := by
    intro c c'
    refine weyl_affine_sorted (hF c') (hF c) (c - c') B ?_ hB j
    rw [add_assoc, ← add_smul, ← RCLike.ofReal_add]
    congr 3
    ring
  have hB' : ∀ c c', |eigAsc (hF c) j - eigAsc (hF c') j| ≤ |B| * |c - c'| := fun c c' =>
    (hlip c c').trans (mul_le_mul_of_nonneg_right (le_abs_self B) (abs_nonneg _))
  exact (LipschitzWith.of_dist_le_mul (K := ⟨|B|, abs_nonneg B⟩) fun c c' => by
    rw [Real.dist_eq, Real.dist_eq]
    exact hB' c c').continuous

/-- **E-04, crossings**: branches `a` and `b` of two affine families with `λ_a < λ_b` at one end of
`[c₁, c₂]` and `λ_a > λ_b` at the other are equal at some `c` in between. -/
theorem e04_crossing {n' : Type*} [Fintype n'] [DecidableEq n'] {H₀ H₁ : Matrix n n 𝕜}
    {G₀ G₁ : Matrix n' n' 𝕜} {B B' c₀ c₀' : ℝ}
    (hF : ∀ c : ℝ, (H₀ + ((c - c₀ : ℝ) : 𝕜) • H₁).IsHermitian)
    (hG : ∀ c : ℝ, (G₀ + ((c - c₀' : ℝ) : 𝕜) • G₁).IsHermitian)
    (hB : ∀ x, |qf H₁ x| ≤ B * nsq x) (hB' : ∀ x, |qf G₁ x| ≤ B' * nsq x)
    (a : Fin (Fintype.card n)) (b : Fin (Fintype.card n')) {c₁ c₂ : ℝ} (h12 : c₁ ≤ c₂)
    (h1 : eigAsc (hF c₁) a < eigAsc (hG c₁) b) (h2 : eigAsc (hG c₂) b < eigAsc (hF c₂) a) :
    ∃ c, c₁ < c ∧ c < c₂ ∧ eigAsc (hF c) a = eigAsc (hG c) b := by
  have hc : Continuous fun c => eigAsc (hF c) a - eigAsc (hG c) b :=
    (eigAsc_continuous hF hB a).sub (eigAsc_continuous hG hB' b)
  obtain ⟨c, hc1, hc2⟩ := intermediate_value_Icc h12 hc.continuousOn
    (show (0 : ℝ) ∈ Set.Icc _ _ from ⟨by linarith, by linarith⟩)
  have he : eigAsc (hF c) a = eigAsc (hG c) b := by simpa [sub_eq_zero] using hc2
  refine ⟨c, lt_of_le_of_ne hc1.1 ?_, lt_of_le_of_ne hc1.2 ?_, he⟩
  · rintro rfl
    exact h1.ne he
  · rintro rfl
    exact h2.ne' he

end Crossing

section NonHermitian

/-- **E-02, Lemma 1**: `E = -r xᴴ / (xᴴ x)`, `r = A x - μ x`, satisfies `(A + E) x = μ x`, and its
norm is `‖r‖ / ‖x‖`: the bound holds for every vector and is attained at `x`. -/
theorem e02_lemma1 {V : Type*} [NormedAddCommGroup V] [InnerProductSpace 𝕜 V] (T : V →ₗ[𝕜] V)
    (mu : 𝕜) {x : V} (hx : x ≠ 0) :
    ∃ K : V →ₗ[𝕜] V, T x + K x = mu • x ∧ (∀ v, ‖K v‖ ≤ ‖T x - mu • x‖ / ‖x‖ * ‖v‖) ∧
      ‖K x‖ = ‖T x - mu • x‖ / ‖x‖ * ‖x‖ := by
  obtain ⟨K, h1, h2⟩ := NonHermitian.backward_error T mu hx
  refine ⟨K, h1, h2, ?_⟩
  have h3 : K x = -(T x - mu • x) := by
    rw [← h1]
    abel
  rw [h3, norm_neg, div_mul_cancel₀ _ (norm_ne_zero_iff.mpr hx)]

/-- **E-02, Lemma 1, left residual**: for `y ≠ 0` a matrix `F` with `yᴴ (A + F) = μ yᴴ` and
`‖Fᴴ v‖ ≤ ‖Aᴴ y - μ̄ y‖ / ‖y‖ ‖v‖` for every `v`. -/
theorem e02_lemma1_left (A : Matrix n n 𝕜) (mu : 𝕜) {y : EuclideanSpace 𝕜 n} (hy : y ≠ 0) :
    ∃ F : Matrix n n 𝕜, toEuclideanLin (A + F)ᴴ y = star mu • y ∧
      ∀ v, ‖toEuclideanLin Fᴴ v‖ ≤ ‖toEuclideanLin Aᴴ y - star mu • y‖ / ‖y‖ * ‖v‖ := by
  obtain ⟨K, h1, h2, _⟩ := e02_lemma1 (toEuclideanLin Aᴴ) (star mu) hy
  refine ⟨(toEuclideanLin.symm K)ᴴ, ?_, ?_⟩
  · rw [conjTranspose_add, conjTranspose_conjTranspose, map_add, LinearMap.add_apply,
      LinearEquiv.apply_symm_apply]
    exact h1
  · intro v
    rw [conjTranspose_conjTranspose, LinearEquiv.apply_symm_apply]
    exact h2 v

/-- **E-02, Lemma 3**: `‖(I - W V) z‖ ≤ θ ‖z‖` with `θ < 1` makes `V`, `W` and `W V` invertible, and
`V⁻¹ = (W V)⁻¹ W`. -/
theorem e02_lemma3 (V W : Matrix n n 𝕜) {θ : ℝ} (hθ : θ < 1)
    (h : ∀ z, ‖toEuclideanLin (1 - W * V) z‖ ≤ θ * ‖z‖) :
    IsUnit V ∧ IsUnit W ∧ V⁻¹ = (W * V)⁻¹ * W := by
  have hinj : ∀ z : n → 𝕜, (W * V) *ᵥ z = 0 → z = 0 := by
    intro z hz
    have h1 := h (WithLp.toLp 2 z)
    have h2 : toEuclideanLin (1 - W * V) (WithLp.toLp 2 z) = WithLp.toLp 2 z := by
      rw [map_sub, LinearMap.sub_apply]
      have : toEuclideanLin (W * V) (WithLp.toLp 2 z) = 0 := by
        rw [toLpLin_apply]
        simp [hz]
      rw [this, sub_zero]
      simp
    rw [h2] at h1
    have h3 : ‖(WithLp.toLp 2 z : EuclideanSpace 𝕜 n)‖ = 0 := by
      nlinarith [norm_nonneg (WithLp.toLp 2 z : EuclideanSpace 𝕜 n)]
    have h4 := norm_eq_zero.mp h3
    simpa using h4
  have hu : IsUnit (W * V) := by
    rw [← Matrix.mulVec_injective_iff_isUnit]
    intro a b hab
    have := hinj (a - b) (by rw [mulVec_sub]; exact sub_eq_zero.mpr hab)
    exact sub_eq_zero.mp this
  have hd : IsUnit (W * V).det := (Matrix.isUnit_iff_isUnit_det _).mp hu
  have hd2 := hd
  rw [det_mul] at hd2
  have hW : IsUnit W.det := isUnit_of_mul_isUnit_left hd2
  have hV : IsUnit V.det := isUnit_of_mul_isUnit_right hd2
  refine ⟨(Matrix.isUnit_iff_isUnit_det _).mpr hV, (Matrix.isUnit_iff_isUnit_det _).mpr hW, ?_⟩
  exact Matrix.inv_eq_left_inv (by rw [Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hd])

/-- **E-02, Theorem 4 (a)**: `A V = V D + R` with `V` invertible gives `A` and `D + V⁻¹ R` the same
characteristic polynomial. -/
theorem e02_thm4a (A V D R : Matrix n n 𝕜) (hV : IsUnit V.det) (h : A * V = V * D + R) :
    A.charpoly = (D + V⁻¹ * R).charpoly := by
  have h1 : A = V * (D + V⁻¹ * R) * V⁻¹ := by
    have h2 : V * (D + V⁻¹ * R) = A * V := by
      rw [h, Matrix.mul_add, ← Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hV, Matrix.one_mul]
    rw [h2, Matrix.mul_assoc, Matrix.mul_nonsing_inv _ hV, Matrix.mul_one]
  conv_lhs => rw [h1]
  rw [Matrix.charpoly_mul_comm, ← Matrix.mul_assoc, Matrix.nonsing_inv_mul _ hV, Matrix.one_mul]

end NonHermitian

end CertifyMathlib.Counting
