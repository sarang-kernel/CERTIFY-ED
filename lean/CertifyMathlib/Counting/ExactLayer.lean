import CertifyMathlib.Counting.Sorted
import CertifyMathlib.Counting.DavisKahan
import CertifyMathlib.Enclosure.Residual

/-!
# The exact layer: Lemmas 10 to 12 and Proposition 13

Source: `docs/proofs/exact_layer.md`. The exact re-check works with the scaled matrix
`K = D⁻¹ H D`, `D = diag(√w)`, whose entries are rational.

* `scaled_raise`, `scaled_lower`, `scaled_create`, `scaled_annihilate`: Lemma 10, the rational
  entries of `S⁺`, `S⁻`, `b†` and `b` in the scaled basis; `scaled_hermitian_iff`: the criterion
  `w_r K_rc = conj(w_c K_cr)`.
* `exact_radius`: the weighted residual bound for `K`.
* `lemma11`: an `L Δ Lᴴ` factorization of a permuted `c D (H - g) D` with row-sum error `β` counts
  the eigenvalues of `H` below `g ± β / c`.
* `lemma12_congr`: the sector matrix `Vᴴ D² K V` is `N (Qᴴ H Q) N` with `Q N = D V`, so that
  `lemma11` applies to the block `Qᴴ H Q`.
* `prop13_a`, `prop13_b`, `prop13_c`, `prop13_d`: Proposition 13.
-/

namespace CertifyMathlib.Counting

open Matrix

section Letters

/-- `S⁺` between `k` and `k + 1`: `√((k+1)(2S-k)) √w_k = (k+1) √w_{k+1}`, `w_k = C(2S, k)`. -/
theorem scaled_raise (N k : ℕ) (hk : k ≤ N) :
    √(((k : ℝ) + 1) * ((N : ℝ) - k)) * √(N.choose k) = (k + 1) * √(N.choose (k + 1)) := by
  have h : ((N.choose (k + 1) : ℕ) : ℝ) * (k + 1) = N.choose k * ((N : ℝ) - k) := by
    have := Nat.choose_succ_right_eq N k
    have h2 : ((N - k : ℕ) : ℝ) = (N : ℝ) - k := Nat.cast_sub hk
    rw [← h2]
    exact_mod_cast this
  have h0 : (0 : ℝ) ≤ (N : ℝ) - k := sub_nonneg.mpr (Nat.cast_le.mpr hk)
  rw [← Real.sqrt_mul (by positivity)]
  have e : ((k : ℝ) + 1) * √(N.choose (k + 1)) = √((k + 1) ^ 2 * N.choose (k + 1)) := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]
  rw [e]
  congr 1
  linear_combination (-((k : ℝ) + 1)) * h

/-- `S⁻` between `k + 1` and `k`: `√((k+1)(2S-k)) √w_{k+1} = (2S-k) √w_k`. -/
theorem scaled_lower (N k : ℕ) (hk : k ≤ N) :
    √(((k : ℝ) + 1) * ((N : ℝ) - k)) * √(N.choose (k + 1)) = ((N : ℝ) - k) * √(N.choose k) := by
  have h : ((N.choose (k + 1) : ℕ) : ℝ) * (k + 1) = N.choose k * ((N : ℝ) - k) := by
    have := Nat.choose_succ_right_eq N k
    have h2 : ((N - k : ℕ) : ℝ) = (N : ℝ) - k := Nat.cast_sub hk
    rw [← h2]
    exact_mod_cast this
  have h0 : (0 : ℝ) ≤ (N : ℝ) - k := sub_nonneg.mpr (Nat.cast_le.mpr hk)
  rw [← Real.sqrt_mul (by positivity)]
  have e : ((N : ℝ) - k) * √(N.choose k) = √(((N : ℝ) - k) ^ 2 * N.choose k) := by
    rw [Real.sqrt_mul (by positivity), Real.sqrt_sq h0]
  rw [e]
  congr 1
  linear_combination ((N : ℝ) - k) * h

/-- `b†` between `k` and `k + 1`: `√(k+1) √(k!) = √((k+1)!)`. -/
theorem scaled_create (k : ℕ) : √((k : ℝ) + 1) * √(k.factorial) = 1 * √((k + 1).factorial) := by
  rw [← Real.sqrt_mul (by positivity), one_mul, Nat.factorial_succ]
  push_cast
  rfl

/-- `b` between `k + 1` and `k`: `√(k+1) √((k+1)!) = (k+1) √(k!)`. -/
theorem scaled_annihilate (k : ℕ) :
    √((k : ℝ) + 1) * √((k + 1).factorial) = (k + 1) * √(k.factorial) := by
  rw [Nat.factorial_succ]
  push_cast
  rw [Real.sqrt_mul (by positivity), ← mul_assoc, Real.mul_self_sqrt (by positivity)]

end Letters

variable {𝕜 : Type*} [RCLike 𝕜] {n : Type*} [Fintype n] [DecidableEq n]

section Scaled

variable {r : n → ℝ} (hr : ∀ i, 0 < r i)
include hr

theorem dg_mul_inv : (dg r * dg (fun i => (r i)⁻¹) : Matrix n n 𝕜) = 1 := by
  rw [dg_mul_dg]
  simp [dg, fun i => mul_inv_cancel₀ (hr i).ne']

theorem dg_inv_mul : (dg (fun i => (r i)⁻¹) * dg r : Matrix n n 𝕜) = 1 := by
  rw [dg_mul_dg]
  simp [dg, fun i => inv_mul_cancel₀ (hr i).ne']

/-- **Lemma 10, criterion**: `D K D⁻¹` is Hermitian if and only if `w_i K_ij = conj(w_j K_ji)`,
`w = r²`. -/
theorem scaled_hermitian_iff (K : Matrix n n 𝕜) :
    (dg r * K * dg (fun i => (r i)⁻¹) : Matrix n n 𝕜).IsHermitian ↔
      ∀ i j, ((r i ^ 2 : ℝ) : 𝕜) * K i j = star (((r j ^ 2 : ℝ) : 𝕜) * K j i) := by
  have e : ∀ i j, (dg r * K * dg (fun i => (r i)⁻¹) : Matrix n n 𝕜) i j =
      (r i : 𝕜) * K i j * (((r j)⁻¹ : ℝ) : 𝕜) := by
    intro i j
    simp [dg, mul_diagonal, diagonal_mul]
  have hc : ∀ i, (r i : 𝕜) ≠ 0 := fun i => RCLike.ofReal_ne_zero.mpr (hr i).ne'
  rw [Matrix.IsHermitian.ext_iff]
  constructor
  · intro h i j
    have h1 := h i j
    rw [e, e] at h1
    simp only [star_mul', RCLike.star_def, map_inv₀, map_pow,
      RCLike.conj_ofReal] at h1 ⊢
    have h2 := hc i
    have h3 := hc j
    field_simp at h1
    linear_combination -h1
  · intro h i j
    have h1 := h i j
    rw [e, e]
    simp only [star_mul', RCLike.star_def, map_inv₀, map_pow,
      RCLike.conj_ofReal] at h1 ⊢
    have h2 := hc i
    have h3 := hc j
    field_simp
    linear_combination -h1

/-- **Radii**: `ρ² ∑ w |y|² ≥ ∑ w |K y - λ y|²` with `y ≠ 0` puts an eigenvalue of `H = D K D⁻¹`
in `[λ - ρ, λ + ρ]`. -/
theorem exact_radius {H K : Matrix n n 𝕜} (hH : H.IsHermitian) (hK : H * dg r = dg r * K)
    (lam ρ : ℝ) (hρ : 0 ≤ ρ) (y : n → 𝕜) (hy : y ≠ 0)
    (h : ∑ i, r i ^ 2 * ‖(K *ᵥ y) i - (lam : 𝕜) * y i‖ ^ 2 ≤
      ρ ^ 2 * ∑ i, r i ^ 2 * ‖y i‖ ^ 2) : ∃ i, |hH.eigenvalues i - lam| ≤ ρ := by
  set x : EuclideanSpace 𝕜 n := WithLp.toLp 2 (dg r *ᵥ y) with hxdef
  have hxi : ∀ i, x i = (r i : 𝕜) * y i := fun i => by simp [hxdef, dg, mulVec_diagonal]
  have hx : x ≠ 0 := by
    obtain ⟨j, hj⟩ := Function.ne_iff.mp hy
    intro h0
    have h1 : x j = 0 := by rw [h0]; rfl
    rw [hxi] at h1
    rcases mul_eq_zero.mp h1 with h2 | h2
    · exact (hr j).ne' (RCLike.ofReal_eq_zero.mp h2)
    · exact hj h2
  have hres : ∀ i, (toEuclideanLin H x - (lam : 𝕜) • x) i =
      (r i : 𝕜) * ((K *ᵥ y) i - (lam : 𝕜) * y i) := by
    intro i
    have h1 : (toEuclideanLin H x) i = (r i : 𝕜) * (K *ᵥ y) i := by
      have : (toEuclideanLin H x) i = (H *ᵥ (dg r *ᵥ y)) i := by simp [hxdef, toLpLin_apply]
      rw [this, mulVec_mulVec, hK, ← mulVec_mulVec]
      simp [dg, mulVec_diagonal]
    rw [PiLp.sub_apply, PiLp.smul_apply, h1, hxi, smul_eq_mul]
    ring
  obtain ⟨i, hi⟩ := Enclosure.residual_enclosure hH lam hx
  refine ⟨i, hi.trans ?_⟩
  rw [div_le_iff₀ (norm_pos_iff.mpr hx)]
  refine le_of_sq_le_sq ?_ (mul_nonneg hρ (norm_nonneg _))
  rw [mul_pow, EuclideanSpace.norm_sq_eq, EuclideanSpace.norm_sq_eq]
  simp only [hres, hxi, norm_mul, mul_pow, RCLike.norm_ofReal, sq_abs]
  exact h

end Scaled

/-- **Lemma 11**: `L Δ Lᴴ = P (c D (H - g) D) Pᴴ + E` with `D = diag(r)`, `r ≥ 1`, `c > 0`, `P`
unitary, `L` invertible and `|xᴴ E x| ≤ β ‖x‖²`. The number `ν` of negative eigenvalues of `Δ`
satisfies `N(g - β/c) ≤ ν ≤ N(g + β/c)`. -/
theorem lemma11 {H : Matrix n n 𝕜} (hH : H.IsHermitian) {r : n → ℝ} (hr : ∀ i, 1 ≤ r i)
    {c β g : ℝ} (hc : 0 < c) (hβ : 0 ≤ β) (P L K : Matrix n n 𝕜) (hP1 : Pᴴ * P = 1)
    (hP2 : P * Pᴴ = 1) (hK1 : Lᴴ * K = 1) (hK2 : K * Lᴴ = 1) {Δ : Matrix n n 𝕜}
    (hΔ : Δ.IsHermitian) (E : Matrix n n 𝕜)
    (hfac : L * Δ * Lᴴ =
      P * ((c : 𝕜) • (dg r * (H - (g : 𝕜) • (1 : Matrix n n 𝕜)) * dg r)) * Pᴴ + E)
    (hE : ∀ x, |qf E x| ≤ β * nsq x) :
    cntLt hH (g - β / c) ≤ cntLt hΔ 0 ∧ cntLt hΔ 0 ≤ cntLt hH (g + β / c) := by
  have hr0 : ∀ i, 0 < r i := fun i => zero_lt_one.trans_le (hr i)
  set s : ℝ := (√c)⁻¹ with hs
  have hsc : s * s * c = 1 := by
    rw [hs, ← mul_inv, Real.mul_self_sqrt hc.le, inv_mul_cancel₀ hc.ne']
  have hs0 : s ≠ 0 := by rw [hs]; exact inv_ne_zero (Real.sqrt_pos.mpr hc).ne'
  set Di : Matrix n n 𝕜 := dg fun i => (r i)⁻¹ with hDi
  have h1 : (dg r * Di : Matrix n n 𝕜) = 1 := dg_mul_inv hr0
  have h2 : (Di * dg r : Matrix n n 𝕜) = 1 := dg_inv_mul hr0
  have hDiH : Diᴴ = Di := by rw [hDi, dg, diagonal_conjTranspose]; congr 1; ext i; simp
  have hstar : ((s : 𝕜) • (Di * Pᴴ * L))ᴴ = (s : 𝕜) • (Lᴴ * P * Di) := by
    rw [conjTranspose_smul, conjTranspose_mul, conjTranspose_mul, conjTranspose_conjTranspose,
      hDiH, RCLike.star_def, RCLike.conj_ofReal, Matrix.mul_assoc]
  have hsi : (s : 𝕜) * ((s⁻¹ : ℝ) : 𝕜) = 1 := by
    rw [← RCLike.ofReal_mul, mul_inv_cancel₀ hs0, RCLike.ofReal_one]
  have hsc' : (s : 𝕜) * (s : 𝕜) * (c : 𝕜) = 1 := by exact_mod_cast congrArg (RCLike.ofReal (K := 𝕜)) hsc
  refine lemma4_hermitian hH g (β / c) ((s : 𝕜) • (Di * Pᴴ * L))
    (((s⁻¹ : ℝ) : 𝕜) • (dg r * Pᴴ * K)) ?_ ?_ hΔ
    (((s * s : ℝ) : 𝕜) • (Di * Pᴴ * E * P * Di)) ?_ ?_
  · rw [hstar, smul_mul_smul_comm, hsi, one_smul]
    calc Lᴴ * P * Di * (dg r * Pᴴ * K) = Lᴴ * P * (Di * dg r) * Pᴴ * K := by
          simp only [Matrix.mul_assoc]
      _ = Lᴴ * (P * Pᴴ) * K := by rw [h2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hP2, Matrix.mul_one, hK1]
  · rw [hstar, smul_mul_smul_comm, mul_comm, hsi, one_smul]
    calc dg r * Pᴴ * K * (Lᴴ * P * Di) = dg r * Pᴴ * (K * Lᴴ) * P * Di := by
          simp only [Matrix.mul_assoc]
      _ = dg r * (Pᴴ * P) * Di := by rw [hK2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
      _ = 1 := by rw [hP1, Matrix.mul_one, h1]
  · rw [hstar, Matrix.smul_mul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    have e1 : Di * Pᴴ * L * Δ * (Lᴴ * P * Di) = Di * Pᴴ * (L * Δ * Lᴴ) * P * Di := by
      simp only [Matrix.mul_assoc]
    rw [e1, hfac, Matrix.mul_add, Matrix.add_mul, Matrix.add_mul, smul_add, RCLike.ofReal_mul]
    congr 1
    set G := H - (g : 𝕜) • (1 : Matrix n n 𝕜)
    have e2 : Di * Pᴴ * (P * ((c : 𝕜) • (dg r * G * dg r)) * Pᴴ) * P * Di = (c : 𝕜) • G := by
      calc _ = (c : 𝕜) • (Di * (Pᴴ * P) * dg r * G * dg r * (Pᴴ * P) * Di) := by
            simp only [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_assoc]
        _ = (c : 𝕜) • ((Di * dg r) * G * (dg r * Di)) := by
            rw [hP1, Matrix.mul_one, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = _ := by rw [h1, h2, Matrix.one_mul, Matrix.mul_one]
    rw [e2, smul_smul, hsc', one_smul]
  · intro x
    have e3 : qf (Di * Pᴴ * E * P * Di) x = qf E ((P * Di) *ᵥ x) := by
      have := qf_congr (Di * Pᴴ) E x
      rw [conjTranspose_mul, conjTranspose_conjTranspose, hDiH] at this
      rw [← this]
      simp only [Matrix.mul_assoc]
    have hn : nsq ((P * Di) *ᵥ x) ≤ nsq x := by
      have hP : ∀ v : n → 𝕜, nsq (P *ᵥ v) = nsq v := by
        intro v
        have := norm_apply_of_isometry P hP1 (WithLp.toLp 2 v)
        have h3 := congrArg (· ^ 2) this
        simp only [EuclideanSpace.norm_sq_eq] at h3
        simpa [nsq, toLpLin_apply] using h3
      rw [← mulVec_mulVec, hP]
      refine Finset.sum_le_sum fun i _ => ?_
      have : (Di *ᵥ x) i = ((r i)⁻¹ : ℝ) * x i := by simp [hDi, dg, mulVec_diagonal]
      rw [this, norm_mul, mul_pow, RCLike.norm_ofReal, sq_abs]
      have h4 : ((r i)⁻¹) ^ 2 ≤ 1 :=
        pow_le_one₀ (inv_nonneg.mpr (hr0 i).le) (inv_le_one_of_one_le₀ (hr i))
      nlinarith [sq_nonneg ‖x i‖]
    rw [qf_smul, e3, abs_mul, abs_of_nonneg (mul_self_nonneg s)]
    have hss : s * s = 1 / c := by rw [eq_div_iff hc.ne', hsc]
    rw [hss]
    calc 1 / c * |qf E ((P * Di) *ᵥ x)| ≤ 1 / c * (β * nsq x) :=
          mul_le_mul_of_nonneg_left ((hE _).trans (mul_le_mul_of_nonneg_left hn hβ))
            (by positivity)
      _ = β / c * nsq x := by ring

/-- **Lemma 12, congruence**: with `K = D⁻¹ H D` and `Q N = D V`,
`Vᴴ D² K V = N (Qᴴ H Q) N`. -/
theorem lemma12_congr {g : Type*} [Fintype g] [DecidableEq g] {r : n → ℝ} {m : g → ℝ}
    {H K : Matrix n n 𝕜} (hK : H * dg r = dg r * K) (V Q : Matrix n g 𝕜)
    (hQ : Q * dg m = dg r * V) :
    Vᴴ * (dg r * dg r * K) * V = dg m * (Qᴴ * H * Q) * dg m := by
  have hd : (dg r : Matrix n n 𝕜)ᴴ = dg r := by
    rw [dg, diagonal_conjTranspose]; congr 1; ext i; simp
  have hd' : (dg m : Matrix g g 𝕜)ᴴ = dg m := by
    rw [dg, diagonal_conjTranspose]; congr 1; ext i; simp
  generalize (dg m : Matrix g g 𝕜) = M at *
  generalize (dg r : Matrix n n 𝕜) = D at *
  have h1 : M * Qᴴ = Vᴴ * D := by
    have := congrArg conjTranspose hQ
    rwa [conjTranspose_mul, conjTranspose_mul, hd, hd'] at this
  have h2 : M * (Qᴴ * H * Q) * M = M * Qᴴ * H * (Q * M) := by simp only [Matrix.mul_assoc]
  rw [h2, h1, hQ]
  have h3 : Vᴴ * D * H * (D * V) = Vᴴ * D * (H * D) * V := by simp only [Matrix.mul_assoc]
  rw [h3, hK]
  simp only [Matrix.mul_assoc]

section Prop13

variable {H : Matrix n n 𝕜} (hH : H.IsHermitian)

/-- **Proposition 13 (a)**: the intervals `[lo l, hi l]`, `l ∈ ι`, are pairwise disjoint, each
contains an eigenvalue, they lie above a gate `a` with `cₐ ≤ N(a)` and below a gate `b` with
`N(b) ≤ cₐ + #ι`. Then the interval `l` contains the eigenvalue of rank `cₐ + #{l' | lo l' ≤ lo l}`.
Without a lower gate take `cₐ = 0`. -/
theorem prop13_a {ι : Type*} [Fintype ι] (lo hi : ι → ℝ) (φ : ι → n)
    (hφ : ∀ l, lo l ≤ hH.eigenvalues (φ l) ∧ hH.eigenvalues (φ l) ≤ hi l)
    (hdisj : ∀ l l', l ≠ l' → hi l < lo l' ∨ hi l' < lo l) (a b : ℝ) (ca : ℕ)
    (hca : ca ≤ cntLe hH a) (ha : ∀ l, a < lo l) (hb : ∀ l, hi l < b)
    (hcb : cntLt hH b ≤ ca + Fintype.card ι) (l : ι) :
    ∃ hj : ca + (Finset.univ.filter fun l' => lo l' < lo l).card < Fintype.card n,
      lo l ≤ eigAsc hH ⟨_, hj⟩ ∧ eigAsc hH ⟨_, hj⟩ ≤ hi l := by
  classical
  have hle : ∀ l, lo l ≤ hi l := fun l => (hφ l).1.trans (hφ l).2
  have hinj : Function.Injective φ := by
    intro l l' h
    by_contra hne
    have h1 := hφ l
    have h2 := hφ l'
    rw [← h] at h2
    rcases hdisj l l' hne with h3 | h3 <;> linarith [h1.1, h1.2, h2.1, h2.2]
  -- eigenvalues at or below `a`, and those of the intervals in `S`, are different
  have hcount : ∀ (S : Finset ι) (T : Finset n), (∀ i, hH.eigenvalues i ≤ a → i ∈ T) →
      (∀ l ∈ S, φ l ∈ T) → ca + S.card ≤ T.card := by
    intro S T h1 h2
    have h3 : Disjoint (Finset.univ.filter fun i => hH.eigenvalues i ≤ a) (S.image φ) := by
      rw [Finset.disjoint_left]
      intro i hi hi2
      obtain ⟨l', _, rfl⟩ := Finset.mem_image.mp hi2
      have := (Finset.mem_filter.mp hi).2
      linarith [ha l', (hφ l').1]
    calc ca + S.card ≤ (Finset.univ.filter fun i => hH.eigenvalues i ≤ a).card +
          (S.image φ).card := by
          rw [Finset.card_image_of_injective _ hinj]
          exact Nat.add_le_add_right hca _
      _ = _ := (Finset.card_union_of_disjoint h3).symm
      _ ≤ T.card := Finset.card_le_card fun i hi => by
          rcases Finset.mem_union.mp hi with h | h
          · exact h1 i (Finset.mem_filter.mp h).2
          · obtain ⟨l', hl', rfl⟩ := Finset.mem_image.mp h
            exact h2 l' hl'
  apply eigAsc_mem_of_counts hH
  · -- the intervals up to `l`
    have h1 := hcount (insert l (Finset.univ.filter fun l' => lo l' < lo l))
      (Finset.univ.filter fun i => hH.eigenvalues i ≤ hi l)
      (fun i hi => Finset.mem_filter.mpr ⟨Finset.mem_univ _, by linarith [ha l, hle l]⟩)
      (fun l' hl' => Finset.mem_filter.mpr ⟨Finset.mem_univ _, by
        rcases Finset.mem_insert.mp hl' with rfl | h
        · exact (hφ _).2
        · have h2 := (Finset.mem_filter.mp h).2
          rcases hdisj l' l (fun h => by rw [h] at h2; exact lt_irrefl _ h2) with h3 | h3
          · linarith [(hφ l').2, hle l]
          · linarith [hle l]⟩)
    rw [Finset.card_insert_of_notMem (by simp)] at h1
    exact (by omega : _ ≤ _).trans h1
  · -- the intervals from `l` on have eigenvalues in `[lo l, b)`
    have h2 : cntLt hH (lo l) + (Finset.univ.filter fun l' => ¬ lo l' < lo l).card ≤
        cntLt hH b := by
      have h3 : Disjoint (Finset.univ.filter fun i => hH.eigenvalues i < lo l)
          ((Finset.univ.filter fun l' => ¬ lo l' < lo l).image φ) := by
        rw [Finset.disjoint_left]
        intro i hi hi2
        obtain ⟨l', hl', rfl⟩ := Finset.mem_image.mp hi2
        have h4 := (Finset.mem_filter.mp hi).2
        have h5 := (Finset.mem_filter.mp hl').2
        linarith [(hφ l').1, not_lt.mp h5]
      calc _ = (Finset.univ.filter fun i => hH.eigenvalues i < lo l).card +
            ((Finset.univ.filter fun l' => ¬ lo l' < lo l).image φ).card := by
            rw [Finset.card_image_of_injective _ hinj]; rfl
        _ = _ := (Finset.card_union_of_disjoint h3).symm
        _ ≤ _ := Finset.card_le_card fun i hi => by
            refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩
            rcases Finset.mem_union.mp hi with h | h
            · linarith [(Finset.mem_filter.mp h).2, hle l, hb l]
            · obtain ⟨l', _, rfl⟩ := Finset.mem_image.mp h
              linarith [(hφ l').2, hb l']
    have h4 := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset ι))
      (fun l' => lo l' < lo l)
    rw [Finset.card_univ] at h4
    omega

/-- **Proposition 13 (b)**: between two gates with counts `cₐ` and `c_b` lie the eigenvalues of
ranks `cₐ + 1, …, c_b`. -/
theorem prop13_b {a b δa δb : ℝ} {ca cb : ℕ} (ha : cntLt hH (a - δa) ≤ ca)
    (hb : cb ≤ cntLe hH (b + δb)) {j : ℕ} (h1 : ca ≤ j) (h2 : j < cb) :
    ∃ hj : j < Fintype.card n, a - δa ≤ eigAsc hH ⟨j, hj⟩ ∧ eigAsc hH ⟨j, hj⟩ ≤ b + δb :=
  eigAsc_mem_of_counts hH ((Nat.succ_le_of_lt h2).trans hb) (ha.trans h1)

/-- **Proposition 13 (c)**: the next eigenvalue lies above the last gate. -/
theorem prop13_c {g δ : ℝ} {k : ℕ} (h : cntLt hH (g - δ) ≤ k) (hk : k < Fintype.card n) :
    g - δ ≤ eigAsc hH ⟨k, hk⟩ :=
  (le_eigAsc_iff hH _ _).mpr h

/-- **Proposition 13 (d)**: if a separated gate counts more eigenvalues than intervals lie below
it and one interval lies above it, the `k` lowest eigenvalues cannot be assigned one to one to
the `k` intervals. -/
theorem prop13_d {k : ℕ} (hkn : k ≤ Fintype.card n) (lo hi : Fin k → ℝ) {g δ : ℝ} {ν : ℕ}
    (hν : ν ≤ cntLe hH (g + δ)) (hsep : ∀ l, hi l < g - δ ∨ g + δ < lo l) (hδ : 0 ≤ δ)
    (habove : ∃ l, g + δ < lo l) (hgt : (Finset.univ.filter fun l => hi l < g - δ).card < ν)
    (σ : Equiv.Perm (Fin k)) :
    ¬ ∀ l, lo l ≤ eigAsc hH (Fin.castLE hkn (σ l)) ∧ eigAsc hH (Fin.castLE hkn (σ l)) ≤ hi l := by
  intro hall
  set c := (Finset.univ.filter fun l => hi l < g - δ).card with hc
  have hck : c < k := by
    obtain ⟨l0, hl0⟩ := habove
    have : (Finset.univ.filter fun l => hi l < g - δ) ⊂ Finset.univ := by
      refine Finset.filter_ssubset.mpr ⟨l0, Finset.mem_univ _, fun h => ?_⟩
      linarith [(hall l0).1.trans (hall l0).2]
    simpa using Finset.card_lt_card this
  -- the `c + 1` lowest eigenvalues are at or below `g + δ`
  have hlow : ∀ j : Fin k, (j : ℕ) ≤ c → eigAsc hH (Fin.castLE hkn j) ≤ g + δ := fun j hj =>
    (eigAsc_le_iff hH _ _).mpr (by simp only [Fin.val_castLE]; omega)
  have hsub : (Finset.univ.filter fun j : Fin k => (j : ℕ) ≤ c) ⊆
      (Finset.univ.filter fun l => hi l < g - δ).image σ := by
    intro j hj
    have h1 := hlow j (Finset.mem_filter.mp hj).2
    refine Finset.mem_image.mpr ⟨σ.symm j, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩, by simp⟩
    have h2 := (hall (σ.symm j)).1
    rw [Equiv.apply_symm_apply] at h2
    rcases hsep (σ.symm j) with h | h
    · exact h
    · linarith
  have h3 := (Finset.card_le_card hsub).trans Finset.card_image_le
  have h4 : c + 1 ≤ (Finset.univ.filter fun j : Fin k => (j : ℕ) ≤ c).card := by
    have h5 : (Finset.univ.image fun i : Fin (c + 1) => (⟨i, by omega⟩ : Fin k)) ⊆
        Finset.univ.filter fun j : Fin k => (j : ℕ) ≤ c := by
      intro j hj
      obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hj
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Nat.lt_succ_iff.mp i.2⟩
    have h6 := Finset.card_le_card h5
    rwa [Finset.card_image_of_injective _ (fun i j h => by
      simpa [Fin.ext_iff] using h), Finset.card_univ, Fintype.card_fin] at h6
  omega

end Prop13

end CertifyMathlib.Counting
