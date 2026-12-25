import Mathlib.RingTheory.Polynomial.Chebyshev
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Chebyshev.RootsExtrema
import CertifyMathlib.Counting.DavisKahan
import CertifyMathlib.Counting.Observables

/-!
# C-07b: certified Chebyshev moments and bounds on the spectral distribution

Source: `docs/proofs/C-07b_spectral_bounds.md`.

* `aeval_eq`, `qf_aeval`, `norm_aeval_le`: functions of a Hermitian matrix in its eigenbasis.
* `prop3_upper`, `prop3_lower`: Proposition 3 for the distribution function
  `F(ξ) = Re tr(Yᴴ E(ξ) Y)` of a Hermitian `A` with spectrum in `[-1, 1]`, where `E(ξ)` is the
  spectral projector of `A` on `(-∞, ξ]`; `moment_eq` and `trace_projector` identify the moments
  with `Re tr(P O T_j(A) O)` for `P = Q Qᴴ` and `Y = O Q`.
* `envelope`: the corollary (monotone envelope).
* `recurrence_error`: the error of the three-term recurrence in Lemma 7,
  `‖ẑ_j - T_j(A) y‖ ≤ ∑_{l ≤ j} (j - l + 1) δ_l`.
* `bernstein_coeff`, `bernstein_min`, `casteljau_left`, `casteljau_right`: Lemma 8 (a) to (c),
  with the coefficients rounded down at every step.
-/

namespace CertifyMathlib.Counting

open Matrix Polynomial Polynomial.Chebyshev

section Functions

variable {𝕜 : Type*} [RCLike 𝕜] {n : Type*} [Fintype n] [DecidableEq n]

theorem eq_unitary_dg {A : Matrix n n 𝕜} (hA : A.IsHermitian) :
    A = (hA.eigenvectorUnitary : Matrix n n 𝕜) * dg hA.eigenvalues *
      (hA.eigenvectorUnitary : Matrix n n 𝕜)ᴴ := by
  have h := sub_smul_one_eq hA 0
  simpa using h

/-- `p(A) = U diag(p(λ)) Uᴴ`. -/
theorem aeval_eq {A : Matrix n n 𝕜} (hA : A.IsHermitian) (p : ℝ[X]) :
    aeval A p = (hA.eigenvectorUnitary : Matrix n n 𝕜) *
      dg (fun i => eval (hA.eigenvalues i) p) * (hA.eigenvectorUnitary : Matrix n n 𝕜)ᴴ := by
  set U := (hA.eigenvectorUnitary : Matrix n n 𝕜)
  have hU1 : U * Uᴴ = 1 := unitary_mul_conjTranspose _
  have hU2 : Uᴴ * U = 1 := conjTranspose_mul_unitary _
  have hpow : ∀ k : ℕ, A ^ k = U * dg (fun i => hA.eigenvalues i ^ k) * Uᴴ := by
    intro k
    induction k with
    | zero =>
      have : (dg (fun _ => (1 : ℝ)) : Matrix n n 𝕜) = 1 := by simp [dg]
      simp only [pow_zero, this, Matrix.mul_one, hU1]
    | succ k ih =>
      rw [pow_succ, ih]
      nth_rewrite 2 [eq_unitary_dg hA]
      calc U * dg (fun i => hA.eigenvalues i ^ k) * Uᴴ * (U * dg hA.eigenvalues * Uᴴ)
          = U * dg (fun i => hA.eigenvalues i ^ k) * (Uᴴ * U) * dg hA.eigenvalues * Uᴴ := by
            simp only [Matrix.mul_assoc]
        _ = U * (dg (fun i => hA.eigenvalues i ^ k) * dg hA.eigenvalues) * Uᴴ := by
            rw [hU2, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = _ := by rw [dg_mul_dg]; simp only [pow_succ]
  induction p using Polynomial.induction_on' with
  | add p q hp hq =>
    rw [map_add, hp, hq, ← Matrix.add_mul, ← Matrix.mul_add]
    congr 2
    rw [dg, dg, dg, diagonal_add]
    congr 1
    ext i
    simp
  | monomial k a =>
    rw [aeval_monomial, hpow]
    have h1 : (dg (fun i => eval (hA.eigenvalues i) (monomial k a)) : Matrix n n 𝕜) =
        (a : 𝕜) • dg (fun i => hA.eigenvalues i ^ k) := by
      rw [dg, dg, ← diagonal_smul]
      congr 1
      ext i
      simp [eval_monomial]
    rw [h1, Matrix.mul_smul, Matrix.smul_mul, Algebra.algebraMap_eq_smul_one, smul_mul_assoc,
      one_mul]
    ext i j
    simp [RCLike.real_smul_eq_coe_mul]

theorem qf_aeval {A : Matrix n n 𝕜} (hA : A.IsHermitian) (p : ℝ[X]) (y : n → 𝕜) :
    qf (aeval A p) y = ∑ i, eval (hA.eigenvalues i) p *
      ‖((hA.eigenvectorUnitary : Matrix n n 𝕜)ᴴ *ᵥ y) i‖ ^ 2 := by
  rw [aeval_eq hA, qf_congr, qf_dg]

/-- The spectral projector of `A` on `(-∞, ξ]`. -/
noncomputable def specLe {A : Matrix n n 𝕜} (hA : A.IsHermitian) (ξ : ℝ) : Matrix n n 𝕜 :=
  (hA.eigenvectorUnitary : Matrix n n 𝕜) *
    dg (fun i => if hA.eigenvalues i ≤ ξ then 1 else 0) *
    (hA.eigenvectorUnitary : Matrix n n 𝕜)ᴴ

theorem qf_specLe {A : Matrix n n 𝕜} (hA : A.IsHermitian) (ξ : ℝ) (y : n → 𝕜) :
    qf (specLe hA ξ) y = ∑ i, (if hA.eigenvalues i ≤ ξ then 1 else 0) *
      ‖((hA.eigenvectorUnitary : Matrix n n 𝕜)ᴴ *ᵥ y) i‖ ^ 2 := by
  rw [specLe, qf_congr, qf_dg]

variable {g : Type*} [Fintype g]

omit [DecidableEq n] in
/-- `Re tr(Yᴴ M Y)` is the sum of the quadratic forms of the columns of `Y`. -/
theorem re_trace_eq_sum_qf (M : Matrix n n 𝕜) (Y : Matrix n g 𝕜) :
    RCLike.re (trace (Yᴴ * M * Y)) = ∑ k, qf M fun i => Y i k := by
  simp only [trace, diag, map_sum, qf]
  refine Finset.sum_congr rfl fun k _ => ?_
  congr 1
  rw [Matrix.mul_assoc, Matrix.mul_apply]
  simp only [dotProduct, mulVec, conjTranspose_apply, Matrix.mul_apply, Pi.star_apply]

omit [DecidableEq n] in
/-- With `P = Q Qᴴ` and `Y = O Q`, `O` Hermitian: `tr(P O M O) = tr(Yᴴ M Y)`. -/
theorem trace_projector (O M : Matrix n n 𝕜) (hO : O.IsHermitian) (Q : Matrix n g 𝕜) :
    trace (Q * Qᴴ * O * M * O) = trace ((O * Q)ᴴ * M * (O * Q)) := by
  rw [conjTranspose_mul, hO.eq]
  calc trace (Q * Qᴴ * O * M * O) = trace (Q * (Qᴴ * O * M * O)) := by
        simp only [Matrix.mul_assoc]
    _ = trace (Qᴴ * O * M * O * Q) := Matrix.trace_mul_comm _ _
    _ = _ := by simp only [Matrix.mul_assoc]

/-- The distribution function `F(ξ) = Re tr(Yᴴ E(ξ) Y)`. -/
noncomputable def distr {A : Matrix n n 𝕜} (hA : A.IsHermitian) (Y : Matrix n g 𝕜) (ξ : ℝ) : ℝ :=
  RCLike.re (trace (Yᴴ * specLe hA ξ * Y))

/-- The Chebyshev moment `τ_j = Re tr(Yᴴ T_j(A) Y)`. -/
noncomputable def moment (A : Matrix n n 𝕜) (Y : Matrix n g 𝕜) (j : ℕ) : ℝ :=
  RCLike.re (trace (Yᴴ * aeval A (T ℝ j) * Y))

theorem sum_moment {A : Matrix n n 𝕜} (hA : A.IsHermitian) (Y : Matrix n g 𝕜) (m : ℕ)
    (d : ℕ → ℝ) : ∑ j ∈ Finset.range m, d j * moment A Y j =
      ∑ k, ∑ i, (∑ j ∈ Finset.range m, d j * eval (hA.eigenvalues i) (T ℝ j)) *
        ‖((hA.eigenvectorUnitary : Matrix n n 𝕜)ᴴ *ᵥ fun i => Y i k) i‖ ^ 2 := by
  simp only [moment, re_trace_eq_sum_qf, qf_aeval hA, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

variable {A : Matrix n n 𝕜} (hA : A.IsHermitian) (Y : Matrix n g 𝕜)
  (hspec : ∀ i, -1 ≤ hA.eigenvalues i ∧ hA.eigenvalues i ≤ 1) (m : ℕ) (d lo hi : ℕ → ℝ) (ξ : ℝ)
  (hτ : ∀ j ∈ Finset.range m, lo j ≤ moment A Y j ∧ moment A Y j ≤ hi j)
include hspec hτ

/-- **C-07b, Proposition 3, upper bound.** -/
theorem prop3_upper
    (h1 : ∀ x, -1 ≤ x → x ≤ ξ → 1 ≤ ∑ j ∈ Finset.range m, d j * eval x (T ℝ j))
    (h0 : ∀ x, ξ ≤ x → x ≤ 1 → 0 ≤ ∑ j ∈ Finset.range m, d j * eval x (T ℝ j)) :
    distr hA Y ξ ≤ ∑ j ∈ Finset.range m, max (d j * lo j) (d j * hi j) := by
  calc distr hA Y ξ ≤ ∑ j ∈ Finset.range m, d j * moment A Y j := by
        rw [sum_moment hA, distr, re_trace_eq_sum_qf]
        simp only [qf_specLe]
        refine Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun i _ => ?_
        refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
        split_ifs with h
        · exact h1 _ (hspec i).1 h
        · exact h0 _ (not_le.mp h).le (hspec i).2
    _ ≤ _ := Finset.sum_le_sum fun j hj => by
        obtain ⟨h2, h3⟩ := hτ j hj
        rcases le_total 0 (d j) with hd | hd
        · exact (mul_le_mul_of_nonneg_left h3 hd).trans (le_max_right _ _)
        · exact (mul_le_mul_of_nonpos_left h2 hd).trans (le_max_left _ _)

/-- **C-07b, Proposition 3, lower bound.** -/
theorem prop3_lower
    (h1 : ∀ x, -1 ≤ x → x ≤ ξ → ∑ j ∈ Finset.range m, d j * eval x (T ℝ j) ≤ 1)
    (h0 : ∀ x, ξ < x → x ≤ 1 → ∑ j ∈ Finset.range m, d j * eval x (T ℝ j) ≤ 0) :
    ∑ j ∈ Finset.range m, min (d j * lo j) (d j * hi j) ≤ distr hA Y ξ := by
  calc _ ≤ ∑ j ∈ Finset.range m, d j * moment A Y j := Finset.sum_le_sum fun j hj => by
        obtain ⟨h2, h3⟩ := hτ j hj
        rcases le_total 0 (d j) with hd | hd
        · exact (min_le_left _ _).trans (mul_le_mul_of_nonneg_left h2 hd)
        · exact (min_le_right _ _).trans (mul_le_mul_of_nonpos_left h3 hd)
    _ ≤ distr hA Y ξ := by
        rw [sum_moment hA, distr, re_trace_eq_sum_qf]
        simp only [qf_specLe]
        refine Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun i _ => ?_
        refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
        split_ifs with h
        · exact h1 _ (hspec i).1 h
        · exact h0 _ (not_le.mp h) (hspec i).2

omit hspec hτ in
theorem distr_mono : Monotone (distr hA Y) := by
  intro x y hxy
  rw [distr, distr, re_trace_eq_sum_qf, re_trace_eq_sum_qf]
  simp only [qf_specLe]
  refine Finset.sum_le_sum fun k _ => Finset.sum_le_sum fun i _ => ?_
  refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
  split_ifs with h1 h2 h2
  · exact le_rfl
  · exact absurd (h1.trans hxy) h2
  · exact zero_le_one
  · exact le_rfl

end Functions

/-- **C-07b, Corollary (monotone envelope).** -/
theorem envelope {F : ℝ → ℝ} (hF : Monotone F) {M : ℕ} {E L U : Fin M → ℝ} (hE : Monotone E)
    (h : ∀ k, L k ≤ F (E k) ∧ F (E k) ≤ U k) (k : Fin M) :
    (∀ l ≤ k, L l ≤ F (E k)) ∧ ∀ l, k ≤ l → F (E k) ≤ U l :=
  ⟨fun l hl => (h l).1.trans (hF (hE hl)), fun l hl => (hF (hE hl)).trans (h l).2⟩

section Recurrence

variable {𝕜 : Type*} [RCLike 𝕜] {n : Type*} [Fintype n] [DecidableEq n]

/-- `‖p(A) v‖ ≤ max |p(λ)| ‖v‖`. -/
theorem norm_aeval_le {A : Matrix n n 𝕜} (hA : A.IsHermitian) (p : ℝ[X]) {c : ℝ} (hc : 0 ≤ c)
    (h : ∀ i, |eval (hA.eigenvalues i) p| ≤ c) (v : EuclideanSpace 𝕜 n) :
    ‖toEuclideanLin (aeval A p) v‖ ≤ c * ‖v‖ := by
  have hU1 := unitary_mul_conjTranspose hA.eigenvectorUnitary
  have hU2 := conjTranspose_mul_unitary hA.eigenvectorUnitary
  rw [aeval_eq hA]
  simp only [toEuclideanLin_mul_apply]
  rw [norm_apply_of_isometry _ hU2]
  refine (norm_dg_le _ hc h _).trans_eq ?_
  rw [norm_apply_of_isometry _ (by rw [conjTranspose_conjTranspose]; exact hU1)]

/-- `|U_k(x)| ≤ k + 1` on `[-1, 1]`. -/
theorem abs_eval_U_le (k : ℕ) {x : ℝ} (hx : |x| ≤ 1) : |eval x (U ℝ k)| ≤ k + 1 := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h1 := congrArg (eval x) (U_eq_X_mul_U_add_T ℝ (k : ℤ))
    rw [eval_add, eval_mul, eval_X] at h1
    push_cast
    rw [h1]
    calc |x * eval x (U ℝ k) + eval x (T ℝ (k + 1))|
        ≤ |x| * |eval x (U ℝ k)| + |eval x (T ℝ (k + 1))| := by
          rw [← abs_mul]; exact abs_add_le _ _
      _ ≤ 1 * (k + 1) + 1 := add_le_add
          (mul_le_mul hx ih (abs_nonneg _) zero_le_one) (abs_eval_T_real_le_one _ hx)
      _ = _ := by ring

variable {A : Matrix n n 𝕜}

/-- The error of the recurrence: `z_j - T_j(A) y = ∑_{l < j} U_{j-1-l}(A) f_{l+1}`. -/
theorem recurrence_sum (y : EuclideanSpace 𝕜 n) (z f : ℕ → EuclideanSpace 𝕜 n)
    (h0 : z 0 = y) (h1 : z 1 = toEuclideanLin A (z 0) + f 1)
    (hrec : ∀ j, z (j + 2) = (2 : ℝ) • toEuclideanLin A (z (j + 1)) - z j + f (j + 2)) (j : ℕ) :
    z j = toEuclideanLin (aeval A (T ℝ j)) y +
      ∑ l ∈ Finset.range j, toEuclideanLin (aeval A (U ℝ ((j : ℤ) - 1 - l))) (f (l + 1)) := by
  have hstepT : ∀ (k : ℤ) (v : EuclideanSpace 𝕜 n), toEuclideanLin (aeval A (T ℝ (k + 2))) v =
      (2 : ℝ) • toEuclideanLin A (toEuclideanLin (aeval A (T ℝ (k + 1))) v) -
        toEuclideanLin (aeval A (T ℝ k)) v := by
    intro k v
    have e : aeval A (T ℝ (k + 2)) = (2 : ℝ) • (A * aeval A (T ℝ (k + 1))) - aeval A (T ℝ k) := by
      rw [T_add_two, map_sub, map_mul, map_mul, aeval_X, map_ofNat, two_smul, two_mul, add_mul]
    rw [e, map_sub, LinearMap.sub_apply, ← toEuclideanLin_mul_apply, two_smul, two_smul, map_add,
      LinearMap.add_apply]
  have hstepU : ∀ (k : ℤ) (v : EuclideanSpace 𝕜 n), toEuclideanLin (aeval A (U ℝ (k + 2))) v =
      (2 : ℝ) • toEuclideanLin A (toEuclideanLin (aeval A (U ℝ (k + 1))) v) -
        toEuclideanLin (aeval A (U ℝ k)) v := by
    intro k v
    have e : aeval A (U ℝ (k + 2)) = (2 : ℝ) • (A * aeval A (U ℝ (k + 1))) - aeval A (U ℝ k) := by
      rw [U_add_two, map_sub, map_mul, map_mul, aeval_X, map_ofNat, two_smul, two_mul, add_mul]
    rw [e, map_sub, LinearMap.sub_apply, ← toEuclideanLin_mul_apply, two_smul, two_smul, map_add,
      LinearMap.add_apply]
  have hone : ∀ v : EuclideanSpace 𝕜 n, toEuclideanLin (1 : Matrix n n 𝕜) v = v := fun v => by
    simp
  induction j using Nat.twoStepInduction with
  | zero => simp [h0]
  | one => simp [h1, h0]
  | more j ih1 ih2 =>
    rw [hrec, ih1, ih2, Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ]
    push_cast
    have a1 : ((j : ℤ) + 2 - 1 - (j + 1)) = 0 := by ring
    have a2 : ((j : ℤ) + 2 - 1 - j) = 1 := by ring
    have a3 : ((j : ℤ) + 1 - 1 - j) = 0 := by ring
    have hsum : ∑ l ∈ Finset.range j,
        toEuclideanLin (aeval A (U ℝ ((j : ℤ) + 2 - 1 - l))) (f (l + 1)) =
        (2 : ℝ) • toEuclideanLin A (∑ l ∈ Finset.range j,
          toEuclideanLin (aeval A (U ℝ ((j : ℤ) + 1 - 1 - l))) (f (l + 1))) -
        ∑ l ∈ Finset.range j,
          toEuclideanLin (aeval A (U ℝ ((j : ℤ) - 1 - l))) (f (l + 1)) := by
      rw [map_sum, Finset.smul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun l _ => ?_
      have := hstepU ((j : ℤ) - 1 - l) (f (l + 1))
      rw [show (j : ℤ) - 1 - l + 2 = j + 2 - 1 - l by ring,
        show (j : ℤ) - 1 - l + 1 = j + 1 - 1 - l by ring] at this
      exact this
    have hU1 : toEuclideanLin (aeval A (U ℝ 1)) (f (j + 1)) =
        (2 : ℝ) • toEuclideanLin A (f (j + 1)) := by
      have := hstepU (-1) (f (j + 1))
      rw [show (-1 : ℤ) + 2 = 1 by norm_num, show (-1 : ℤ) + 1 = 0 by norm_num, U_zero, U_neg_one,
        map_one, map_zero, map_zero, LinearMap.zero_apply, sub_zero, hone] at this
      exact this
    rw [hsum, a1, a2, a3, hU1, hstepT, U_zero, map_one, hone, hone, map_add, map_add, smul_add,
      smul_add]
    abel

/-- **C-07b, Lemma 7, error of the recurrence**: if the spectrum of `A` lies in `[-1, 1]` and
`‖f_l‖ ≤ δ_l`, then `‖z_j - T_j(A) y‖ ≤ ∑_{l=1}^{j} (j - l + 1) δ_l`. -/
theorem recurrence_error (hA : A.IsHermitian)
    (hspec : ∀ i, -1 ≤ hA.eigenvalues i ∧ hA.eigenvalues i ≤ 1)
    (y : EuclideanSpace 𝕜 n) (z f : ℕ → EuclideanSpace 𝕜 n) (δ : ℕ → ℝ)
    (h0 : z 0 = y) (h1 : z 1 = toEuclideanLin A (z 0) + f 1)
    (hrec : ∀ j, z (j + 2) = (2 : ℝ) • toEuclideanLin A (z (j + 1)) - z j + f (j + 2))
    (hf : ∀ l, ‖f l‖ ≤ δ l) (j : ℕ) :
    ‖z j - toEuclideanLin (aeval A (T ℝ j)) y‖ ≤
      ∑ l ∈ Finset.range j, ((j : ℝ) - l) * δ (l + 1) := by
  rw [recurrence_sum y z f h0 h1 hrec j, add_sub_cancel_left]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun l hl => ?_)
  have hlj := Finset.mem_range.mp hl
  obtain ⟨k, rfl⟩ : ∃ k, j = l + k + 1 := ⟨j - l - 1, by omega⟩
  have e : ((l + k + 1 : ℕ) : ℤ) - 1 - l = (k : ℕ) := by push_cast; ring
  rw [e]
  have hk : (0 : ℝ) ≤ k + 1 := by positivity
  refine (norm_aeval_le hA (U ℝ k) hk
    (fun i => abs_eval_U_le k (abs_le.mpr (hspec i))) _).trans ?_
  have e2 : (((l + k + 1 : ℕ) : ℝ) - l) = k + 1 := by push_cast; ring
  rw [e2]
  exact mul_le_mul_of_nonneg_left (hf _) hk

end Recurrence

section Bernstein

/-- The polynomial with Bernstein coefficients `b_0, …, b_m`, at `t`. -/
noncomputable def bern (m : ℕ) (b : ℕ → ℝ) (t : ℝ) : ℝ :=
  ∑ i ∈ Finset.range (m + 1), b i * (t ^ i * (1 - t) ^ (m - i) * m.choose i)

theorem sum_bern (m : ℕ) (t : ℝ) :
    ∑ i ∈ Finset.range (m + 1), t ^ i * (1 - t) ^ (m - i) * m.choose i = 1 := by
  rw [← add_pow, add_sub_cancel, one_pow]

/-- **Lemma 8 (b).** -/
theorem bernstein_min (m : ℕ) (b : ℕ → ℝ) {c t : ℝ} (hb : ∀ i ≤ m, c ≤ b i) (h0 : 0 ≤ t)
    (h1 : t ≤ 1) : c ≤ bern m b t := by
  calc c = ∑ i ∈ Finset.range (m + 1), c * (t ^ i * (1 - t) ^ (m - i) * m.choose i) := by
        rw [← Finset.mul_sum, sum_bern, mul_one]
    _ ≤ _ := Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_right
        (hb i (Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)))
        (by have : 0 ≤ 1 - t := by linarith
            positivity)

/-- `t^k` in the Bernstein basis. -/
theorem pow_eq_bern {m k : ℕ} (hk : k ≤ m) (t : ℝ) :
    t ^ k = bern m (fun i => (i.choose k : ℝ) / m.choose k) t := by
  have hmk : (m.choose k : ℝ) ≠ 0 := by exact_mod_cast (Nat.choose_pos hk).ne'
  rw [bern, Finset.range_eq_Ico, ← Finset.sum_Ico_consecutive _ (Nat.zero_le k) (by omega)]
  have hz : ∑ i ∈ Finset.Ico 0 k, (i.choose k : ℝ) / m.choose k *
      (t ^ i * (1 - t) ^ (m - i) * m.choose i) = 0 :=
    Finset.sum_eq_zero fun i hi => by
      rw [Nat.choose_eq_zero_of_lt (Finset.mem_Ico.mp hi).2]
      simp
  rw [hz, zero_add, Finset.sum_Ico_eq_sum_range, show m + 1 - k = (m - k) + 1 by omega]
  have hs := sum_bern (m - k) t
  calc t ^ k = t ^ k * ∑ i ∈ Finset.range (m - k + 1),
        t ^ i * (1 - t) ^ (m - k - i) * (m - k).choose i := by rw [hs, mul_one]
    _ = _ := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i hi => ?_
        have hi' := Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)
        have hc : (m.choose (k + i) : ℝ) * (k + i).choose k =
            m.choose k * (m - k).choose i := by
          have := Nat.choose_mul (n := m) (k := k + i) (s := k) (by omega)
          rw [Nat.add_sub_cancel_left] at this
          exact_mod_cast this
        rw [show m - (k + i) = m - k - i by omega, pow_add, div_mul_eq_mul_div,
          eq_div_iff hmk]
        linear_combination (-(t ^ k * t ^ i * (1 - t) ^ (m - k - i))) * hc

/-- **Lemma 8 (a)**: `∑ q_k t^k` has the coefficients `β_i = ∑_{k ≤ m} C(i,k)/C(m,k) q_k` (the
terms with `k > i` vanish). -/
theorem bernstein_coeff (m : ℕ) (q : ℕ → ℝ) (t : ℝ) :
    ∑ k ∈ Finset.range (m + 1), q k * t ^ k =
      bern m (fun i => ∑ k ∈ Finset.range (m + 1), (i.choose k : ℝ) / m.choose k * q k) t := by
  have h : ∀ k ∈ Finset.range (m + 1), q k * t ^ k =
      ∑ i ∈ Finset.range (m + 1), (i.choose k : ℝ) / m.choose k * q k *
        (t ^ i * (1 - t) ^ (m - i) * m.choose i) := by
    intro k hk
    rw [pow_eq_bern (Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)), bern, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [Finset.sum_congr rfl h, Finset.sum_comm, bern]
  exact Finset.sum_congr rfl fun i _ => by rw [Finset.sum_mul]

/-- The shift `(S b)_i = b_{i+1}`. -/
def shiftOp : Module.End ℝ (ℕ → ℝ) where
  toFun b i := b (i + 1)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- One step of de Casteljau's algorithm, `(1 - t) b_i + t b_{i+1}`. -/
noncomputable def castOp (t : ℝ) : Module.End ℝ (ℕ → ℝ) := (1 - t) • 1 + t • shiftOp

theorem castOp_apply (t : ℝ) (b : ℕ → ℝ) (i : ℕ) :
    castOp t b i = (1 - t) * b i + t * b (i + 1) := rfl

theorem shiftOp_pow (k : ℕ) (b : ℕ → ℝ) (i : ℕ) : (shiftOp ^ k) b i = b (i + k) := by
  induction k generalizing i with
  | zero => rfl
  | succ k ih =>
    rw [pow_succ']
    change ((shiftOp ^ k) b) (i + 1) = _
    rw [ih]
    congr 1
    ring

/-- For commuting `D₀`, `D₁`: `((1 - s) D₀ + s D₁)^m b` at `0` is a Bernstein sum. -/
theorem pow_mix (D₀ D₁ : Module.End ℝ (ℕ → ℝ)) (h : Commute D₀ D₁) (s : ℝ) (m : ℕ) (b : ℕ → ℝ) :
    (((1 - s) • D₀ + s • D₁) ^ m) b 0 = bern m (fun k => (D₁ ^ k * D₀ ^ (m - k)) b 0) s := by
  rw [add_comm, ((h.symm.smul_left s).smul_right (1 - s)).add_pow, bern, LinearMap.sum_apply,
    Finset.sum_apply]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [smul_pow, smul_pow, smul_mul_smul_comm, ← nsmul_eq_mul', LinearMap.smul_apply,
    LinearMap.smul_apply, Pi.smul_apply, Pi.smul_apply, nsmul_eq_mul, smul_eq_mul]
  ring

theorem castOp_commute (s t : ℝ) : Commute (castOp s) (castOp t) := by
  unfold castOp
  exact (((Commute.one_left _).smul_left _).add_left (((Commute.one_right _).smul_right _).add_right
    ((Commute.refl _).smul_right _) |>.smul_left _))

theorem castOp_commute_shift (t : ℝ) : Commute (castOp t) shiftOp := by
  unfold castOp
  exact ((Commute.one_left _).smul_left _).add_left ((Commute.refl _).smul_left _)

theorem bern_eq_castOp (m : ℕ) (b : ℕ → ℝ) (t : ℝ) : bern m b t = (castOp t ^ m) b 0 := by
  rw [castOp, pow_mix 1 shiftOp (Commute.one_left _)]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [one_pow, mul_one, shiftOp_pow, zero_add]

/-- The rounded scheme stays below the exact one. -/
theorem casteljau_le {m : ℕ} {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1) {β : ℕ → ℝ} {b : ℕ → ℕ → ℝ}
    (hb : ∀ i ≤ m, b 0 i ≤ β i)
    (hstep : ∀ k i, i + (k + 1) ≤ m → b (k + 1) i ≤ (1 - t) * b k i + t * b k (i + 1)) (k : ℕ) :
    ∀ i, i + k ≤ m → b k i ≤ (castOp t ^ k) β i := by
  induction k with
  | zero => exact fun i hi => hb i hi
  | succ k ih =>
    intro i hi
    rw [pow_succ']
    change _ ≤ castOp t ((castOp t ^ k) β) i
    rw [castOp_apply]
    have h2 : 0 ≤ 1 - t := by linarith
    exact (hstep k i hi).trans (add_le_add
      (mul_le_mul_of_nonneg_left (ih i (by omega)) h2)
      (mul_le_mul_of_nonneg_left (ih (i + 1) (by omega)) h0))

theorem bern_mono {m : ℕ} {b b' : ℕ → ℝ} {s : ℝ} (h0 : 0 ≤ s) (h1 : s ≤ 1)
    (h : ∀ i ≤ m, b i ≤ b' i) : bern m b s ≤ bern m b' s :=
  Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_right
    (h i (Nat.lt_succ_iff.mp (Finset.mem_range.mp hi)))
    (by have : 0 ≤ 1 - s := by linarith
        positivity)

variable {m : ℕ} {t s : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (hs0 : 0 ≤ s) (hs1 : s ≤ 1) {β : ℕ → ℝ}
  {b : ℕ → ℕ → ℝ} (hb : ∀ i ≤ m, b 0 i ≤ β i)
  (hstep : ∀ k i, i + (k + 1) ≤ m → b (k + 1) i ≤ (1 - t) * b k i + t * b k (i + 1))
include ht0 ht1 hs0 hs1 hb hstep

/-- **Lemma 8 (c), left part** `[0, t]`, with rounding down. -/
theorem casteljau_left : bern m (fun k => b k 0) s ≤ bern m β (t * s) := by
  have e : castOp (t * s) = (1 - s) • (1 : Module.End ℝ (ℕ → ℝ)) + s • castOp t := by
    unfold castOp
    module
  rw [bern_eq_castOp m β, e, pow_mix 1 _ (Commute.one_left _)]
  refine bern_mono hs0 hs1 fun k hk => ?_
  rw [one_pow, mul_one]
  exact casteljau_le ht0 ht1 hb hstep k 0 (by omega)

/-- **Lemma 8 (c), right part** `[t, 1]`, with rounding down. -/
theorem casteljau_right :
    bern m (fun k => b (m - k) k) s ≤ bern m β (t + (1 - t) * s) := by
  have e : castOp (t + (1 - t) * s) = (1 - s) • castOp t + s • shiftOp := by
    unfold castOp
    module
  rw [bern_eq_castOp m β, e, pow_mix _ _ (castOp_commute_shift t)]
  refine bern_mono hs0 hs1 fun k hk => ?_
  have h2 := casteljau_le ht0 ht1 hb hstep (m - k) k (by omega)
  have h3 : (shiftOp ^ k * castOp t ^ (m - k)) β 0 = (castOp t ^ (m - k)) β k := by
    change (shiftOp ^ k) ((castOp t ^ (m - k)) β) 0 = _
    rw [shiftOp_pow, zero_add]
  rw [h3]
  exact h2

end Bernstein

end CertifyMathlib.Counting
