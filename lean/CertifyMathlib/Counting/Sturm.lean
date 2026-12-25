import Mathlib.Algebra.Polynomial.Sturm.Sequence
import Mathlib.Data.List.SignVariations
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.Analysis.Calculus.Deriv.Slope
import Mathlib.Topology.Algebra.Polynomial
import Mathlib.Topology.LocallyConstant.Basic
import Mathlib.FieldTheory.Separable
import CertifyMathlib.Counting.Inertia

/-!
# C-16: Sturm's theorem and the exact degeneracy bracket

Source: `docs/proofs/C16_exact_bracket.md`. Mathlib defines the Sturm sequence and the number of
sign variations of a list; the theorem is proved here.

* `sturmVar p x`: the number of sign variations of the Sturm sequence of `p` and `p'` at `x`.
* `sturm`: for a squarefree real polynomial and `a ≤ b`, `V(a) - V(b)` is the number of distinct
  roots in `(a, b]`. No hypothesis on the ends is needed for this half-open interval.
* `card_eigenvalues_eq`: the number of indices with eigenvalue `t` is the multiplicity of `t` as a
  root of the characteristic polynomial.
* `c16_multiplicity`, `c16_distinct`, `c16_count`: parts (iii), (i) and (ii) of the proposition,
  for `charpoly = c ∏ s_j ^ j` with squarefree, pairwise coprime `s_j`.
* `c16_all_equal`: the first decision rule.
-/

namespace CertifyMathlib.Counting

open Polynomial Filter Topology

/-- Sign variations at `x` of the Sturm sequence of `p` and `q`. -/
noncomputable def seqVar (p q : ℝ[X]) (x : ℝ) : ℕ :=
  ((sturmSeq p q).map (eval x)).signVariations

/-- Sign variations at `x` of the Sturm sequence of `p` and its derivative. -/
noncomputable def sturmVar (p : ℝ[X]) (x : ℝ) : ℕ := seqVar p (derivative p) x

theorem signVar_opposite {a c : ℝ} (b : ℝ) (l : List ℝ) (h : a * c < 0) :
    (a :: b :: c :: l).signVariations = 1 + (c :: l).signVariations := by
  have ha : a ≠ 0 := by rintro rfl; simp at h
  have hc : c ≠ 0 := by rintro rfl; simp at h
  have hs : SignType.sign a ≠ SignType.sign c := by
    rcases lt_or_gt_of_ne ha with h1 | h1 <;> rcases lt_or_gt_of_ne hc with h2 | h2
    · nlinarith [mul_pos_of_neg_of_neg h1 h2]
    · rw [sign_neg h1, sign_pos h2]; decide
    · rw [sign_pos h1, sign_neg h2]; decide
    · nlinarith [mul_pos h1 h2]
  by_cases hb : b = 0
  · subst hb
    rw [List.signVariations_cons_zero_cons, List.signVariations_cons_cons_of_ne_zero _ ha hc,
      ite_eq_right hs]
    ring
  · rw [List.signVariations_cons_cons_of_ne_zero _ ha hb,
      List.signVariations_cons_cons_of_ne_zero _ hb hc]
    rcases lt_or_gt_of_ne ha with h1 | h1 <;> rcases lt_or_gt_of_ne hc with h2 | h2 <;>
      rcases lt_or_gt_of_ne hb with h3 | h3 <;>
      simp_all [sign_neg, sign_pos] <;> ring

theorem eventually_sign_eq (p : ℝ[X]) {x : ℝ} (h : eval x p ≠ 0) :
    ∀ᶠ y in 𝓝 x, SignType.sign (eval y p) = SignType.sign (eval x p) ∧ eval y p ≠ 0 := by
  have hc : ContinuousAt (fun y => eval y p) x := p.continuous.continuousAt
  rcases lt_or_gt_of_ne h with h1 | h1
  · filter_upwards [hc.eventually_lt_const h1] with y hy
    exact ⟨by rw [sign_neg hy, sign_neg h1], hy.ne⟩
  · filter_upwards [hc.eventually_const_lt h1] with y hy
    exact ⟨by rw [sign_pos hy, sign_pos h1], hy.ne'⟩

theorem eval_neg_mod {p q : ℝ[X]} {x : ℝ} (h : eval x q = 0) :
    eval x (-p % q) = -eval x p := by
  have h1 := congrArg (eval x) (EuclideanDomain.div_add_mod (-p) q)
  rw [eval_add, eval_mul, h, zero_mul, zero_add, eval_neg] at h1
  exact h1

theorem coprime_step {p q : ℝ[X]} (h : IsCoprime p q) : IsCoprime q (-p % q) := by
  have h1 : IsCoprime (-p) q := h.neg_left
  have h2 : -p % q = -p + q * (-(-p / q)) := by
    have := EuclideanDomain.div_add_mod (-p) q
    linear_combination this
  rw [h2]
  exact (IsCoprime.add_mul_left_right h1.symm _)

theorem seqVar_cons {p q : ℝ[X]} (hp : p ≠ 0) (x : ℝ) :
    seqVar p q x = (eval x p :: (sturmSeq q (-p % q)).map (eval x)).signVariations := by
  rw [seqVar, sturmSeq_cons hp, List.map_cons]

/-- Away from the zeros of the first entry the number of variations is locally constant. -/
theorem seqVar_eventually (p q : ℝ[X]) (hcop : IsCoprime p q) {x : ℝ} (hx : eval x p ≠ 0) :
    ∀ᶠ y in 𝓝 x, seqVar p q y = seqVar p q x := by
  have hp : p ≠ 0 := by rintro rfl; simp at hx
  by_cases hq : q = 0
  · subst hq
    refine Eventually.of_forall fun y => ?_
    simp [seqVar, sturmSeq_zero_right, hp]
  · by_cases hqx : eval x q = 0
    · -- `q` vanishes: its neighbours have opposite signs
      have hrx : eval x (-p % q) = -eval x p := eval_neg_mod hqx
      have hrx' : eval x (-p % q) ≠ 0 := by rw [hrx]; exact neg_ne_zero.mpr hx
      have hr : -p % q ≠ 0 := by intro h0; rw [h0] at hrx'; simp at hrx'
      have ih := seqVar_eventually (-p % q) (-q % (-p % q)) (coprime_step (coprime_step hcop)) hrx'
      have hopp : ∀ᶠ y in 𝓝 x, eval y p * eval y (-p % q) < 0 := by
        have hc : ContinuousAt (fun y => eval y p * eval y (-p % q)) x :=
          (p.continuous.mul (-p % q).continuous).continuousAt
        refine hc.eventually_lt_const ?_
        change eval x p * eval x (-p % q) < 0
        rw [hrx]
        nlinarith [mul_self_pos.mpr hx]
      have key : ∀ y, eval y p * eval y (-p % q) < 0 →
          seqVar p q y = 1 + seqVar (-p % q) (-q % (-p % q)) y := by
        intro y hy
        rw [seqVar_cons hp, sturmSeq_cons hq, List.map_cons, sturmSeq_cons hr, List.map_cons,
          signVar_opposite _ _ hy, seqVar_cons hr]
      filter_upwards [ih, hopp] with y h1 h2
      rw [key y h2, key x hopp.self_of_nhds, h1]
    · have ih := seqVar_eventually q (-p % q) (coprime_step hcop) hqx
      have key : ∀ y, eval y p ≠ 0 → eval y q ≠ 0 → seqVar p q y =
          seqVar q (-p % q) y +
            if SignType.sign (eval y p) = SignType.sign (eval y q) then 0 else 1 := by
        intro y h1 h2
        rw [seqVar_cons hp, seqVar_cons hq, sturmSeq_cons hq, List.map_cons,
          List.signVariations_cons_cons_of_ne_zero _ h1 h2]
      filter_upwards [ih, eventually_sign_eq p hx, eventually_sign_eq q hqx] with y h1 h2 h3
      rw [key y h2.2 h3.2, key x hx hqx, h1, h2.1, h3.1]
termination_by (if q = 0 then 0 else q.natDegree + 1)
decreasing_by
  · have h1 : (-p % q).natDegree < q.natDegree :=
      natDegree_lt_natDegree hr (degree_mod_lt (-p) hq)
    have h2 : -q % (-p % q) ≠ 0 → (-q % (-p % q)).natDegree < (-p % q).natDegree :=
      fun h => natDegree_lt_natDegree h (degree_mod_lt (-q) hr)
    rw [ite_eq_right hq]
    split_ifs with h
    · omega
    · have := h2 h
      omega
  · have h2 : -p % q ≠ 0 → (-p % q).natDegree < q.natDegree :=
      fun h => natDegree_lt_natDegree h (degree_mod_lt (-p) hq)
    rw [ite_eq_right hq]
    split_ifs with h
    · omega
    · have := h2 h
      omega

theorem sq_root_deriv {p : ℝ[X]} (hsq : Squarefree p) : IsCoprime p (derivative p) :=
  (PerfectField.separable_iff_squarefree.mpr hsq)

/-- Near a root of `p`: `V` just left is one more than at the root and just right. -/
theorem sturmVar_at_root {p : ℝ[X]} (hsq : Squarefree p) {x : ℝ} (hx : eval x p = 0) :
    ∀ᶠ y in 𝓝 x, (y < x → sturmVar p y = sturmVar p x + 1) ∧
      (x < y → sturmVar p y = sturmVar p x) := by
  have hcop := sq_root_deriv hsq
  have hp : p ≠ 0 := hsq.ne_zero
  have hqx : eval x (derivative p) ≠ 0 := by
    intro h0
    obtain ⟨a, b, hab⟩ := hcop
    have := congrArg (eval x) hab
    rw [eval_add, eval_mul, eval_mul, hx, h0] at this
    simp at this
  have hq : derivative p ≠ 0 := by intro h0; rw [h0] at hqx; simp at hqx
  set q := derivative p with hqdef
  have ih := seqVar_eventually q (-p % q) (coprime_step hcop) hqx
  have hself : sturmVar p x = seqVar q (-p % q) x := by
    rw [sturmVar, ← hqdef, seqVar_cons hp, hx, List.signVariations_zero_cons, seqVar]
  have key : ∀ y, eval y p ≠ 0 → eval y q ≠ 0 → sturmVar p y =
      seqVar q (-p % q) y +
        if SignType.sign (eval y p) = SignType.sign (eval y q) then 0 else 1 := by
    intro y h1 h2
    rw [sturmVar, ← hqdef, seqVar_cons hp, seqVar_cons hq, sturmSeq_cons hq, List.map_cons,
      List.signVariations_cons_cons_of_ne_zero _ h1 h2]
  -- the sign of `p y * p' x` is that of `y - x`
  have hslope : ∀ᶠ y in 𝓝[≠] x, 0 < (y - x) * (eval y p * eval x q) := by
    have hd : HasDerivAt (fun y => eval y p) (eval x q) x := p.hasDerivAt x
    have h1 := hasDerivAt_iff_tendsto_slope.mp hd
    have h2 : Tendsto (fun y => slope (fun y => eval y p) x y * eval x q) (𝓝[≠] x)
        (𝓝 (eval x q * eval x q)) := h1.mul_const _
    filter_upwards [h2.eventually_const_lt (mul_self_pos.mpr hqx), self_mem_nhdsWithin] with y hy hne
    have hne' : y - x ≠ 0 := sub_ne_zero.mpr hne
    have e : slope (fun y => eval y p) x y = (y - x)⁻¹ * eval y p := by
      rw [slope_def_field, hx, sub_zero, div_eq_inv_mul]
    rw [e] at hy
    have h3 := mul_pos hy (mul_self_pos.mpr hne')
    have e2 : (y - x)⁻¹ * eval y p * eval x q * ((y - x) * (y - x)) =
        (y - x) * (eval y p * eval x q) := by field_simp
    rwa [e2] at h3
  rw [eventually_nhdsWithin_iff] at hslope
  filter_upwards [ih, eventually_sign_eq q hqx, hslope] with y h1 h2 h3
  constructor
  · intro hlt
    have h4 := h3 hlt.ne
    have h5 : eval y p * eval x q < 0 := by
      by_contra hc
      nlinarith [mul_nonneg_of_nonpos_of_nonpos (sub_neg.mpr hlt).le (neg_nonpos.mpr (not_lt.mp hc)),
        sub_neg.mpr hlt]
    have h6 : eval y p ≠ 0 := by intro h0; rw [h0] at h5; simp at h5
    rw [key y h6 h2.2, h1, hself, h2.1, ite_eq_right]
    intro hs
    rcases lt_or_gt_of_ne h6 with h7 | h7 <;> rcases lt_or_gt_of_ne hqx with h8 | h8
    · nlinarith [mul_pos_of_neg_of_neg h7 h8]
    · rw [sign_neg h7, sign_pos h8] at hs; exact absurd hs (by decide)
    · rw [sign_pos h7, sign_neg h8] at hs; exact absurd hs (by decide)
    · nlinarith [mul_pos h7 h8]
  · intro hlt
    have h4 := h3 hlt.ne'
    have h5 : 0 < eval y p * eval x q := (mul_pos_iff_of_pos_left (sub_pos.mpr hlt)).mp h4
    have h6 : eval y p ≠ 0 := by intro h0; rw [h0] at h5; simp at h5
    rw [key y h6 h2.2, h1, hself, h2.1, ite_eq_left, add_zero]
    rcases lt_or_gt_of_ne h6 with h7 | h7 <;> rcases lt_or_gt_of_ne hqx with h8 | h8
    · rw [sign_neg h7, sign_neg h8]
    · nlinarith [mul_neg_of_neg_of_pos h7 h8]
    · nlinarith [mul_neg_of_pos_of_neg h7 h8]
    · rw [sign_pos h7, sign_pos h8]

/-- The number of distinct roots of `p` in `(-∞, x]`. -/
noncomputable def rootsLe (p : ℝ[X]) (x : ℝ) : ℕ := (p.roots.toFinset.filter fun t => t ≤ x).card

theorem rootsLe_eventually {p : ℝ[X]} (hp : p ≠ 0) (x : ℝ) :
    ∀ᶠ y in 𝓝 x, (y < x → rootsLe p y + (if eval x p = 0 then 1 else 0) = rootsLe p x) ∧
      (x < y → rootsLe p y = rootsLe p x) := by
  classical
  have hfin : ∀ᶠ y in 𝓝 x, ∀ t ∈ p.roots.toFinset.erase x, (t < x ↔ t < y) ∧ (x < t ↔ y < t) := by
    rw [Filter.eventually_all_finset]
    intro t ht
    rcases lt_or_gt_of_ne (Finset.ne_of_mem_erase ht) with h | h
    · filter_upwards [lt_mem_nhds h] with y hy
      exact ⟨iff_of_true h hy, iff_of_false h.not_gt (not_lt.mpr hy.le)⟩
    · filter_upwards [gt_mem_nhds h] with y hy
      exact ⟨iff_of_false h.not_gt (not_lt.mpr hy.le), iff_of_true h hy⟩
  filter_upwards [hfin] with y hy
  constructor
  · intro hlt
    by_cases hx : eval x p = 0
    · rw [ite_eq_left hx, rootsLe, rootsLe]
      have hmem : x ∈ p.roots.toFinset := by simp [hp, hx]
      have : p.roots.toFinset.filter (fun t => t ≤ x) =
          insert x (p.roots.toFinset.filter fun t => t ≤ y) := by
        ext t
        simp only [Finset.mem_filter, Finset.mem_insert]
        by_cases htx : t = x
        · subst htx; simp [hmem]
        · constructor
          · rintro ⟨h1, h2⟩
            exact Or.inr ⟨h1, ((hy t (Finset.mem_erase.mpr ⟨htx, h1⟩)).1.mp
              (lt_of_le_of_ne h2 htx)).le⟩
          · rintro (h | ⟨h1, h2⟩)
            · exact absurd h htx
            · exact ⟨h1, h2.trans hlt.le⟩
      rw [this, Finset.card_insert_of_notMem]
      simp [hlt]
    · rw [ite_eq_right hx, add_zero, rootsLe, rootsLe]
      congr 1
      ext t
      simp only [Finset.mem_filter]
      constructor
      · rintro ⟨h1, h2⟩
        exact ⟨h1, h2.trans hlt.le⟩
      · rintro ⟨h1, h2⟩
        have htx : t ≠ x := by
          rintro rfl
          simp [hp, hx] at h1
        exact ⟨h1, ((hy t (Finset.mem_erase.mpr ⟨htx, h1⟩)).1.mp (lt_of_le_of_ne h2 htx)).le⟩
  · intro hlt
    rw [rootsLe, rootsLe]
    congr 1
    ext t
    simp only [Finset.mem_filter]
    constructor
    · rintro ⟨h1, h2⟩
      refine ⟨h1, ?_⟩
      by_contra hc
      have htx : t ≠ x := fun h => hc h.le
      exact absurd ((hy t (Finset.mem_erase.mpr ⟨htx, h1⟩)).2.mp (not_le.mp hc)) (not_lt.mpr h2)
    · rintro ⟨h1, h2⟩
      exact ⟨h1, h2.trans hlt.le⟩

/-- **Sturm's theorem**: for a squarefree real polynomial `p` and `a ≤ b`, `V(a) - V(b)` is the
number of distinct roots of `p` in `(a, b]`. -/
theorem sturm {p : ℝ[X]} (hsq : Squarefree p) {a b : ℝ} (hab : a ≤ b) :
    sturmVar p a = sturmVar p b +
      (p.roots.toFinset.filter fun t => a < t ∧ t ≤ b).card := by
  have hp : p ≠ 0 := hsq.ne_zero
  have hloc : IsLocallyConstant fun x => sturmVar p x + rootsLe p x := by
    rw [IsLocallyConstant.iff_eventually_eq]
    intro x
    by_cases hx : eval x p = 0
    · filter_upwards [sturmVar_at_root hsq hx, rootsLe_eventually hp x] with y h1 h2
      rcases lt_trichotomy y x with h | h | h
      · have a1 := h1.1 h
        have a2 := h2.1 h
        rw [ite_eq_left hx] at a2
        omega
      · rw [h]
      · rw [h1.2 h, h2.2 h]
    · filter_upwards [seqVar_eventually p _ (sq_root_deriv hsq) hx, rootsLe_eventually hp x]
        with y h1 h2
      rw [show sturmVar p y = sturmVar p x from h1]
      rcases lt_trichotomy y x with h | h | h
      · have a2 := h2.1 h
        rw [ite_eq_right hx] at a2
        omega
      · rw [h]
      · rw [h2.2 h]
  have h := hloc.apply_eq_of_isPreconnected isPreconnected_univ (Set.mem_univ a) (Set.mem_univ b)
  have hN : rootsLe p b = rootsLe p a +
      (p.roots.toFinset.filter fun t => a < t ∧ t ≤ b).card := by
    rw [rootsLe, rootsLe, ← Finset.card_union_of_disjoint]
    · congr 1
      ext t
      simp only [Finset.mem_filter, Finset.mem_union]
      constructor
      · rintro ⟨h1, h2⟩
        rcases le_or_gt t a with h3 | h3
        · exact Or.inl ⟨h1, h3⟩
        · exact Or.inr ⟨h1, h3, h2⟩
      · rintro (⟨h1, h2⟩ | ⟨h1, _, h2⟩)
        · exact ⟨h1, h2.trans hab⟩
        · exact ⟨h1, h2⟩
    · rw [Finset.disjoint_filter]
      intro t _ h1 h2
      exact absurd h1 (not_le.mpr h2.1)
  omega

section Bracket

open Matrix

variable {𝕜 : Type*} [RCLike 𝕜] {n : Type*} [Fintype n] [DecidableEq n]

/-- The real characteristic polynomial of a Hermitian matrix. -/
noncomputable def realCharpoly {A : Matrix n n 𝕜} (hA : A.IsHermitian) : ℝ[X] :=
  ∏ i, (X - C (hA.eigenvalues i))

/-- `realCharpoly` is the characteristic polynomial, read over the reals. -/
theorem map_realCharpoly {A : Matrix n n 𝕜} (hA : A.IsHermitian) :
    (realCharpoly hA).map (algebraMap ℝ 𝕜) = A.charpoly := by
  rw [hA.charpoly_eq, realCharpoly, Polynomial.map_prod]
  simp

/-- The multiplicity of an eigenvalue is its multiplicity as a root. -/
theorem card_eigenvalues_eq {A : Matrix n n 𝕜} (hA : A.IsHermitian) (t : ℝ) :
    (Finset.univ.filter fun i => hA.eigenvalues i = t).card =
      (realCharpoly hA).rootMultiplicity t := by
  classical
  have h0 : (∏ i, (X - C (hA.eigenvalues i))) =
      (Multiset.map (fun a : ℝ => X - C a) (Finset.univ.val.map hA.eigenvalues)).prod := by
    rw [Multiset.map_map]; rfl
  rw [← count_roots, realCharpoly, h0, roots_multiset_prod_X_sub_C, Multiset.count_map]
  simp only [Finset.card_def, Finset.filter_val, eq_comm]

variable {J : Finset ℕ} {s : ℕ → ℝ[X]} {c : ℝ}

theorem rootMultiplicity_of_factor {p : ℝ[X]} (hc : c ≠ 0) (hfac : p = C c * ∏ j ∈ J, s j ^ j)
    (hsq : ∀ j ∈ J, Squarefree (s j))
    (hcop : ∀ i ∈ J, ∀ j ∈ J, i ≠ j → IsCoprime (s i) (s j)) {j : ℕ} (hj : j ∈ J) {t : ℝ}
    (ht : eval t (s j) = 0) : p.rootMultiplicity t = j := by
  classical
  have hother : ∀ i ∈ J.erase j, eval t (s i) ≠ 0 := by
    intro i hi h0
    obtain ⟨hij, hiJ⟩ := Finset.mem_erase.mp hi
    obtain ⟨u, v, huv⟩ := hcop i hiJ j hj hij
    have := congrArg (eval t) huv
    simp [h0, ht] at this
  have hsj : (s j).rootMultiplicity t = 1 := by
    have h1 : 0 < (s j).rootMultiplicity t :=
      (rootMultiplicity_pos (hsq j hj).ne_zero).mpr ht
    have h2 : (s j).rootMultiplicity t ≤ 1 :=
      rootMultiplicity_le_one_of_separable (PerfectField.separable_iff_squarefree.mpr (hsq j hj)) t
    omega
  have hrest : eval t (C c * ∏ i ∈ J.erase j, s i ^ i) ≠ 0 := by
    rw [eval_mul, eval_C, eval_prod]
    refine mul_ne_zero hc (Finset.prod_ne_zero_iff.mpr fun i hi => ?_)
    rw [eval_pow]
    exact pow_ne_zero _ (hother i hi)
  have he : p = s j ^ j * (C c * ∏ i ∈ J.erase j, s i ^ i) := by
    rw [hfac, ← Finset.mul_prod_erase J _ hj]
    ring
  have hne : s j ^ j * (C c * ∏ i ∈ J.erase j, s i ^ i) ≠ 0 := by
    refine mul_ne_zero (pow_ne_zero _ (hsq j hj).ne_zero) fun h0 => ?_
    rw [h0] at hrest
    simp at hrest
  rw [he, rootMultiplicity_mul hne, rootMultiplicity_eq_zero hrest, add_zero, ← count_roots,
    roots_pow, Multiset.count_nsmul, count_roots, hsj, mul_one]

theorem exists_factor_root {p : ℝ[X]} (hc : c ≠ 0) (hfac : p = C c * ∏ j ∈ J, s j ^ j) {t : ℝ}
    (ht : eval t p = 0) : ∃ j ∈ J, eval t (s j) = 0 := by
  rw [hfac, eval_mul, eval_C, eval_prod] at ht
  obtain ⟨j, hj, h0⟩ := Finset.prod_eq_zero_iff.mp ((mul_eq_zero.mp ht).resolve_left hc)
  rw [eval_pow] at h0
  exact ⟨j, hj, eq_zero_of_pow_eq_zero h0⟩

/-- The distinct eigenvalues in `(a, b]`. -/
noncomputable def levels {A : Matrix n n 𝕜} (hA : A.IsHermitian) (a b : ℝ) : Finset ℝ :=
  (Finset.univ.image hA.eigenvalues).filter fun t => a < t ∧ t ≤ b

theorem eval_realCharpoly_eq_zero {A : Matrix n n 𝕜} (hA : A.IsHermitian) (t : ℝ) :
    eval t (realCharpoly hA) = 0 ↔ ∃ i, hA.eigenvalues i = t := by
  rw [realCharpoly, eval_prod, Finset.prod_eq_zero_iff]
  simp only [Finset.mem_univ, true_and, eval_sub, eval_X, eval_C, sub_eq_zero]
  exact ⟨fun ⟨i, h⟩ => ⟨i, h.symm⟩, fun ⟨i, h⟩ => ⟨i, h.symm⟩⟩

variable {A : Matrix n n 𝕜} (hA : A.IsHermitian) (hc : c ≠ 0)
  (hfac : realCharpoly hA = C c * ∏ j ∈ J, s j ^ j) (hJ : 0 ∉ J)
  (hsq : ∀ j ∈ J, Squarefree (s j))
  (hcop : ∀ i ∈ J, ∀ j ∈ J, i ≠ j → IsCoprime (s i) (s j)) {a b : ℝ} (hab : a ≤ b)
include hc hfac hJ hsq hcop hab

/-- **C-16 (iii)**: `d_j = V_j(a) - V_j(b)` is the number of distinct eigenvalues of multiplicity
`j` in `(a, b]`. -/
theorem c16_multiplicity {j : ℕ} (hj : j ∈ J) :
    sturmVar (s j) a = sturmVar (s j) b + ((levels hA a b).filter fun t =>
      (Finset.univ.filter fun i => hA.eigenvalues i = t).card = j).card := by
  classical
  rw [sturm (hsq j hj) hab]
  congr 2
  ext t
  simp only [levels, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and,
    Multiset.mem_toFinset, mem_roots (hsq j hj).ne_zero, IsRoot.def]
  constructor
  · rintro ⟨h0, h1⟩
    have hm := rootMultiplicity_of_factor hc hfac hsq hcop hj h0
    refine ⟨⟨(eval_realCharpoly_eq_zero hA t).mp ?_, h1⟩, by rw [card_eigenvalues_eq, hm]⟩
    rw [hfac, eval_mul, eval_prod, Finset.prod_eq_zero hj, mul_zero]
    rw [eval_pow, h0, zero_pow]
    rintro rfl
    exact hJ hj
  · rintro ⟨⟨h0, h1⟩, h2⟩
    refine ⟨?_, h1⟩
    obtain ⟨i, hi, hi0⟩ := exists_factor_root hc hfac ((eval_realCharpoly_eq_zero hA t).mpr h0)
    have hm := rootMultiplicity_of_factor hc hfac hsq hcop hi hi0
    rw [card_eigenvalues_eq, hm] at h2
    rwa [← h2]

omit hJ hab in
/-- The multiplicity of every level in `(a, b]` is one of the exponents. -/
theorem c16_mem {t : ℝ} (ht : t ∈ levels hA a b) :
    (Finset.univ.filter fun i => hA.eigenvalues i = t).card ∈ J := by
  simp only [levels, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and] at ht
  obtain ⟨i, hi, hi0⟩ := exists_factor_root hc hfac ((eval_realCharpoly_eq_zero hA t).mpr ht.1)
  rwa [card_eigenvalues_eq, rootMultiplicity_of_factor hc hfac hsq hcop hi hi0]

/-- **C-16 (i)**: the number of distinct eigenvalues in `(a, b]` is `∑ d_j`. -/
theorem c16_distinct :
    (levels hA a b).card = ∑ j ∈ J, (sturmVar (s j) a - sturmVar (s j) b) := by
  rw [Finset.card_eq_sum_card_fiberwise fun t ht =>
    c16_mem hA hc hfac hsq hcop ht]
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [c16_multiplicity hA hc hfac hJ hsq hcop hab hj, Nat.add_sub_cancel_left]

/-- **C-16 (ii)**: the number of eigenvalues in `(a, b]` with multiplicity is `∑ j d_j`. -/
theorem c16_count :
    (Finset.univ.filter fun i => a < hA.eigenvalues i ∧ hA.eigenvalues i ≤ b).card =
      ∑ j ∈ J, j * (sturmVar (s j) a - sturmVar (s j) b) := by
  classical
  have h1 : (Finset.univ.filter fun i => a < hA.eigenvalues i ∧ hA.eigenvalues i ≤ b).card =
      ∑ t ∈ levels hA a b, (Finset.univ.filter fun i => hA.eigenvalues i = t).card := by
    rw [Finset.card_eq_sum_card_fiberwise (f := hA.eigenvalues) (t := levels hA a b)]
    · refine Finset.sum_congr rfl fun t ht => ?_
      congr 1
      ext i
      simp only [levels, Finset.mem_filter, Finset.mem_univ, true_and] at ht ⊢
      exact ⟨fun h => h.2, fun h => ⟨h ▸ ht.2, h⟩⟩
    · intro i hi
      simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_ofPred_eq] at hi
      simp only [levels, Finset.coe_filter, Finset.mem_image, Finset.mem_univ, true_and,
        Set.mem_ofPred_eq]
      exact ⟨⟨i, rfl⟩, hi⟩
  rw [h1, ← Finset.sum_fiberwise_of_maps_to (fun t ht =>
    c16_mem hA hc hfac hsq hcop ht)]
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [c16_multiplicity hA hc hfac hJ hsq hcop hab hj, Nat.add_sub_cancel_left,
    Finset.sum_congr rfl fun t ht => (Finset.mem_filter.mp ht).2, Finset.sum_const, smul_eq_mul,
    mul_comm]

/-- **C-16, first decision rule**: if `∑ d_j = 1` and `∑ j d_j = g`, one eigenvalue lies in
`(a, b]` and its multiplicity is `g`. -/
theorem c16_all_equal {g : ℕ} (h1 : ∑ j ∈ J, (sturmVar (s j) a - sturmVar (s j) b) = 1)
    (hg : ∑ j ∈ J, j * (sturmVar (s j) a - sturmVar (s j) b) = g) :
    ∃ t, a < t ∧ t ≤ b ∧ (Finset.univ.filter fun i => hA.eigenvalues i = t).card = g ∧
      ∀ i, a < hA.eigenvalues i → hA.eigenvalues i ≤ b → hA.eigenvalues i = t := by
  rw [← c16_distinct hA hc hfac hJ hsq hcop hab] at h1
  rw [← c16_count hA hc hfac hJ hsq hcop hab] at hg
  obtain ⟨t, ht⟩ := Finset.card_eq_one.mp h1
  have hall : ∀ i, a < hA.eigenvalues i → hA.eigenvalues i ≤ b → hA.eigenvalues i = t := by
    intro i h2 h3
    have : hA.eigenvalues i ∈ levels hA a b := by simp [levels, h2, h3]
    rw [ht] at this
    exact Finset.mem_singleton.mp this
  have hmem : t ∈ levels hA a b := by rw [ht]; exact Finset.mem_singleton_self t
  have ht2 := (Finset.mem_filter.mp hmem).2
  refine ⟨t, ht2.1, ht2.2, ?_, hall⟩
  rw [← hg]
  congr 1
  ext i
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  exact ⟨fun h => h ▸ ht2, fun h => hall i h.1 h.2⟩

/-- **C-16, second decision rule**: if `∑ d_j > 1`, two different eigenvalues lie in `(a, b]`. -/
theorem c16_not_equal (h1 : 1 < ∑ j ∈ J, (sturmVar (s j) a - sturmVar (s j) b)) :
    ∃ i i', (a < hA.eigenvalues i ∧ hA.eigenvalues i ≤ b) ∧
      (a < hA.eigenvalues i' ∧ hA.eigenvalues i' ≤ b) ∧ hA.eigenvalues i ≠ hA.eigenvalues i' := by
  rw [← c16_distinct hA hc hfac hJ hsq hcop hab] at h1
  obtain ⟨t, ht, t', ht', hne⟩ := Finset.one_lt_card.mp h1
  simp only [levels, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and] at ht ht'
  obtain ⟨⟨i, rfl⟩, h2⟩ := ht
  obtain ⟨⟨i', rfl⟩, h3⟩ := ht'
  exact ⟨i, i', h2, h3, hne⟩

end Bracket

end CertifyMathlib.Counting
