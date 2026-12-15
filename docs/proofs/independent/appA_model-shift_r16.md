# Independent re-derivation, second round: the correction of 2026-12-08 to appA_model-shift.md

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` at 18e18f7 (the correction of 2026-12-08:
Hypothesis H, the leak, Lemmas A1′ to A3′), the statements and steps that use the model shift, and the code it names,
before section 2 contained the proofs of the correction; not a human check. UNVERIFIED (D-12). The text below is the
re-derivation as written; what was done with each remark is in `docs/proofs/VERDICTS.md` and in section 1 of
`docs/proofs/appA_model-shift.md`. Its adversarial script is `adversarial_appA_model-shift_r16.py` (runs in
`docs/proofs/runs/adversarial_appA_model-shift_r16*.txt`).

## Independent re-derivation of the Appendix A correction of 2026-12-08 (the model shift)

Scope: Hypothesis H, the Leak paragraph, Lemmas A1′, A2′ and A3′, and their code. The code consists of
`_builder_underflow_terms`, `_builder_shift`, `_spec_not_hermitian`, the S1 changes in `check_model_fidelity`, and the
leak in `build_bitwise`. This re-derivation works only from the statements and the code quoted. Nothing was executed.
Where a claim depends on code that is not shown (`ModelSpec.n_terms`, `LocalSpace`, `restrict_to_u1`,
`inf_norm_upper`, `matrix_difference`), the dependency is stated as a condition.

---

## 1 Statements and hypotheses

### 1.1 Floating-point model

The model is binary64 with round to nearest and gradual underflow:

- fl(x op y) = (x op y)(1 + δ) + η, with |δ| ≤ u = 2⁻⁵³ and |η| ≤ u_min = 2⁻¹⁰⁷⁵.
- η = 0 for + and −, because a subnormal sum is exact.
- η = 0 may be taken whenever the result is normal.

The following is assumed of NumPy and Python:

- `+ − * /` and `sqrt` (`math.sqrt`, `np.sqrt`) are correctly rounded.
- `np.nextafter` is exact.
- `math.ldexp` rounds to nearest in the subnormal range.
- No flush-to-zero or denormals-are-zero mode is active in the process. This is implicit in "gradual underflow"; see
  R-4.
- For complex128 the multiply loop computes (ac − bd) + i(ad + bc) in binary64, possibly with an FMA.
- `modulus_up` returns an upper bound of |z| in any range (Lemma M, taken as given).
- `umin_term(c) ≥ c·u_min` (Lemma A of `labels_underflow.md`, taken as given).

### 1.2 The builder, as read from the code

A monomial is determined by a coupling (c, sites) of a term with string o₁…o_L and one component per letter.
`_apply_string` computes:

- amp ← complex(c);
- for ℓ = L, …, 1: amp ← amp · (f̂_ℓ · (±1)).

Here f̂_ℓ is the stored local amplitude, which is real or purely imaginary. The Jordan–Wigner multiplication by ±1 is
exact. Because one factor of every complex product has an exactly zero component, each component of the result is one
real product: the other term is ±0, and adding or subtracting it is exact. So each of the L multiplications performs
one rounding per component, with an absolute error of at most u_min per component. This is the standard model with one
rounding per component (R-3).

Entries are sums, in any order, of the nonzero computed monomials mapping j to i. Monomials whose computed amplitude
is 0 are dropped.

### 1.3 The changed statements

**Hypothesis H.** H_spec = H_specᴴ on the basis built. S1 tests it as follows:

- When n ≤ `exact_max_dim`, the test is exact.
- Above that, it tests a necessary condition: every component of the computed H_ref − H_refᴴ, taken one step down
  twice, is ≤ 2Δ_builder.
- The matrix-free S1 paths (above `reference_max_dim`, and D-02) do not test it. There H is an open condition.

**Leak.** `build_bitwise` returns leak > 0 whenever a monomial with c ≠ 0 and nonzero local amplitudes maps a state of
`states` outside it. This includes the case where its amplitude, or the square of its amplitude, underflows; the leak
is then ≥ 2⁻¹⁰⁷⁴.

**Lemma A1′.** Let m_k := m + 2L_max − 1 and A := |H|_abs. Then:

- |H_ref − H_spec|_ij ≤ γ_{m_k} A_ij + (1 + γ_{m−1}) p_ij ê.
- Σ_j p_ij ≤ m and Σ_i p_ij ≤ m.
- r ≤ (r̂ + mê)/(1 − γ_{m_k}) and c ≤ (ĉ + mê)/(1 − γ_{m_k}).

**Lemma A2′.** Under H, for fl(Ĥ) = `hermitian_part`(H_ref):

|fl(Ĥ) − H_spec|_ij ≤ γ_{m+2L_max} max(A_ij, A_ji) + (1 + γ_m)(p_ij + p_ji)ê/2 + √2 u_min.

The last term is present only at the at most 2m positions per row that carry a monomial in (i, j) or (j, i).

**Lemma A3′.** Take X ≥ mê and E ≥ (1 + γ_{m+1})X + 2√2 m u_min, and define

B := γ_{m+2L}/(1 − γ_{m+2L−1}) · √(r̂ + X) · √(ĉ + X) + E.

Then ‖H_ref − H_spec‖₂ ≤ B, and under H also ‖fl(Ĥ) − H_spec‖₂ ≤ B. The code returns Δ_builder ≥ B, using one of three
evaluations:

- **(a)** The 3.3.1 expression, when fl(r̂ĉ) is normal, X ≤ u·min(r̂, ĉ) and E ≤ u²√(r̂ĉ), with the right-hand sides
  taken downward.
- **(b)** Otherwise, the upward formula G√(r̂ + X)√(ĉ + X) + E.
- **(c)** The 3.3.1 expression when fl(r̂ĉ) = ±∞ or nan.

---

## 2 Proofs

### 2.1 One monomial

Write t = c·f₁⋯f_L for the exact amplitude and t̂ for the computed one. Here f̂_ℓ = f_ℓ(1 + ε_ℓ), with ε_ℓ = 0 or
|ε_ℓ| ≤ u (the one square root). Let x_k be the computed value after k products:

x_k = x_{k−1} f̂_k (1 + δ_k) + η_k, with |η_k| ≤ √2 u_min (complex modulus).

Unrolling this recursion gives

t̂ = t·∏(1 + ε_ℓ)(1 + δ_ℓ) + e, with e = Σ_k η_k ∏_{ℓ>k} f̂_ℓ (1 + δ_ℓ).

For complex values the factors (1 + δ) act per component. This does not affect the modulus bounds, because every
component has relative error ≤ u.

Since |f̂_ℓ| ≤ F, the term η_k is multiplied by at most L − k later factors, each of modulus ≤ F(1 + u). Hence

|e| ≤ √2 u_min Σ_{j<L} (F(1 + u))^j ≤ ê,

where the last step uses that the terms are non-negative and L ≤ L_max. This matches ê exactly: the first product
c·f̂₁ is not scaled by F, and the last is unscaled (j = 0). Its multiplicative part satisfies |t̂ − e − t| ≤
γ_{2L}|t|.

A monomial whose computed amplitude is 0 is dropped from both the build and the abs-sums. This is consistent with the
bound, since then |t(1 + θ)| = |e| ≤ ê.

### 2.2 The count m

For a fixed monomial (coupling, choice of components), the map s ↦ s′ is a partial translation of the digits. It is
therefore injective, including when several letters act on the same site, and the Jordan–Wigner part only changes
signs.

Consequently, a fixed monomial contributes at most one entry to each row and at most one to each column. Each letter
has at most two components (S^x, S^y two; all others one), so

Σ_j p_ij ≤ Σ_i p_ij ≤ N_c · 2^{L_max},

where N_c is the total number of couplings over all terms. The lemma therefore holds with m = N_c · 2^{L_max}. The
code uses m = `spec.n_terms` · 2^{max_len}. This is correct if and only if `n_terms` counts couplings and not operator
strings (R-1; this applies equally to the original A1).

### 2.3 Lemma A1′

Let entry (i, j) be the sum of p := p_ij computed monomials x̂_k = x_k(1 + θ_k) + e_k. Summation in any order gives |ŝ
− Σx̂_k| ≤ γ_{p−1} Σ|x̂_k|. For complex values this is componentwise and is then combined by Minkowski's inequality.
Therefore

|ŝ − Σx_k| ≤ (γ_{2L} + γ_{p−1}(1 + γ_{2L})) Σ|x_k| + (1 + γ_{p−1}) Σ|e_k| ≤ γ_{p+2L−1} A_ij + (1 + γ_{p−1}) p ê.

Monotonicity in p ≤ m gives the first claim of A1′.

**Computed sums.** `abs_matvec(ones)` adds modulus_up(t̂_k)·1 (the product with 1 is exact) for the q ≤ m monomials of
row i. Non-negative summation gives ŝ ≥ (1 − γ_{q−1}) Σ|t̂_k|. From 2.1, |t̂_k| ≥ (1 − γ_{2L})|t_k| − ê. Since (1 −
γ_a)(1 − γ_b) ≥ 1 − γ_{a+b},

ŝ ≥ (1 − γ_{q+2L−1}) r_i − qê.

Hence r ≤ (r̂ + mê)/(1 − γ_{m+2L−1}). The column bound ĉ is the same argument with the scatter transposed. A1′ holds.

### 2.4 Lemma A2′

Under H, H_spec,ij = conj(H_spec,ji). Write E := H_ref − H_spec. The exact symmetrised entry is

Ĥ_ij = H_spec,ij + (E_ij + conj E_ji)/2.

The code computes it in two steps:

- the sum is rounded componentwise (relative error ≤ u, η = 0);
- the halving is exact for a normal result, and otherwise its error is ≤ u_min per component (√2 u_min in modulus).

Therefore

|fl(Ĥ)_ij − H_spec,ij| ≤ (1 + u)(|E_ij| + |E_ji|)/2 + u|H_spec,ij| + √2 u_min.

Substitute A1′, use |H_spec,ij| ≤ A_ij, and use (1 + u)γ_k + u ≤ γ_{k+1} and (1 + u)(1 + γ_{m−1}) ≤ 1 + γ_m. This
gives exactly A2′.

The halving error arises only at nonzero positions of fl(Ĥ). In row i these are positions with a monomial in (i, j) or
(j, i). There are at most m from row i of H_ref and m from column i, so at most 2m. The same holds per column.

The entrywise statement A2′ is true. However, it does not by itself give the √(rc) form of A3′ (see 2.5 and R-2).

### 2.5 Lemma A3′ (norm form)

**Raw build.** Split E entrywise as E = M + N, with |M| ≤ γ_{m+2L−1} A and |N_ij| ≤ (1 + γ_{m−1}) p_ij ê (take M_ij =
E_ij·a/(a + b)). Then:

- ‖M‖₂ ≤ ‖|M|‖₂ ≤ γ √(‖A‖₁‖A‖_∞) = γ_{m+2L−1} √(rc);
- ‖N‖₂ ≤ √(‖N‖₁‖N‖_∞) ≤ (1 + γ_{m−1}) mê.

This part does not use H.

**Symmetrised build (under H).** Write

fl(Ĥ) − H_spec = (M + Mᴴ)/2 + (N + Nᴴ)/2 + R₁ + R₂,

where |R₁| ≤ u|Ĥ| entrywise and R₂ is the halving error. Bound each piece:

- ‖(M + Mᴴ)/2‖₂ ≤ ‖M‖₂.
- |Ĥ| ≤ |H_spec| + |(M + Mᴴ)/2| + |(N + Nᴴ)/2|. Because H_spec is Hermitian, |H_spec| ≤ A and |H_spec| ≤ Aᵀ, so
  ‖|H_spec|‖₂ ≤ ‖A‖₂ ≤ √(rc).
- Hence ‖R₁‖₂ ≤ u((1 + γ)√(rc) + ‖N‖).
- R₂ has at most 2m entries per row and per column, each ≤ √2 u_min, so ‖R₂‖₂ ≤ 2√2 m u_min.

Collecting terms:

‖fl(Ĥ) − H_spec‖₂ ≤ γ_{m+2L} √(rc) + (1 + γ_m) mê + 2√2 m u_min.

**From exact sums to computed sums.** By 2.3, √(rc) ≤ √(r̂ + X)√(ĉ + X)/(1 − γ_{m+2L−1}), and (1 + γ_m)X ≤ (1 +
γ_{m+1})X. Both norms are therefore ≤ B. A3′ holds.

**Note on the route.** The passage must go through ‖(M + Mᴴ)/2‖ ≤ ‖M‖. It cannot go through the entrywise max of A2′.
A counterexample: let A be the n×n matrix of ones in row 1 only, so r = n, c = 1 and √(rc) = √n. Then max(A, Aᵀ) has
its first row and first column equal to 1, and its 2-norm is (1 + √(4n − 3))/2 > √n for n ≥ 3.

### 2.6 `_builder_underflow_terms`: every step upward

| Quantity in code | What it bounds | Why |
|---|---|---|
| `F` | ≥ every \|f̂\| of the letters that occur | `modulus_up`; letters as iterated by `_apply_string` |
| `Fu = mul_up(F, 1+2U)` | ≥ F(1 + u) | 1 + 2U is exact |
| `p, geo` | `p` ≥ Fu^k and `geo` ≥ Σ_{k<L_max} Fu^k | mul_up and add_up |
| `sqrt2` | ≥ √2 | nextafter of the correctly rounded value |
| `X = umin_term(...)` | ≥ m√2·geo·u_min ≥ mê | float(m) is exact for m < 2⁵³ |
| `nu = (m+1)U`, `1 − nu` | both exact | — |
| `g1` | ≥ γ_{m+1} | div_up |
| `E` | ≥ (1 + γ_{m+1})X + 2√2 m u_min | add_up(1, g1), mul_up, and umin_term on mul_up(2m, √2↑) |

The constants agree with A3′: ê has the √2 and k < L_max; m per row and per column (conditional on R-1); W = m +
2L_max + 2 (code `width`); index m + 2L_max − 1 in A1′; index m + 2L_max in A2′.

### 2.7 Branch (a): the 3.3.1 expression is ≥ B

**Conditions.** Branch (a) is entered when:

- fl(P) ≥ 2⁻¹⁰²², where P = r̂ĉ;
- X ≤ mul_down(U, min(r̂, ĉ)) ≤ u·min(r̂, ĉ);
- E ≤ mul_down(u², nextafter(√(mul_down(r̂, ĉ)), 0)) ≤ u²√P.

Each right-hand side is moved down, so these are the stated conditions. If u²√ underflows, mul_down gives a negative
number, the E test fails, and branch (b) is taken. Since X ≥ 2⁻¹⁰⁷⁴, the X condition forces min(r̂, ĉ) ≥ 2⁻¹⁰²¹.

**Upper bound on B.** From the conditions, √(r̂ + X)√(ĉ + X) ≤ (1 + u)√P and E ≤ u²√P. Hence

B ≤ √P [g₂(1 + u) + u²], with g₂ := γ_{W−2}/(1 − γ_{W−3}).

**Lower bound on the computed value V.** The roundings are:

| Step | Rounding |
|---|---|
| `ĝ = gamma(W)` | δ₃ |
| `row*col`, normal | δ₁ (enters V under a square root, so counts as half) |
| `sqrt` | δ₂ |
| `ĝ·s` | δ₄ (normal: ≥ 6u·2⁻⁵¹¹) |
| `1 − ĝ` | δ₅ |
| division | δ₆ |
| `·(1 + 4U)` | δ₇ (1 + 4U is exact) |
| `up()` product | δ₈ (the `+0.0` is exact) |

These give

V ≥ √P · γ_W/(1 − ĝ) · (1 + 4u)(1 + 8u)(1 − u)^{7.5}/(1 + u).

Two further facts are needed:

- From ĝ ≥ γ_W(1 − u): 1/(1 − ĝ) ≥ (1/(1 − γ_W))(1 − u·Wu/(1 − 2Wu)).
- Directly: (γ_W/(1 − γ_W))/g₂ ≥ (W/(W − 2)) · (1 + 6u/(1 − 2Wu)) · (1 − 2u).

The 6u/(1 − 2Wu) gain exceeds the u·Wu/(1 − 2Wu) loss for every Wu < 1/2. Therefore

V ≥ √P g₂ (W/(W − 2))(1 + 2u − O(u²)) ≥ √P g₂ (1 + 2u + 2/(W − 2)).

Since g₂ ≥ (W − 2)u, we have u² ≤ g₂·u/(W − 2), and so the right-hand side is ≥ √P[g₂(1 + u) + u²] ≥ B. Branch (a) is
sound, with roughly 1u of spare relative slack plus the W/(W − 2) term.

**"Bit for bit".** The returned expression is textually the 3.3.1 expression. It reproduces 3.3.1 records exactly if
`abs_matvec` and `abs_rmatvec` are unchanged since 3.3.1, which is not verifiable here.

### 2.8 Branch (b): every step upward

- `nu = W·U` and 1 − nu are exact.
- `g_up` = div_up ≥ γ_W, and g_up < 1.
- `sub_down(1, g_up)` ≤ 1 − g_up and is > 0.
- `G` = div_up ≥ g_up/(1 − g_up) ≥ γ_W/(1 − γ_W) ≥ g₂. This holds because γ is increasing and 1 − γ_W ≤ 1 − γ_{W−3}.
- `s_r = nextafter(sqrt(add_up(r̂, X)), +∞)` ≥ √(r̂ + X), because a correctly rounded square root is within half an
  ulp. The same holds for `s_c`.
- The outer `mul_up` and `add_up` are upward. A product that underflows to 0 becomes 2⁻¹⁰⁷⁴.

So Δ ≥ B. Moreover Δ > 0, since E ≥ 2√2 m u_min.

### 2.9 Branch (c)

If fl(r̂ĉ) = +∞, the result is +∞. That is a bound, though a loose one: r̂ and ĉ can be finite, and branch (b) would
then give a finite bound (R-7).

If fl(r̂ĉ) is nan, the result is nan, which is not an upper bound. nan arises only from a nan abs-sum: a nan
amplitude, or a product that overflowed to inf followed by 0·inf in the complex multiply. In that case H_ref itself is
non-finite. The appendix's claim "A4 holds with this Δ_builder in any range" is false for nan (R-6).

### 2.10 Soundness of the Hermiticity test

**Exact branch.** `is_hermitian_exact` checks w_r K_rc = conj(w_c K_cr) on all stored entries; a missing transpose
entry is compared with 0. The common denominator `den` is a common factor and does not affect the test.

This is equivalent to H_spec being Hermitian if `exact_weights` gives w = d², where H = D K D⁻¹ with D = diag(d) the
scaling to the rational basis. This convention is in code not shown (R-15). Leaving monomials are dropped by `found`;
this is harmless under leak = 0, and S1 tests the leak first.

**Necessary condition.** Under H,

‖H_ref − H_refᴴ‖₂ = ‖E − Eᴴ‖₂ ≤ 2‖E‖₂ ≤ 2B ≤ 2Δ.

This uses only the first, H-free part of A3′, so there is no circularity.

The sparse subtraction rounds each component once with η = 0. So |exact component| ≥ |computed|/(1 + u) ≥ comp·(1 − u)
≥ low. Each component is ≤ the modulus of the entry, which is ≤ the 2-norm, and `two = add_up(Δ, Δ)` ≥ 2Δ. Hence a
Hermitian declared model never fails the test. The other cases are also safe:

- comp = 0 (explicit zeros) gives low < 0;
- a nan or ±∞ Δ, or a nan comp, gives a pass.

Failure to detect non-Hermiticity is the documented weakness of a necessary condition.

### 2.11 Soundness of the leak test

For each monomial with c ≠ 0, the code checks two sets of states:

- States with `ok & ~m` (valid, all computed factors nonzero, amplitude 0). These are exactly underflowed products.
  They are looked up and set `leaves` if any lies outside `states`.
- States with `m` that are not found. These set `leaves` and add |amp|² to the sum.

A computed factor is 0 only where the exact local amplitude is 0, because stored amplitudes are exact or square roots
of positive numbers and never underflow. So every monomial with nonzero exact amplitude that leaves sets `leaves`.

The return value is sqrt(leak2) if that is > 0, and otherwise 2⁻¹⁰⁷⁴ when `leaves` is set. A nan sum (nan > 0 is
false) therefore also returns 2⁻¹⁰⁷⁴, and an inf sum returns inf. The Leak paragraph holds.

The test is per monomial, so it is conservative (R-14). For U(1) blocks the leak is not computed; exact invariance is
asserted by `restrict_to_u1`, which is not shown.

---

## 3 Uses of the model shift

All the uses below need Δ ≥ ‖H_used − H_spec‖₂, where H_used is Hermitian (or Weyl is not invoked), H_spec is
Hermitian (Hypothesis H), and leak = 0.

| Use | What it needs | Delivered by the corrected Δ? |
|---|---|---|
| **Theorem A4** (S1, producer matrix) | ‖Hh − H_ref‖ + ‖H_ref − H_spec‖. The second term uses the raw part of A3′ (no H). Dm = fl(Hh − H_ref) is exact in the subnormal range and relative otherwise, so the guard of `up` covers 1/(1 − u). The computed Hh = fl((Hp + Hpᴴ)/2) is exactly Hermitian, because fl(a + b̄) = conj fl(b + ā). Needs `inf_norm_upper` sound in any range (not shown). | Yes. Without a producer matrix: Δ = Δ_builder bounds ‖fl(Ĥ) − H_spec‖ (A3′, second part, under H). |
| **Theorem A5 / S2 radii** | Weyl. Δ ≥ 0 and finite for a useful statement. A subnormal positive Δ is mathematically fine. +∞ must give no CERTIFIED: line 1441 gives INCONCLUSIVE NONFINITE_BOUND. | Yes. INT-01 scan: before the correction, a tiny-scale spec could get Δ = 0 and skip the scan (`eps_shift > 0`), with an unsound Δ. Now Δ > 0 always (E > 0), and any Δ < 2⁻⁹⁰⁰ triggers UNDERFLOW_RISK, so S2 is INCONCLUSIVE. At normal scale, branch (a) gives Δ ≳ 6u·2⁻⁵¹¹ ≫ 2⁻⁹⁰⁰, so there is no new finding. New effect: an all-zero-coupling spec (R-9). |
| **S3 counts, β → β + Δ** (`_certify_lowest`, `_certify_window`, `_edge_count_exact`) | β + Δ formed with add_up. A subnormal Δ is fine (nextafter moves subnormals). +∞ or nan makes the comparisons false, giving no CERTIFIED. | Yes. |
| **Corollary 5** (`cor5_pairing.md`) | (H1)–(H3) widened by Δ, and Weyl via A5. | Yes, under H. |
| **S4 clusters, E-07 Proposition 1** | Lipschitz terms `up(rho + 2.5·eps_s3)`, `up(eps + lip·eps_s3)`, and in `davis_kahan` `up(√(1+η)·σ)` then add_up. | Yes for normal and +∞ Δ. For a subnormal Δ with ρ = 0, `up()` does not move subnormals, so the term can be low by u_min. This is safe only if the INT-01 gate also stops S4 (R-13). nan is ignored by the `> 0` gates, but arises only with a non-finite H_ref (R-6). |
| **Corollary C12′** | σ ≥ ‖H − A‖₂, with A = `hermitian_part`(H_ref) or the producer's Hh. This is A3′ (second part) or A4, under H. σ not a non-negative real is taken as +∞. Then ‖[H, S]‖ ≤ ‖[A, S]‖ + 2σ s̄. | Yes, under H. |
| **S8** (`degeneracy_counts`) | radius + Δ and β + Δ with add_up. Non-finite values give INCONCLUSIVE. | Yes. |
| **Theorem 8 Step 4** (compose) | ‖hermitian_part(H_a) − H_spec,a‖ ≤ m_build for each U(1) block. The direct-sum norm is the maximum over blocks. Needs H and exact block invariance. The cache key (size, first state, last state) identifies a block, because blocks are disjoint. | Yes, but Hypothesis H is not tested on this path in the code shown (R-5). A nan m_build passes T3 and gives nan bounds (R-6). |
| **E-05** (variational) | Uses the raw `SpecOperator` (not symmetrised) and σ = `_builder_shift`. The raw part of A3′ delivers σ ≥ ‖H_ref − H_spec‖. Step (v) applies Weyl to H_ref, which is not Hermitian in the last bits for S ≥ 1 or bosons. Neither H nor the leak is tested in `variational`. | Δ is sound; the step is not (R-10). The INT-01 scan of σ (`operator.model_shift`) is effective. |
| **Sweep** (`h1_norm_bound`) | ‖H1‖₂ ≤ ‖H1_built‖_∞ + Δ. Needs H1_built Hermitian, or else max(‖·‖₁, ‖·‖_∞). For inf or nan Δ, `row ≤ tri` is false and the triangle bound is used. | Δ yes. The ∞-norm step is conditional (R-11). |
| **Crossings** | radii plus `shift > 0`, so nan is ignored. Prefers `arrays["radius"]`, which for eps_shift = +∞ is exported without the shift (line 2152). | Δ yes. Whether crossings reads radii only from CERTIFIED S2 statements is not visible (R-12). |
| **Pyrochlore application** | Spin-1 chain, 6 sites: F ≈ √2, normal scale, so branch (a). Δ and the S2 `model_shift` are bit for bit unchanged; `Fraction(model_shift)` is finite. | Yes, unchanged. |

---

## 4 Attempts to break the changed part

1. **Computed shift below the true norm.**
   - Through scale: none. Branch (a) has positive slack at every Wu < 1/2 (2.7), and branch (b) is upward step by step
     (2.8).
   - Through state sets: r̂ and ĉ are taken on `states` with leaving monomials excluded, and leak = 0 is enforced
     first. U(1) blocks rely on `restrict_to_u1`.
   - Through letters: complex couplings and S^y are covered by the one-rounding-per-component argument (R-3).
     Jordan–Wigner signs are exact.
   - **The only real exposure is m.** If `ModelSpec.n_terms` counts operator strings rather than couplings, a single
     "SzSz" term with N couplings has up to N·2^{L} monomials per row while m = 2^{L}. Then A1, A1′, γ_W and X are all
     understated. This would be a real error, inherited from A1 and not introduced by the correction. It needs
     checking (R-1).
   - Environment: gradual underflow fails under FTZ/DAZ. Then η is not ≤ u_min, and subnormal additions are not exact
     (R-4).

2. **Branch (a) taken although its slack fails.** Not possible. The X test forces min(r̂, ĉ) normal. An underflow in
   the E test forces branch (b). The proof of 2.7 needs only the three conditions. Covered.

3. **A non-Hermitian declared model passing.**
   - Above `exact_max_dim`, departures below 2Δ pass. This is named.
   - The matrix-free S1 paths are named.
   - Not named:
     - the sector path when the caller passes `H_full_ref` (then `red` is None, "audit_space" is unset, and there is
       no test);
     - `compose` (Theorem 8);
     - `variational` (E-05);
     - `sweep`.

   These are real omissions from the document's list of open conditions, not unsoundness of the test (R-5).

4. **A missed leak.** None found. Underflowed amplitudes, underflowed squares, nan and inf amplitudes all give leak >
   0 (2.11). The test is conservative: leaving monomials that cancel exactly in H_spec still FAIL. This is
   pre-existing and not a soundness issue.

5. **A previously valid record that changes at normal scale.**
   - **(i) All couplings zero, n_terms > 0.** r̂ = ĉ = 0, so branch (b) gives Δ ≈ G·X + E, positive and below 2⁻⁹⁰⁰.
     INT-01 then makes S2 INCONCLUSIVE, where before Δ = 0 and S2 was CERTIFIED. This can happen at a sweep point with
     H(c) = 0 (R-9).
   - **(ii) Large amplitudes.** If F^{L_max−1}(1 + u)^{L_max−1} overflows (for example √n_max ≳ 10⁶ with L_max ≈ 50,
     or a custom local space), then `geo` = ∞, X = ∞ and Δ = ∞, where the 3.3.1 value was finite. Sound but useless
     (R-8).
   - **(iii) Otherwise**, branch (a) holds and Δ is bit for bit as before.
   - **(iv)** The new Hermiticity FAIL affects only non-Hermitian specs, which is intended.

---

## 5 Verdict

**The changed part as a whole: AGREES-WITH-REMARKS.** This verdict is conditional on R-1. If R-1 resolves the wrong
way, it is an ERROR shared with the original Lemma A1.

| Item | Verdict | Remarks |
|---|---|---|
| Hypothesis H (statement and test) | AGREES-WITH-REMARKS | R-5, R-15, R-16 |
| Leak paragraph and `build_bitwise` leak | AGREES | R-14 |
| Lemma A1′ | AGREES-WITH-REMARKS | R-1, R-3, R-4 |
| Lemma A2′ | AGREES-WITH-REMARKS | R-2 |
| Lemma A3′, branch (a) | AGREES | — |
| Lemma A3′, branch (b) | AGREES | — |
| Lemma A3′, branch (c) | AGREES-WITH-REMARKS | R-6, R-7 |
| `_builder_underflow_terms` | AGREES-WITH-REMARKS | R-8 |
| `_builder_shift` | AGREES-WITH-REMARKS | R-6, R-7, R-9 |
| `_spec_not_hermitian` | AGREES | R-16 |
| S1 changes in `check_model_fidelity` | AGREES-WITH-REMARKS | R-5 |
| Uses: A4, A5, S2, S3, Corollary 5, S8, C12′, crossings, pyrochlore | AGREES | — |
| Uses: S4 / E-07 | AGREES-WITH-REMARKS | R-13 |
| Use: Theorem 8 Step 4 | AGREES-WITH-REMARKS | R-5, R-6 |
| Use: sweep | AGREES-WITH-REMARKS | R-11 |
| Use: E-05 step (v) | GAP (outside the changed part; Δ itself is sound) | R-10 |

### Remarks

- **R-1.** Each row and column receives at most N_c·2^{L_max} monomials, where N_c is the total number of couplings.
  The code's m = `spec.n_terms`·2^{max_len} is correct only if `n_terms` counts couplings. If it counts operator
  strings, A1, A1′, W and X are all understated.
- **R-2.** A3′ for fl(Ĥ) does not follow from A2′'s entrywise max(A_ij, A_ji). Counterexample: A with one full row of
  ones gives ‖max(A, Aᵀ)‖₂ = (1 + √(4n − 3))/2 > √n = √(rc). The proof must use ‖(M + Mᴴ)/2‖₂ ≤ ‖M‖₂ and |H_spec| ≤
  min(A, Aᵀ), as in 2.5.
- **R-3.** "One rounding and ≤ u_min per component per product" holds because every local amplitude is real or purely
  imaginary, so the other term of the complex product is an exact ±0. This should be stated as a hypothesis on
  `LocalSpace.shift_components` and on NumPy's complex128 multiply loop. The result is unchanged by FMA contraction.
- **R-4.** Gradual underflow (|η| ≤ u_min, exact subnormal sums) is false under FTZ/DAZ, which some compiled
  extensions enable. A one-line runtime check, for example that 2⁻¹⁰⁷³·0.5 ≠ 0, would turn this from a silent
  assumption into a checked one.
- **R-5.** Hypothesis H is untested in four places not named as open:
  - the sector path of `check_model_fidelity` when `H_full_ref` is supplied (no `audit_space`, `bshift` None);
  - `compose` (Theorem 8);
  - `variational` (E-05);
  - `sweep`.

  Each should either test it or be listed as an open condition.
- **R-6.** Branch (c) returns nan when fl(r̂ĉ) is nan. nan is not a bound, so "A4 holds with this Δ_builder in any
  range" fails there. Downstream `> 0` gates (`davis_kahan`, certify line 1736, `crossings._radii`) silently drop a
  nan shift. Mapping nan to +∞ in `_builder_shift` would close this, as C12′ already does.
- **R-7.** When r̂ and ĉ are finite but fl(r̂ĉ) overflows, branch (c) returns +∞, although branch (b) would give a
  finite, sound bound. This is a loss of usefulness, not of soundness.
- **R-8.** `geo` overflows when (F(1 + u))^{L_max−1} > ~10³⁰⁸. This makes X = E = Δ = +∞ for normal-scale specs whose
  3.3.1 Δ was finite. Since ê matters only for products that underflow, a cap or a test for whether any product can
  underflow would avoid it.
- **R-9.** With n_terms > 0 and all couplings zero, Δ changes from 0 to a positive value below 2⁻⁹⁰⁰. INT-01 then
  turns a previously CERTIFIED S2 into INCONCLUSIVE. Returning 0 when every coupling is 0 is exact, because then H_ref
  = H_spec = 0.
- **R-10.** E-05 step (v) applies Weyl to the raw `SpecOperator` H_ref, which need not be Hermitian. V1 and V2 can be
  repaired by working with H_spec directly: for real θ, ‖(H_spec − θ)ψ‖/‖ψ‖ ≤ r + σ. V3 (Temple) needs a new argument.
  The leak is not checked in `variational`.
- **R-11.** `h1_norm_bound` uses ‖H1_built‖₂ ≤ ‖H1_built‖_∞. This holds only if `H1_matrix` is exactly Hermitian, for
  example `hermitian_part`. Otherwise use max(‖·‖₁, ‖·‖_∞).
- **R-12.** With eps_shift = +∞, `arrays["radius"]` is exported without the shift (line 2152), and `crossings._radii`
  prefers that array. It needs checking that crossings uses only CERTIFIED S2 records.
- **R-13.** `up()` leaves subnormal values unchanged. So `up(rho + 2.5·eps_s3)`, `up(eps + lip·eps_s3)` and the
  `davis_kahan` terms can be low by u_min when eps_s3 is subnormal and ρ (or the residual) is 0. Either the INT-01
  gate must also stop S4, or these should use `mul_up` and `add_up`.
- **R-14.** The leak test is per monomial, so specs whose leaving monomials cancel exactly in H_spec are FAILED. This
  is conservative and pre-existing, not a soundness issue.
- **R-15.** The exact Hermiticity test is equivalent to Hypothesis H only if `LocalSpace.exact_weights` returns w = d²
  for the diagonal similarity H = D K D⁻¹. That convention should be stated in the appendix.
- **R-16.** The necessary test compares with `add_up(Δ, Δ)`, which is one ulp above 2Δ, and uses a second, surplus
  step down. Both only weaken detection slightly and are harmless for soundness.
