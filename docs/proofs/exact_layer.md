# The exact layer (S6): Lemmas 10, 11, 12 and Proposition 13

Derivation document in the D-59 format, for `docs/theory.md`, section 7. H is the declared model on a finite state set,
with its binary64 couplings taken as the exact numbers they are; λ₁ ≤ λ₂ ≤ … are its eigenvalues with multiplicity and
N(x) := #{i : λ_i < x}.

## 1 Statement

**Lemma 10 (scaled basis).** Let the local basis states be numbered k = 0, …, q − 1, for a spin S by S^z = k − S. Put
w_k = binom(2S, k) for a spin S, w_k = k! for bosons and w_k = 1 for fermions, and D = diag(√w_k). Then every operator
letter o has a rational matrix D⁻¹oD; with entries ⟨k ± 1|D⁻¹oD|k⟩,

    S⁺: k + 1,   S⁻: 2S − k + 1,   b†: 1,   b: k,

while S^z and n are unchanged. On many sites let D be the tensor product and W = D², a diagonal matrix of positive
integers. Then K := D⁻¹HD = (K_re + iK_im)/den with integer matrices and a positive integer den, and H is Hermitian if and
only if w_r K_rc is the complex conjugate of w_c K_cr for all r, c.

**Radii.** For λ rational and y ≠ 0 with x′ := Dy, the interval [λ − r, λ + r] contains an eigenvalue of H (H Hermitian)
whenever r² ≥ Σ_r w_r|(Ky − λy)_r|² / Σ_r w_r|y_r|², a quotient of rational numbers.

**Lemma 11 (exact count).** Let H be real and Hermitian, g = a/b with b > 0, and M := b·W(den K) − a·den·W, an integer
symmetric matrix. Let L be invertible, Δ symmetric, Π a permutation matrix, E := LΔLᵀ − ΠMΠᵀ, β ≥ ‖E‖_∞, and ν the number
of negative eigenvalues of Δ. With δ := β/(b·den),

    N(g − δ) ≤ ν ≤ N(g + δ).

**Lemma 12 (sectors).** Let 𝒢 be a finite group of signed permutations U_h of the basis that preserve the weights and
commute with K, and χ: 𝒢 → {±1, ±i} a homomorphism. The nonzero orbit sums v_s = Σ_h χ(h)* U_h e_s, one for each orbit,
have Gaussian-integer entries and disjoint supports, and ‖Dv_s‖² is an integer ≥ 1. With V_χ the matrix of these columns,
the matrix V_χᴴ W(den K) V_χ is Hermitian with Gaussian-integer entries and is N_χ(Q_χᴴ den H Q_χ)N_χ, where
N_χ = diag(‖Dv_s‖) ≥ I and Q_χ = DV_χN_χ⁻¹ has orthonormal columns that span the χ-isotypic subspace. The isotypic
subspaces of different characters are orthogonal and invariant under H. Hence Lemma 11 holds for H restricted to the
subspace of χ, with N_χ in place of D; a complex block is counted through [[Re, −Im], [Im, Re]], in which every eigenvalue
of the block appears twice, and ν is halved when it is even. For pairwise distinct characters χ₁, …, χ_p whose dimensions add up to the
dimension of a subspace 𝓕 that is invariant under H and contains their isotypic subspaces, Σν_χ and max δ_χ satisfy the inequality of Lemma 11 for H
restricted to 𝓕.

**Proposition 13 (exact 'k lowest').** Let I₁, …, I_k be closed intervals, each of which contains an eigenvalue of H. Let
C₁ < … < C_m be the connected components of their union, m_j the number of intervals in C_j and K_j = m₁ + … + m_j. Let
g₁ < … < g_t be points with numbers ν_i and δ_i ≥ 0 such that N(g_i − δ_i) ≤ ν_i ≤ N(g_i + δ_i), and call g_i *separated* if no
component meets [g_i − δ_i, g_i + δ_i]. Let c_i be the number of intervals in components below g_i. Suppose

- (P1) every g_i is separated and ν_i = c_i;
- (P2) g_t lies above C_m;
- (P3) for every C_j with m_j ≥ 2 some g_i lies between C_{j−1} and C_j (below C₁ for j = 1) and some g_i between C_j and
  C_{j+1} (above C_m for j = m).

Then:

- (a) if m_j = 1, λ_{K_j} ∈ C_j;
- (b) if m_j ≥ 2, λ_{K_{j−1}+1}, …, λ_{K_j} ∈ [a − δ_a, b + δ_b] for the points a and b of (P3);
- (c) λ_{k+1} ≥ g_t − δ_t.

Moreover, without (P1) to (P3):

- (d) if some separated g_i with a component above it has ν_i > c_i, then λ₁, …, λ_k cannot be assigned one to one to
  I₁, …, I_k with every eigenvalue in its interval: the claim that the k pairs are the k lowest is false.

## 2 Proof

**Proof of Lemma 10.** ⟨k + 1|S⁺|k⟩² = S(S + 1) − m(m + 1) with m = k − S, which is (2S − k)(k + 1), and
w_k/w_{k+1} = (k + 1)/(2S − k). The scaled entry is √(w_k/w_{k+1}) times the entry, √((k + 1)²) = k + 1. In the same way
⟨k − 1|S⁻|k⟩² = k(2S − k + 1) and w_k/w_{k−1} = (2S − k + 1)/k give 2S − k + 1. For bosons ⟨k + 1|b†|k⟩² = k + 1 and
w_k/w_{k+1} = 1/(k + 1) give 1; ⟨k − 1|b|k⟩² = k and w_k/w_{k−1} = k give k. S^x = (S⁺ + S⁻)/2 and
S^y = (S⁺ − S⁻)/(2i) become matrices with entries in the Gaussian rationals; diagonal letters commute with D, and the sign
strings of fermions are diagonal with entries ±1. A product of letters transforms factor by factor under the tensor
product. Couplings in binary64 are rational, so a common denominator exists; restricting H to a set of basis states
restricts K to the same set. Since D is real, diagonal and invertible, H is Hermitian if and only if DHD = D²K = WK is. ∎

**Proof of the radii.** HD = DK gives Hx′ − λx′ = D(Ky − λy), so the quotient is ‖Hx′ − λx′‖²/‖x′‖². Theorem 1
(Krylov–Bogolyubov: expand x′ in eigenvectors) gives an eigenvalue within its square root of λ. ∎

**Proof of Lemma 11.** M = den·D(bH − aI)D is symmetric. E is symmetric, so ‖E‖₂ ≤ ‖E‖_∞ ≤ β. By Sylvester's law of inertia
ν is the number of negative eigenvalues of LΔLᵀ = Π(M + ΠᵀEΠ)Πᵀ, hence of
M + ΠᵀEΠ = D(b·den(H − gI) + F₀)D with F₀ = D⁻¹ΠᵀEΠD⁻¹, and by the same law of H − gI + F with F = F₀/(b·den).
Every weight is at least 1, so ‖D⁻¹‖ ≤ 1 and ‖F‖ ≤ δ. By Weyl's inequality the i-th eigenvalue of H − gI + F lies in
[λ_i − g − δ, λ_i − g + δ]. If λ_i < g − δ it is negative, so N(g − δ) ≤ ν. If it is negative, λ_i < g + δ, so
ν ≤ N(g + δ). ∎

**Proof of Lemma 12.** U_h permutes the basis with signs and preserves the weights, so it commutes with D, and with K,
hence with H = DKD⁻¹. P_χ = |𝒢|⁻¹Σ_h χ(h)*U_h is the orthogonal projector onto the isotypic subspace of the one-dimensional
character χ, and v_s = |𝒢|P_χe_s. The vectors P_χe_s for all s span the range of P_χ, and P_χe_{hs} is a multiple of modulus
1 of P_χe_s, so one state of each orbit suffices. v_s is supported on the orbit of s; distinct orbits are disjoint. The
entries of v_s are sums of numbers in {±1, ±i}, so ‖Dv_s‖² = Σ_r w_r|v_{s,r}|² is a non-negative integer, zero only for
v_s = 0. D commutes with P_χ, so the columns of DV_χ lie in the isotypic subspace, are orthogonal, and are as many as its
dimension: Q_χ is an orthonormal basis. V_χᴴWKV_χ = (DV_χ)ᴴH(DV_χ) because WK = DHD, which is N_χQ_χᴴHQ_χN_χ. Then
b·V_χᴴW(den K)V_χ − a·den·V_χᴴWV_χ = den·N_χ(bQ_χᴴHQ_χ − aI)N_χ, and the proof of Lemma 11 applies with N_χ ≥ I in place
of D. For a complex Hermitian block B the real matrix [[Re B, −Im B], [Im B, Re B]] is unitarily similar to
diag(B, B̄), and B̄ has the eigenvalues of B. Its counting function is 2N, so 2N(g − δ) ≤ ν ≤ 2N(g + δ), and for even ν
division by 2 gives the inequality. Projectors of different characters are orthogonal to each other and commute with H. If
the dimensions add up to dim 𝓕, H restricted to 𝓕 is the direct sum of the blocks, its counting function is the sum of
theirs, and N_χ(g − δ) is non-increasing in δ and N_χ(g + δ) non-decreasing, so max δ_χ serves for all. ∎

**Proof of Proposition 13.** Put p_i⁺ := N(g_i + δ_i) ≥ ν_i = c_i and p_i⁻ := N(g_i − δ_i) ≤ ν_i = c_i.

*(a)* Let C_j have m_j = 1. Let g″ be the smallest point above C_j, which exists by (P2), and g′ the largest point below
it; if there is none, put g′ + δ′ := −∞, p′⁺ := 0 and c′ := 0. Between g′ and g″ lie components C_i, …, C_l with i ≤ j ≤ l, and
by (P3) each has m = 1; if g′ does not exist, i = 1. So c″ − c′ = l − i + 1. These components are disjoint, each contains
an eigenvalue, and by (P1) each lies in (g′ + δ′, g″ − δ″). So at least l − i + 1 eigenvalues lie there, and their number is
at most p″⁻ − p′⁺ ≤ c″ − c′ = l − i + 1. Hence equality holds throughout: p′⁺ = c′, each of C_i, …, C_l contains exactly one
eigenvalue, and no other eigenvalue lies in the interval. The eigenvalue in C_j has index p′⁺ + (j − i + 1) =
c′ + j − i + 1 = K_j.

*(b)* c_a = K_{j−1} and c_b = K_j, since a and b lie in the gaps next to C_j. N(a − δ_a) ≤ K_{j−1} gives
λ_{K_{j−1}+1} ≥ a − δ_a, and N(b + δ_b) ≥ K_j gives λ_{K_j} < b + δ_b.

*(c)* N(g_t − δ_t) ≤ ν_t = k.

*(d)* N(g_i + δ_i) ≥ ν_i ≥ c_i + 1, and c_i + 1 ≤ k because a component lies above g_i. So λ₁, …, λ_{c_i+1} are below
g_i + δ_i, which is below every component above g_i. In an assignment as described these c_i + 1 eigenvalues would be in
intervals of components below g_i, of which there are only c_i. ∎

## 3 Where the code implements it

| step | code | check |
|---|---|---|
| Lemma 10 | `localops.LocalSpace.exact_weights`, `exact_scaled_components`; `checker.exact_matrix` | rational arithmetic; an irrational entry raises |
| the claim | `checker._check_claim_shape`, in both functions: at least one claimed value, one vector for each and one row for each state of the declared model | ValueError otherwise |
| H Hermitian | `checker.is_hermitian_exact` in `exact_recheck_lowest`, `exact_recheck_sector_lowest` and `exact_count_below` | every stored entry; otherwise FAILED or an exception |
| y and its radius | `checker.scaled_test_vector` (y = fl(x/√w), any y ≠ 0 is allowed), `_float_vector_to_int` (exact), `radius_exact`: (isqrt(⌊q·2¹⁶⁰⌋ + 1) + 1)/2⁸⁰ ≥ √q | y = 0 returns no interval and the result is INCONCLUSIVE |
| Lemma 11 | `checker._weighted_shift_matrix`, `inertia_exact` | L is `rint(L 2^52)/2^52`, checked to be unit lower triangular after the permutation; E is formed with FLINT integers; β is its largest absolute row sum; `negative_count_exact` counts the 1 × 1 and 2 × 2 blocks of Δ in rational arithmetic and returns no count for a singular block |
| Lemma 12 | `exact_sectors.FiniteGroup` (closure, homomorphism), `check_commutes` (commutation and weights), `orbit_columns`, `sector_integer_matrix`, `_count_sector_below`, `sector_matrices` | exact; an odd ν of an embedding gives no count; the dimensions must add up |
| components | `checker._components` | intervals in the order of their lower ends; touching intervals are merged |
| points | `checker._plan_points`, `_simplify_point`, `_neighbours` | a proposal; `_simplify_point` keeps a rounded point inside its gap |
| (P1) to (P3), (a) to (c) | `checker._decide` | c_i is counted from the point itself; the certified ends are rounded outward by `_float_out` |
| (d) | `checker._status` and the witness point in `certify_by_counts` | FAILED only at a separated point with a component above it |

The binary64 radii stored in a record are rounded up (`_round_up_float`), and `exact_recheck_lowest` builds the components
from the rounded radii. The hint for the next eigenvalue places a point and enters no conclusion.

Corrections of 22 December 2026, found while this document was written, each with a test in `tests/test_exact_s2.py` or
`tests/test_exact_sectors.py`: rounding a point to a denominator of 2⁴⁰ could move it across a component when two
components are closer than about 10⁻¹² (a wrong CERTIFIED); intervals were merged in the order of the claimed values, which
could misplace the lower end of a component (a wrong FAILED); (P3) was a property of the plan and is now checked in the
decision; the sector path did not check that H is Hermitian. On 23 December 2026: the functions accepted more claimed
values than vectors, or vectors with fewer rows than states, and then certified a statement about fewer values or a smaller
matrix (tests in `tests/test_statement_hypotheses.py`).

## 4 Computational verification

`docs/proofs/verify_exact_layer.py`; the references are exact or have 60 digits.

- A (Lemma 10): `exact_matrix` against operator matrices built at 60 digits by Kronecker products from
  ⟨m ± 1|S^±|m⟩ = √(S(S + 1) − m(m ± 1)) and the boson and fermion definitions, for random couplings.
- B (radii): `radius_exact` against the quotient formed with `fractions.Fraction`, and the distance to the nearest eigenvalue.
- C (Lemma 11): `inertia_exact` on random integer matrices, singular shifts and clustered levels included, against the exact
  number of eigenvalues below a rational point. That number comes from the characteristic polynomial (FLINT): all its roots
  are real, so by Descartes' rule the number of positive roots is the number of sign changes.
- D (Lemma 12): sector counts of spin, higher-spin and boson rings against the exact count of the whole space.
- E (Proposition 13): `certify_by_counts` for random spectra with degenerate and nearly degenerate levels (distances down to
  10⁻¹⁵), random intervals that contain an eigenvalue, and counts chosen anywhere in the range that Lemma 11 allows; (a) to
  (d) are checked against the spectrum, (d) by a bipartite matching.
- Negative controls: the point rounding and the merge order of the earlier version, the decision without (P3), a count
  without δ, and weights replaced by 1 for a spin 1.

## 5 Analytic cross-check

(i) *One spin 1.* D = diag(1, √2, 1) and S⁺ = √2(|1⟩⟨0| + |2⟩⟨1|) scale to entries 1 and 2: k + 1. The total
S⁺S⁻ + S⁻S⁺ is diagonal and unchanged.
(ii) *E = 0.* For exact factors δ = 0 and ν = N(g) for g not an eigenvalue, Sylvester's law itself.
(iii) *Two copies of one vector.* For levels 0, 1 and the claim (1, 1) with exact radii, C₁ = {1}, m₁ = 2. (P3) forces a point
below 1, where ν ≥ 1 > 0 = c: (d) gives FAILED. A count above 1 alone gives 2 = k and shows nothing.
(iv) *A cut multiplet.* For levels 0, 0 and the claim (0), the point above has ν = 2 > 1 and no component above it; (d) does
not apply, and indeed λ₁ ∈ I₁: INCONCLUSIVE.
(v) *Characters.* For a translation of order L the values are e^{2πij/L}, all in {±1, ±i} exactly for L ∈ {1, 2, 4}; for
other L only the momenta with 4j divisible by L are available, and the dimension check decides whether they suffice.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to ab7d1d7 (machine check:
docs/proofs/runs/verify_exact_layer_ab7d1d7.txt; independent re-derivation: VERDICTS.md row exact_layer, AGREES at
bb87e0a; further re-derivation: docs/proofs/independent/exact_layer.md, AGREES at ab7d1d7; machine-check exceptions:
Lemma 12 and the statement on exact radii have no negative control of their own; review: round 18; rests on: the
statements of the derivation documents that its content names, each of which has this status; remarks: all resolved
except the open conditions; open conditions: the integer and rational arithmetic of python-flint). Not a human check.
