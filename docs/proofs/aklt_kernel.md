# The kernel lemma for AKLT Hamiltonians on graphs with mixed spins

Derivation document in the D-59 format, for `docs/applications.md`, section 3, and `docs/theory.md`, section 8. The result
is the polynomial form of the valence-bond solid of Arovas, Auerbach and Haldane (1988) and of Kirillov and Korepin (1989);
the proof is written out here for arbitrary spins S_v with 2S_v ≥ deg(v).

## 1 Statement

Let Γ be a finite graph without loops and multiple edges. Vertex v carries a spin S_v > 0 with z_v := 2S_v ≥ deg_Γ(v). Let
P_e, for an edge e = uv, be the orthogonal projector onto total spin S_u + S_v of the pair, and H_Γ := Σ_e P_e.

A *VBS state* of Γ is built from z_v virtual spins 1/2 at every vertex: every edge takes one virtual spin at each of its two
ends and puts the pair into the singlet ↑↓ − ↓↑; the f_v := z_v − deg_Γ(v) remaining ones at v are in the state with β_v
spins down and the others up; finally the virtual spins at every vertex are projected onto their symmetric subspace, which
is the space of the spin S_v.

**Lemma K.** ker H_Γ is the span of the VBS states. The states for the different patterns β = (β_v), 0 ≤ β_v ≤ f_v, are
linearly independent, so dim ker H_Γ = ∏_v (z_v − deg_Γ(v) + 1).

**Lemma K′ (integer form).** Let D be the diagonal matrix with the entry ∏_v binom(z_v, k_v)^{1/2} at the basis state with
k_v virtual spins down at v. Up to one nonzero factor for the graph, the vector D⁻¹ψ of the VBS state ψ of the pattern β has at (k_v) the
entry ∏_v c_v/binom(z_v, k_v) times the number of singlet configurations with k_v − β_v down spins of edges at every v, each
counted with the sign (−1)^{number of edges with the down spin at the first end}, where c_v is the least common multiple of
the binom(z_v, k). It is an integer vector. D⁻¹H_ΓD is a rational matrix.

**Lemma N (nullity).** For an integer matrix M and a prime p the nullity of M over ℚ is at most the nullity of M mod p.

## 2 Proof

**Polynomials.** Let R be the polynomial ring over ℂ in the variables a_v, b_v, and R_z its subspace of polynomials that are
homogeneous of degree z_v in (a_v, b_v) for every v. The symmetric subspace of z spins 1/2 is isomorphic to the
homogeneous polynomials of degree z in (a, b), by the linear map that sends the symmetric projection of a product
x₁ ⊗ … ⊗ x_z to the product of the linear forms x_i, with ↑ ↦ a and ↓ ↦ b. The map is well defined and bijective: the
projection of a product state with k down spins depends on k only, is nonzero, and goes to a^{z−k}b^k. It commutes with
SU(2) acting on (a, b). So the space of the many-spin system is R_z as a representation of SU(2) at every vertex. The
inner product does not enter below, except in that P_e is the projector onto one isotypic component along the others, which
is a statement about the representation, since components of different total spin are orthogonal.

**One edge.** Let e = uv and ω_e := a_ub_v − b_ua_v. A matrix g acts on (a_u, b_u) and (a_v, b_v) alike and multiplies ω_e by det g,
so ω_e is invariant under SU(2). Let 𝒟 be the subspace of polynomials divisible by ω_e in the space 𝒱 of the pair. It is
invariant, and multiplication by ω_e is an isomorphism of representations from the polynomials of bidegree
(z_u − 1, z_v − 1) onto it. As V_S ⊗ V_{S′} contains each of the spins |S − S′|, …, S + S′ once, 𝒟 contains the spins
|S_u − S_v|, …, S_u + S_v − 1 once each, and these are all spins of 𝒱 other than S_u + S_v. Every component of 𝒱 has
multiplicity one, so 𝒟 is exactly their sum, which is the kernel of P_e. (For z_u, z_v ≥ 1, as holds for the ends of an edge.)
With spectator vertices the same holds in R_z: write a polynomial in a basis of monomials of the other variables; since ω_e
does not contain them, divisibility by ω_e is divisibility of every coefficient.

**All edges.** The P_e are positive semidefinite, so H_Γψ = 0 if and only if P_eψ = 0 for every e, that is if and only if
every ω_e divides ψ. ω_e is irreducible: a product of two polynomials that equals it would consist of two linear forms, but
ω_e is a quadratic form of rank 4 and a product of two linear forms has rank at most 2. For two different edges ω_e and ω_f are not
proportional, because they contain different variables. R is a unique factorization domain, so ψ is divisible by every
ω_e if and only if it is divisible by Ψ := ∏_e ω_e. Hence ker H_Γ = Ψ·R_f, f_v = z_v − deg_Γ(v).

**Identification.** The monomials ∏_v a_v^{f_v−β_v}b_v^{β_v} are a basis of R_f, and multiplication by Ψ is injective because
R has no zero divisors. Under the isomorphism above the polynomial Ψ∏_v a_v^{f_v−β_v}b_v^{β_v} is the VBS state of the pattern β:
the factor ω_e is the singlet of e, and multiplication at a vertex is the symmetric projection. This proves Lemma K, and
|{β}| = ∏(f_v + 1). ∎

**Lemma K′.** The normalised basis state of spin z/2 with k spins down is |k⟩ = binom(z, k)^{−1/2} times the sum of the
binom(z, k) product states with k down spins, so the symmetric projection of one such product state is binom(z, k)^{−1/2}|k⟩.
Expanding the singlets, ψ has at (k_v) the entry ∏_v binom(z_v, k_v)^{−1/2} times the signed number of configurations.
Multiplication by D⁻¹ gives ∏_v binom(z_v, k_v)⁻¹, and by ∏_v c_v an integer. In the basis scaled by D the matrices of
S^±_v and S^z_v are rational (Lemma 10 of `docs/proofs/exact_layer.md`), and P_e is a polynomial with rational
coefficients in S_u·S_v, whose eigenvalues are rational. ∎

**Lemma N.** A minor of M that is nonzero mod p is a nonzero integer, so the rank mod p is at most the rank over ℚ. ∎

## 3 Where the code implements it

| step | code |
|---|---|
| VBS states, Lemma K′ | `apps/aklt/graph.py`: `site_amp` (c_v/binom(z_v, k)), `site_weight`, `Graph` (refuses loops, multiple edges and deg(v) > z_v), `region_map` (signed sum over the singlet configurations), `slot_reduction` (one column per pattern β) |
| D⁻¹P_eD | `apps/aklt/kernel.py`: `_scaled_ops`, `scaled_pmax` (Lagrange polynomial in S_u·S_v that is 1 at total spin S_u + S_v and 0 at the others, rational arithmetic), `hamiltonian_region` |
| exact check of single graphs | `kernel_check`: H U = 0 in integers with an overflow test, the rank of the integer Gram matrix of U over ℚ, and Lemma N block by block in S^z (`nullity_mod_p`) |

`eta.py` uses Lemma K in one place: the ground space of a subgraph Hamiltonian is the range of the reduced VBS map. The code
assumes a graph without loops and multiple edges and z_v ≥ deg(v); `Graph` refuses every other one.

## 4 Computational verification

`docs/proofs/verify_aklt_kernel.py`, in exact integer and rational arithmetic, without use of the proof.

- K: for paths, cycles, stars and random connected graphs with 2 to 6 vertices and z_v up to 4, H_ΓU = 0, rank U = ∏(f_v + 1),
  and nullity(H_Γ mod p) = rank U, which with Lemma N gives dim ker H_Γ = ∏(f_v + 1).
- K′: the columns of `region_map` against the coefficients of the polynomial Ψ∏a^{f−β}b^β, expanded with a separate
  polynomial multiplication.
- P: D⁻¹P_eD is idempotent, has trace 2(S_u + S_v) + 1, commutes with the total S^z and S^±, and D P D⁻¹ is symmetric.
- Negative controls: one singlet with the sign + (a triplet), a missing edge, amplitudes without the binomials, and a double
  edge, for which the kernel is larger than the VBS space.

## 5 Analytic cross-check

(i) *Spin-1 chain.* An open chain of n ≥ 2 spins 1 has f = 1 at the two ends and 0 elsewhere: dimension 4; a ring has 1. These are
the values of Affleck, Kennedy, Lieb and Tasaki.
(ii) *Two spins 1/2 with an edge.* H = P₁, the kernel is the singlet, f = 0: dimension 1.
(iii) *A double edge.* With two edges between u and v the operator 2P_e has a kernel of dimension z_uz_v, while the VBS states
with two singlets span only (z_u − 1)(z_v − 1) dimensions. The hypothesis on multiple edges is needed; the step that fails is
that ω_e and ω_f are not proportional.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to ab7d1d7 (machine check:
docs/proofs/runs/verify_aklt_kernel_ab7d1d7.txt; independent re-derivation: VERDICTS.md row aklt_kernel, AGREES at
bb87e0a; further re-derivation: docs/proofs/independent/aklt_kernel.md, AGREES at ab7d1d7; machine-check exceptions:
the refusals of the graph constructor are exercised by the tests, not by the script; review: round 18; rests on: the
statements of the derivation documents that its content names, each of which has this status; remarks: all resolved
except the open conditions; open conditions: the integer and rational arithmetic of python-flint). Not a human check.
