# E-07, C-12, C-13 Statements that rest on the sin Θ bound: approximate-symmetry labels, fidelities

Notation as in `docs/theory.md`: A Hermitian n × n; X (n × g) the claimed vectors of a cluster, η = ‖XᴴX − I‖₂ < 1,
X = Q̂M the polar decomposition (M = (XᴴX)^{1/2}, Q̂ᴴQ̂ = I; `docs/proofs/thm2_polar-factor.md`). P is the spectral projector
of A onto the g cluster eigenvalues, Q (n × g) an orthonormal basis of range P. ‖·‖₂ spectral norm, ‖·‖_F Frobenius,
‖·‖₁ trace norm. s ≥ ‖Q̂Q̂ᴴ − P‖₂ = ‖(I − P)Q̂‖₂ is the bound of Theorem 6 (`docs/proofs/thm6_projector.md`).

Until version 3.4.1 this document also held a second bound on ‖(I − P)Q̂‖₂ (its Proposition 1, with Lemmas 1, 1′ and 2),
‖R‖_F/(√(1 − η)(dist − w′)) with w′ ≥ 0. Theorem 6 now gives ‖R‖/(√(1 − η) dist), which is never larger, so that bound
is no longer used. The numbers of the other statements are kept.

## 1 Statement

**Lemma 3 (alignment).** With U the unitary polar factor of QᴴQ̂ and s ≥ sin θ_max, s < 1: ‖Q̂ − QU‖₂ ≤ s + s².

**Proposition 2 (C-12, approximate symmetry).** Let S be Hermitian with ‖[A, S]‖₂ ≤ c, let J be an interval that contains
the g cluster eigenvalues, and let every other eigenvalue of A have distance at least sep > 0 from J. Let
m₁ ≤ … ≤ m_g be the eigenvalues of the exact compression QᴴSQ and m̂₁ ≤ … ≤ m̂_g those of the Hermitian matrix XᴴSX. Then
(a) ‖(I − P)SP‖₂ ≤ c/sep, and for every i there is an eigenvalue q of S with |q − m_i| ≤ c/sep;
(b) |m̂_i − m_i| ≤ (2s + 2s² + η)‖S‖₂ for every i;
hence every m̂_i has an eigenvalue of S within D := (2s + 2s² + η)‖S‖₂ + c/sep (+ the rounding of the computed m̂_i). If D
is below half the spacing of a declared lattice of eigenvalues of S, the labels snap to it. The statement is conditional
on the recorded hypothesis ‖[A, S]‖₂ ≤ c; the code computes c from the stored matrices with a rounding bound (Lemma 5).
For an exact symmetry (c = rounding only) it recovers Proposition 7's conclusion with a first-order instead of
second-order geometric term.

**Proposition 3 (C-13, overlap of two certified eigenspaces).** For two clusters (P₁, X₁, s₁, η₁), (P₂, X₂, s₂, η₂)
of the same dimension g on the same space, with ‖X_iX_iᴴ − P_i‖₂ ≤ s_i + η_i (Theorem 6),

    |tr(P₁P₂) − tr(X₁X₁ᴴX₂X₂ᴴ)| ≤ g(s₁ + η₁) + g(1 + η₁)(s₂ + η₂),   tr(X₁X₁ᴴX₂X₂ᴴ) = ‖X₁ᴴX₂‖_F².

For g = 1, tr(P₁P₂) = |⟨ψ₁|ψ₂⟩|² is the fidelity of the two exact eigenvectors; for g > 1, tr(P₁P₂)/g ∈ [0, 1] is the
mean overlap of the two subspaces (basis independent).

**Lemma 5 (rounding).** (a) Commutator: for stored H, S and C = fl(fl(HS) − fl(SH)), |C − [H, S]| ≤ γ̇_{w_H+1}|H||S| +
γ̇_{w_S+1}|S||H| entrywise, and ‖[H,S]‖₂ ≤ ‖[H,S]‖_∞ (anti-Hermitian), bounded by the ∞-norm of |C| plus the entrywise
bound; the code returns a value at least this bound for normal products and, since 3.4.0.dev0, the bound of Lemma K of
`docs/proofs/labels_underflow.md` in any range (an additive term for the products that underflow; +∞ for H or S not
exactly Hermitian, a product that is not finite, or n > 2²⁶). (b) Labels: ‖fl(XᴴSX) − XᴴSX‖₂ ≤ γ̇_{w_S+n}‖X‖_F²‖S‖_∞ ≤
γ̇_{w_S+n} g(1+η)‖S‖_∞; eigvalsh's backward error is assumed ≤ 10g²u‖M‖ (LAPACK, recorded as an assumption as in
Proposition 7). (c) Fidelity: with Ĉ = fl(X₁ᴴX₂), e := γ̇_n‖X₁‖_F‖X₂‖_F ≥ ‖Ĉ − X₁ᴴX₂‖_F, |‖Ĉ‖_F² − ‖X₁ᴴX₂‖_F²| ≤
(2‖Ĉ‖_F + e)e, and the floating-point sum of the g² squared moduli adds ≤ γ_{g²+2}‖Ĉ‖_F².

**Complex data (Assumption C).** For complex data the constants γ̇ of `fp.gamma_dot` assume that the sparse and BLAS
kernels form and round each complex product before they add it (Assumption C of `docs/proofs/labels_underflow.md`); the
library does not check the order of evaluation, and a kernel that added the real products of different terms in one
running sum would need √2γ_{2m} for m terms instead.

## 2 Proof

**Lemma 3.** Let C = QᴴQ̂ (g × g) with polar factor U (unitary, since C is nonsingular: CᴴC = Q̂ᴴPQ̂ = I − Q̂ᴴ(I−P)Q̂
has eigenvalues in [1 − s², 1] because ‖Q̂ᴴ(I−P)Q̂‖₂ = ‖(I−P)Q̂‖₂² ≤ s² < 1). Q̂ − QU = (I − QQᴴ)Q̂ + Q(C − U).
‖(I − QQᴴ)Q̂‖₂ = ‖(I − P)Q̂‖₂ ≤ s. C − U = U((CᴴC)^{1/2} − I), so ‖C − U‖₂ = ‖(CᴴC)^{1/2} − I‖₂ ≤ 1 − √(1 − s²) ≤ s²
(for t ∈ [0, 1], 1 − √(1−t) ≤ t). Hence ‖Q̂ − QU‖₂ ≤ s + s². ∎

**Proposition 2.** (a) Let Z := (I − P)SP, λ₀ the midpoint and w the width of J. P commutes with A, so
(A − λ₀)Z − Z(A − λ₀) = (I − P)[A, S]P, of norm at most c. The columns of Z lie in the range of I − P, on which A − λ₀ has
eigenvalues of modulus at least sep + w/2, so ‖(A − λ₀)Z‖₂ ≥ (sep + w/2)‖Z‖₂; and Z = ZP, where (A − λ₀)P has norm at most
w/2, so ‖Z(A − λ₀)‖₂ ≤ (w/2)‖Z‖₂. Hence c ≥ (sep + w/2)‖Z‖₂ − (w/2)‖Z‖₂ = sep‖Z‖₂. Now let y be a unit eigenvector of QᴴSQ
with eigenvalue m and φ = Qy ∈ range P, ‖φ‖ = 1. Then PSφ = QQᴴSQy = mφ, so Sφ − mφ = (I − P)SPφ = Zφ has norm at most
c/sep, and Theorem 1 (the residual theorem, `docs/theory.md` §2) applied to the Hermitian S and the unit vector φ gives an
eigenvalue of S within that distance of m. (b) The eigenvalues of QᴴSQ equal those of UᴴQᴴSQU (unitary similarity). By Lemma 3, ‖Q̂ᴴSQ̂ − UᴴQᴴSQU‖₂ ≤ ‖Q̂ᴴS(Q̂
− QU)‖₂ + ‖(Q̂ − QU)ᴴSQU‖₂ ≤ 2‖S‖₂(s + s²) (‖Q̂‖₂ = ‖QU‖₂ = 1), so by Weyl |λ_i(Q̂ᴴSQ̂) − m_i| ≤ 2‖S‖₂(s + s²). Further
XᴴSX = M(Q̂ᴴSQ̂)M with M Hermitian positive definite, so by Ostrowski's theorem (Horn & Johnson Thm 4.5.9) λ_i(XᴴSX) =
θ_iλ_i(Q̂ᴴSQ̂) with θ_i ∈ [1−η, 1+η], whence |λ_i(XᴴSX) − λ_i(Q̂ᴴSQ̂)| ≤ η|λ_i(Q̂ᴴSQ̂)| ≤ η‖S‖₂. Adding: |m̂_i − m_i| ≤
(2s + 2s² + η)‖S‖₂. Lemma 3 needs s < 1; for s ≥ 1 the bound holds without it, since |λ_i(XᴴSX)| ≤ ‖X‖₂²‖S‖₂ ≤ (1 +
η)‖S‖₂ and |m_i| ≤ ‖S‖₂ give |m̂_i − m_i| ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂ (as in the proof of Corollary C12 of
`c12_labels.md`). The computed m̂_i differ from the exact λ_i(XᴴSX) by the rounding of Lemma 5 (b) (Weyl again).
Snapping: if every m̂_i is within D of an eigenvalue of S and D is less than half the minimal spacing of the declared
eigenvalue set, the nearest declared value is that eigenvalue. ∎

**Proposition 3.** tr(P₁P₂) − tr(X₁X₁ᴴX₂X₂ᴴ) = tr((P₁ − X₁X₁ᴴ)P₂) + tr(X₁X₁ᴴ(P₂ − X₂X₂ᴴ)). Hölder: |tr(AB)| ≤ ‖A‖₂‖B‖₁;
‖P₂‖₁ = g (orthogonal projector of rank g), ‖X₁X₁ᴴ‖₁ = tr(X₁ᴴX₁) ≤ g(1+η₁) (positive semidefinite; eigenvalues of
X₁ᴴX₁ in [1−η₁, 1+η₁]); the projector errors are ≤ s_i + η_i (Theorem 6: ‖XXᴴ − P‖₂ ≤ ‖Q̂Q̂ᴴ − P‖₂ + ‖Q̂(M² − I)Q̂ᴴ‖₂ ≤
s + η). tr(X₁X₁ᴴX₂X₂ᴴ) = tr((X₁ᴴX₂)(X₁ᴴX₂)ᴴ) = ‖X₁ᴴX₂‖_F² by cyclicity. For g = 1 and unit ψ_i, tr(ψ₁ψ₁ᴴψ₂ψ₂ᴴ) =
|⟨ψ₁|ψ₂⟩|². 0 ≤ tr(P₁P₂) = ‖P₁P₂‖_F² ≤ ‖P₁‖_F² = g gives the clipping. ∎

**Lemma 5.** (a) Standard model: each entry of fl(HS) is an inner product of ≤ w_H nonzero terms (error ≤
γ̇_{w_H}(|H||S|)_{ij}), likewise fl(SH), and the subtraction adds one rounding ≤ u|fl(HS) − fl(SH)|_{ij} ≤
u((|H||S|)_{ij}(1+γ̇) + (|S||H|)_{ij}(1+γ̇)): together ≤ γ̇_{w_H+1}|H||S| + γ̇_{w_S+1}|S||H| entrywise (γ̇_a + u(1 +
γ̇_a) ≤ γ̇_{a+1}). The computed absolute products underestimate the exact ones by at most a relative γ̇ (non-negative
terms), covered by the factor 1/(1 − γ̇). For anti-Hermitian C, ‖C‖₂ ≤ (‖C‖₁‖C‖_∞)^{1/2} = ‖C‖_∞, and the ∞-norm of
|C_exact| ≤ |C| + E is ≤ ‖|C| + E‖_∞. (b) fl(Xᴴ(SX)): two inner products of ≤ w_S and n terms. For real data their
errors γ_{w_S} and γ_n compose to at most γ_{w_S+n} ((1 + γ_a)(1 + γ_b) ≤ 1 + γ_{a+b}), so the entrywise error is ≤
γ_{w_S+n}(|X|ᵀ|S||X|)_{ij}. For complex data the constant 2γ_{m+4} of `gamma_dot` is an upper bound of √2γ_{m+1} under
Assumption C, and composing the two constants of `gamma_dot` directly would need the index w_S + n + 9 of γ; the count
is therefore made with the constant of Assumption C: √2γ_{w_S+1} and √2γ_{n+1} compose to at most √2γ_{w_S+n+3} ≤
γ̇_{w_S+n}, so the entrywise error is ≤ γ̇_{w_S+n}(|X|ᵀ|S||X|)_{ij} (review round 17b, reviewer C); ‖|X|ᵀ|S||X|‖_F ≤
‖|X|‖_F‖|S|‖₂‖|X|‖_F ≤ ‖X‖_F²‖S‖_∞ (‖|S|‖₂ ≤ ‖|S|‖_∞ = ‖S‖_∞ for Hermitian S); ‖X‖_F² = tr XᴴX ≤ g(1+η). The Hermitian
part adds ≤ u‖M̂‖_F, inside the index shift +4 used by the code: γ_{w_S+n} + u(1 + γ_{w_S+n}) ≤ γ_{w_S+n+4} for real
data, and √2γ_{w_S+n+3} + u(1 + γ_{w_S+n+3}) ≤ 2γ_{w_S+n+8} = γ̇_{w_S+n+4} for complex data. (c) |‖Ĉ‖² − ‖C‖²| = (‖Ĉ‖ +
‖C‖)|‖Ĉ‖ − ‖C‖| ≤ (2‖Ĉ‖ + e)e with ‖C‖ ≤ ‖Ĉ‖ + e and |‖Ĉ‖ − ‖C‖| ≤ ‖Ĉ − C‖_F ≤ e (Higham 2002, eq. (3.5) for the inner
products); the sum of g² squared moduli in floating point has relative error ≤ γ_{g²+1} plus the squaring, ≤ γ_{g²+2}.
∎

## 3 Where the code implements it

`certify_ed/davis_kahan.py` and the S4 loop of `certify_ed/certify.py`, function `certify`:

* Proposition 2 and Lemma 5 (a), (b): `commutator_bound` (since 3.4.0.dev0 every step upward, with the additive term
  `umin_term(2 w_H w_S (κ + 2))` for the products that underflow and +∞ for H or S not exactly Hermitian, a product
  that is not finite or n > 2²⁶: Lemma K of `docs/proofs/labels_underflow.md`); `approximate_symmetry_label`
  with the bound D of `symmetry_label_bound`: the arguments are converted outward and every operation takes one step outward
  (`docs/proofs/c12_labels.md`, Lemma D); the function also tests S = S^H exactly, refuses a given norm below the
  largest entry component and a commutator bound that is not a non-negative real number, scans S for underflow (Lemma F
  of `docs/proofs/labels_underflow.md`; the cluster vectors are no longer scanned) and checks that the computed M̂ is
  finite, and forms the rounding term with `inf_norm_upper(S)` (Corollary C12 there). `labels_hook` is called
  from the S4 loop of `certify.certify` with the matrix the statements refer to (`s4_ref`: the reference built from the
  spec when S1 certified the operator against the spec outside a sector (`declared`) or there is no producer operator,
  else the stored operator used for the bounds; since round 15 it bounds the commutator of `construct.hermitian_part`
  of it), `model_shift` = the ε₃ of S3 (`eps_s3`; since round 15b the term 2σ‖S‖₂ of Corollary C12′ of
  `docs/proofs/labels_underflow.md` when it is positive); sep is `ec.separation` = `sub_down(dist, eps)`, the distance from J = [a − ε, b + ε]
  (`J_c`, recorded with ε in the cluster record), which contains the cluster's eigenvalues by Theorem 2 and Lemma S of
  `thm6_projector.md`, to every other eigenvalue; without a stored matrix the record is NOT-CHECKED
  (NEEDS_MATRIX). Records live in `quantum_numbers[name]` with `approximate_symmetry: true` and
  `hypothesis.commutator_bound`.
* Proposition 3 and Lemma 5 (c): `certified_fidelity` (e, Ĉ's norm, rounding, projector term,
  bound with `add_up`; interval clipped to [0, g]); `fidelity_from_certificates` reads the stored
  eigenvectors and the S4 cluster records (`sin_theta_bound`, `eta`) of two certificates.

Rounding directions: every bound is rounded up (`up`, `add_up`, index shifts), sep down (`sub_down`).

**Correction (2026-11-18), complex moduli.** Lemma 5 (a) uses |H||S| and |C| with exact moduli,
and Lemma 5 (c) the floating-point sum of the squared moduli |Ĉ_ij|² = Re² + Im². The code formed (a) with
`numpy.abs`, whose error is not bounded (`docs/proofs/fp_modulus-up.md`), and (c) as `np.abs(C)**2`. Since 3.3.0.dev0 (a) uses
`fp.abs_up` (≥ the exact moduli, Lemma M there) and (c) forms Re² + Im², as Lemma 5 (c) states; this also settles the
remark of the independent re-derivation on (c) (VERDICTS.md). For real data the computed values are unchanged. No
constant changes.

The per-state interval of Proposition 3 divides the ends by g with one step outward (`div_down`, `div_up`), and the
printed intervals and bounds are rounded outward in decimal (`outward.text_interval`, `outward.text_up`).

The statements and the proof also rely on these functions and module-level constants of the package: `fp.U`,
`fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.div_up`, `fp.fro_upper`, `fp.gamma_dot`, `fp.gamma_dot_up`,
`fp.lower_float`, `fp.max_nnz_per_row`, `fp.mul_up`.

## 4 Computational verification

`docs/proofs/verify_E-07.py` (mpmath at 50 digits; comparison margin 10⁻⁴⁰). The parts keep their letters:

- D: Proposition 2 on random A and S with a planted commutator (S = a part that commutes with A + a perturbation of size
  10⁻⁶ to 10⁻¹): ‖(I − P)SP‖₂ ≤ c/sep with J the hull of the exact cluster eigenvalues, every eigenvalue of XᴴSX within D of
  an eigenvalue of S, and Lemma 3 on the same cases. Adversarial: the case A = diag(0, γ), S = c′σ_x, X = e₀, in which the
  deviation equals c/sep exactly, and a level of positive width (section 5, item 3), in which ‖(I − P)SP‖₂ = c/sep.
  Negative controls: c halved, and sep replaced by sep + w/2 (the distance from the midpoint of J).
- E: Proposition 3 with exact projectors of random subspaces, claimed vectors rotated by up to 0.5 rad and scaled.
- F: Lemma 5 (a), (c): the code's commutator bound against the exact ‖[H, S]‖_∞ of random sparse real and complex H, S
  (scales 10⁻³ to 10³); the fidelity value against the exact trace, within the rounding term.

Tests: `tests/test_davis_kahan.py` (on the 8-site Heisenberg ring: approximate-symmetry labels for the exact S^z_total, for
S^z_total + 10⁻³S^x₀ and with declared allowed values, which snap to the exact labels; the hypothesis c covers the exact
commutator norm; a 0.05 perturbation stays CERTIFIED with every label within D of an eigenvalue of S, a 0.6 perturbation is
INCONCLUSIVE; no reference matrix gives NOT-CHECKED; the fidelity of the ground states at J2 = 0 and 0.1 contains
|⟨ψ₁|ψ₂⟩|²; the overlap of the triplet subspaces contains tr(P₁P₂); 20 planted rotations; the separation used is that of the
recorded enclosure).

## 5 Analytic cross-check

1. *Exact symmetry.* c = 0 (rounding only), so Proposition 2 gives D = (2s + 2s² + η)‖S‖ + rounding. Proposition 7 gives the
   second-order term 2s²‖S‖ instead of 2s‖S‖: Proposition 2 is weaker for exact symmetries, as expected from a first-order
   argument, and is the only one available when c > 0.
2. *Attained for a point level.* A = diag(0, γ), S = c′σ_x: [A, S] = γc′(e₁e₀ᵀ − e₀e₁ᵀ), ‖[A, S]‖₂ = γc′; the exact
   eigenvector e₀ has label 0 and the eigenvalues of S are ±c′: the deviation is c′ = c/γ, so the bound (a) is attained.
3. *Attained for a level of positive width.* A = diag(0, w, w + d) with the level {0, w}, J = [0, w], sep = d, and
   S = c′(e₂e₁ᵀ + e₁e₂ᵀ): [A, S] = c′d(e₂e₁ᵀ − e₁e₂ᵀ), so c = c′d and ‖(I − P)SP‖₂ = c′ = c/sep. A bound with the larger
   distance sep + w/2 from the midpoint of J in place of sep would be wrong here. (Until version 3.4.1 the bound was
   (c + ‖S‖w/2)/(sep + w/2), a weighted mean of c/sep and ‖S‖, which is at least c/sep whenever c/sep ≤ ‖S‖.)
4. *Fidelity of identical states.* X₁ = X₂ exact eigenvectors (s = η = 0): F̂ = g, tr(P₁P₂) = g, bound = rounding
   only; for orthogonal subspaces F̂ = 0. The planted-rotation test covers intermediate angles, where
   tr(P₁P₂) − F̂ is first order in the rotations and the bound g(s₁ + η₁) + g(1 + η₁)(s₂ + η₂) is first order too.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to ab7d1d7 (machine check:
docs/proofs/runs/verify_E-07_ab7d1d7.txt; independent re-derivation: VERDICTS.md row E-07_davis_kahan, GAP at 404ced2;
further re-derivation: docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 036e388; further
re-derivation: docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 83b6907; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES at 92e94b3; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 218ff9c; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES-WITH-REMARKS at 24b72fa; further re-derivation:
docs/proofs/independent/E-07_davis_kahan.md, AGREES at ab7d1d7; machine-check exceptions: Lemma 1, Lemma 2 (i) and
(ii), Lemma 3, Proposition 2 (b), Proposition 3 and Lemma 5 (a) and (c) have no negative control; Lemma 5 (b) is not
exercised by the script; review: round 18; rests on: the statements of the derivation documents that its content names,
each of which has this status; remarks: all resolved except the open conditions; open conditions: the eigensolver
allowance (LAPACK); the norm of S and a commutator bound, when the caller gives them; Assumption C for complex data
(the order of evaluation of the sparse and BLAS kernels, which the library does not check)). Not a human check.

Derived on 2026-10-30; machine-checked (529 random + 24 adversarial cases, 0 violations; both negative
controls detected 20/20); independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict GAP, docs/proofs/VERDICTS.md).
Correction for complex moduli on 2026-11-18 (end of section 3).
Completion on 2026-12-03: Lemma 1′ and the model shift in Proposition 1, the GAP of the independent re-derivation
(sections 1, 2, 4, 5); re-derivation of the completion: done 2026-12-08 (written before the completed
proof was read, not a human check; Lemma 1′ AGREES, Proposition 1 with the model shift AGREES-WITH-REMARKS (observations
at subnormal and overflow magnitudes), the GAP resolved; docs/proofs/independent/E-07_davis_kahan.md, last section; run
docs/proofs/runs/adversarial_completions_e04_e05_e07.txt).
Review round 17 (2026-12-08): the statement text of `sin_theta_davis_kahan` names the spectral-norm form of Lemma 1′
when σ > 0 (section 3; `tests/test_davis_kahan.py`); the line numbers of section 3 follow the code (five ranges
of its second and third bullets kept the numbers of the other side of the merge 3cd2d34 until review round 17b).

Review round 17, further re-derivation (2026-12-08): every product and the quotient of Proposition 1 take one step
outward in the code (06d6731, with a test; section 3 at 92e94b3), after the script of the re-derivation at 83b6907
found the bound 0.0 where s_DK lies below the subnormal range; re-derived at 92e94b3 (AGREES).
