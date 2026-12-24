# Appendix A: the model shift Δ (producer matrix → declared model)

Derivation document in the D-59 format. Notation: spec = the declared model (a `ModelSpec`: local spaces,
operator strings with their couplings as the binary64 numbers given); H_spec = the exact operator of the spec
on the basis `states` (n × n, Hermitian by hypothesis on the spec); H_ref = CERTIFY-ED's floating-point build
of it (`construct.build_bitwise`); H_p = the producer's stored matrix, H_h = (H_p + H_pᴴ)/2 its Hermitian part
(the operator S2–S4 certify); u = 2⁻⁵³, γ_k = ku/(1 − ku). For a matrix M, |M| is the entrywise modulus,
‖M‖_∞ = max_i Σ_j |M_ij|, ‖M‖₁ = ‖Mᴴ‖_∞.

## 1 Statement

**The builder.** Each entry of H_ref is formed as follows (`construct._apply_string`, `build_bitwise`, `_finalize`):
for every coupling (c, sites) of every term with operator string o₁ … o_L, and every choice of one component per
letter (`LocalSpace.shift_components`: S^x, S^y have two components, all other letters one), a *monomial* maps each
basis state s to a state s′ with amplitude t = c · f₁ ⋯ f_L, where f_ℓ is the local amplitude of letter ℓ at the digit
of its site in the state reached after the letters to its right have acted (the rightmost letter acts first; real, or
purely imaginary for S^y; exact for spin-½ and fermions, one rounding — a square root — for S ≥ 1 and bosons;
hypotheses on `LocalSpace`, see the correction below), times an exact sign (Jordan–Wigner). The computed amplitude is
t̂ = fl(⋯fl(fl(c·f̂_L)·f̂_{L−1})⋯f̂₁) with f̂_ℓ = fl(f_ℓ), the letters taken from the right
(`construct._apply_string`). The entry (s′, s) is the floating-point sum of the monomials that map s to s′ (`coo →
csr`, `sum_duplicates`, any order; that `_finalize` changes no entry otherwise, apart from dropping exact zeros and
the imaginary parts of a real spec, which are exactly ±0 where the build is finite, is a condition on its code, as in
the Leak paragraph of the correction), at most m := n_terms · 2^{L_max} of them, where L_max is the longest string. A
coupling whose monomial leaves `states` contributes to `leak`; the statements below assume leak = 0 (where S1 tests
it: the Leak paragraph of the correction below).

**Lemma A1 (entrywise builder error).** |H_ref − H_spec|_{ij} ≤ γ_{m+2L_max−1} (|H|_abs)_{ij}, where
(|H|_abs)_{ij} := Σ over the monomials mapping j to i of |t| (exact amplitudes). The same bound holds for
the *computed* `SpecOperator.abs_matvec` / `abs_rmatvec` sums up to a factor (1 ± γ_{m+2L_max−1}).

**Lemma A2 (symmetrisation).** For E := H_ref − H_spec and Ĥ := (H_ref + H_refᴴ)/2 (exact), ‖Ĥ − H_spec‖ ≤ ‖E‖ in
every unitarily invariant norm and entrywise |Ĥ − H_spec| ≤ (|E| + |Eᴴ|)/2. With one rounding per entry
(`construct.hermitian_part`), |fl(Ĥ) − H_spec|_{ij} ≤ γ_{m+2L_max} · max((|H|_abs)_{ij}, (|H|_abs)_{ji})
≤ γ_W · max((|H|_abs)_{ij}, (|H|_abs)_{ji}) with W := m + 2L_max + 2.

**Lemma A3 (norm bound).** For any matrix E, ‖E‖₂ ≤ √(‖E‖₁ ‖E‖_∞) ≤ max(‖E‖₁, ‖E‖_∞). Consequently
Δ_builder := γ_W √(r·c) ≥ ‖H_ref − H_spec‖₂ and ≥ ‖fl(Ĥ) − H_spec‖₂, where r := ‖|H|_abs‖_∞ (largest row sum) and
c := ‖|H|_abs‖₁ (largest column sum) — no symmetry of |H|_abs is assumed.

**Theorem A4 (the model shift).** Let S1 have certified H_p against H_ref (`matrix_difference` within
`product_tolerance`) and put D := H_h − H_ref. Then

    ‖H_h − H_spec‖₂ ≤ max(‖D‖₁, ‖D‖_∞) + Δ_builder =: Δ.

When the producer supplies no matrix (H_h := fl(Ĥ) or the matrix-free spec operator), Δ = Δ_builder (the path of `D-02_matrix-free.md`, whose radii contain the
rounding of the terms, records Δ = 0); for a
sector claim Δ_builder of the audit space is used.

**Theorem A5 (Weyl transfer).** (The operator applied term by term above `reference_max_dim` is not exactly Hermitian; S2 needs no symmetry of
it, since ‖(H_spec − μ)x‖ ≤ ‖(H_h − μ)x‖ + Δ‖x‖ and Theorem 1 is applied to H_spec.) H_h and H_spec are Hermitian with ‖H_h − H_spec‖₂ ≤ Δ, so |λ_j(H_spec) − λ_j(H_h)| ≤ Δ
for every j. Hence: (S2) an enclosure "some eigenvalue of H_h within r of μ" becomes "some eigenvalue of H_spec
within r + Δ of μ", and a matching of claimed values to distinct eigenvalues of H_h within r becomes one to
distinct eigenvalues of H_spec within r + Δ (compose with the sorted bijection j ↦ j); (S3) a count
#{λ(H_h) < σ − β} ≤ ν ≤ #{λ(H_h) ≤ σ + β} becomes #{λ(H_spec) < σ − β − Δ} ≤ ν ≤ #{λ(H_spec) ≤ σ + β + Δ}, i.e.
β → β + Δ; (S4) separations shrink by 2Δ. (The full S3 pairing is `docs/proofs/cor5_pairing.md`, Step 4.)

**Correction (2026-12-08), the model shift in any range.** Lemmas A1 to A3 as first written model
every rounding of the build as relative. A product that underflows has an absolute error of up to u_min in each
component (a component of modulus at most 2⁻¹⁰⁷⁵ is built as 0), the halving of `hermitian_part` is inexact for a
subnormal result, and `_builder_shift` formed √(fl(r·c)), which loses its relative accuracy when r·c is subnormal and
is 0 when it underflows (found in round 15b by the third independent re-derivation of `labels_underflow.md`). Lemmas
A1 to A3 hold as first written where no product or sum of the build, of `hermitian_part`, of the computed sums
(`abs_matvec`, `abs_rmatvec`) or of `_builder_shift` underflows or overflows (Lemma A3 uses the average form of the
first sentence of Lemma A2, applied to the majorant γ_W |H|_abs with ‖(A + Aᵀ)/2‖₂ ≤ ‖A‖₂ and the monotonicity |M| ≤ N
entrywise ⇒ ‖M‖₂ ≤ ‖N‖₂, not its display); Lemmas A1′ to A3′ below restate them for entries of any magnitude, and from
here on Δ_builder denotes the value that `_builder_shift` returns (Lemma A3′), which in branch (a) is the expression
of 3.3.1, bit for bit. Theorems A4 and A5 hold as stated with this Δ_builder. The arithmetic is the standard model
with gradual underflow: for a finite result fl(x ∘ y) = (x ∘ y)(1 + δ) + η, |δ| ≤ u, |η| ≤ u_min, η = 0 for additions
and subtractions (a subnormal sum is exact). Lemmas A1′ to A3′ assume finite couplings and a finite build, every
product and every sum of H_ref and of `hermitian_part` finite; where the build is not finite, Δ_builder = +∞.
`build_bitwise` and `SpecOperator` form the same products (both through `construct._apply_string`, and both keep
exactly the monomials with `ok & (amp != 0)`), so a product that overflows makes r̂ and ĉ infinite or nan (its
overflowing component is ±∞; NumPy's complex multiply, taken to be the plain formula, forms a nan from ∞ · 0 at the
next factor and nan components after it; `modulus_up` returns +∞ or nan for these, and `np.max` keeps a nan), and an
entry of H_ref, or a sum in `hermitian_part`, that overflows has a modulus of at least Ω/2 before its last rounding (Ω
the largest binary64 number), so that r̂ and ĉ exceed 2⁵¹²; in both cases fl(r̂ĉ) is not finite and branch (c)
applies. The couplings are checked to be finite in `certify` (the hash of the spec, below); where `_builder_shift` is
called otherwise they are a hypothesis. `fp.probe_float_environment` checks gradual underflow and round to nearest at
run time, and `certify`, where it assembles the certificate after it has formed the statements (that every return of
`certify` with statements passes there is a condition), makes every CERTIFIED statement but S6 (the exact recheck,
which uses no floating point) INCONCLUSIVE when a probe fails and withdraws the records formed with them (their evidence,
the enclosures, the Kato–Temple bounds, the gap and spectrum records and the exported arrays other than the claimed
values). `compose`, `variational` and `sweep` probe the arithmetic before they form anything and state nothing when a
probe fails. The directed steps used below (`add_up`,
`sub_down`, `mul_up`, `mul_down`, `div_up`, `upper_float` and `umin_term`, also across underflow and overflow, and
`up`, whose factor `fp._GUARD` = 1 + 8u covers one rounding of a normal result) are those of `s4_quantum-numbers.md`
(Lemmas N and C) and `labels_underflow.md` (Lemma A), and `modulus_up` that of `fp_modulus-up.md` (Lemma M),
`gamma(W)` rounds at most two operations and raises for W u ≥ 1/2 before either
branch, so that `_builder_shift` returns no value there and W u < 1/2 in both branches. The constants are
`fp.UNDERFLOW_THRESHOLD` = 2⁻⁹⁰⁰ and `certify._NORMAL_MIN` = 2⁻¹⁰²². The stored local amplitudes are taken to be
finite, real or purely imaginary (the real part exactly 0 for S^y), exact for spin ½ and fermions and rounded once (a
square root) for S ≥ 1 and bosons (hypotheses on `LocalSpace.shift_components`, as in the builder paragraph; a nan
amplitude could leave F too small or make it +∞), and `_apply_string` starts every monomial with the coupling and
multiplies by one local amplitude per letter, in the order of the builder paragraph (the rightmost letter first, at
the digit of the current state; the order does not matter for the bounds below, since F bounds every factor), so each
component of a product of the build is one real product, rounded once (NumPy's complex multiply adds an exact ±0).
Notation: u_min = 2⁻¹⁰⁷⁵ (half the smallest positive binary64 number); F ≥ the largest modulus of a stored local
amplitude of the spec's letters (taken with `fp.modulus_up`); ê := √2 u_min Σ_{k<L_max} (F(1 + u))^k; p_{ij} the
number of monomials mapping j to i; m = `spec.n_terms` · 2^{L_max}, where `ModelSpec.n_terms` is the number of
couplings of all terms (`sum(len(t.couplings) for t in self.terms)`).

**Hypothesis H (a Hermitian declared model).** H_spec = H_specᴴ; Lemma A2, Theorem A5 and the statements S2 to S4 rest
on it. It is tested on every path, at any dimension, from the terms of the spec alone (Lemma H1), before a statement
about the declared model is made: in S1 (`certify._hypothesis_failure`: the stored reference, the matrix-free paths and
the sector path), in `compose`, in `variational` and for the derivative operator of `sweep` (whose grid points go
through S1). A spec that is not Hermitian gives S1 FAILED with the evidence field `spec_not_hermitian`, or a refusal.

**Lemma H1 (exact test from the terms).** Let q be the local dimension, D = ⊗_v diag(√w_k) the scaling of
`LocalSpace.exact_weights`, and K = D⁻¹H_specD on the full space of N sites. Let 𝓑 be, for fermions, {I, P, E₁₀, E₀₁}
with P = diag(1, −1), and otherwise {I} ∪ {E_rc : (r, c) ≠ (0, 0)}, where E_rc = |r⟩⟨c|. The products ⊗_v B_v with
B_v ∈ 𝓑 are a basis of the operators on the full space, so K = Σ κ(B)·⊗B_v with unique coefficients κ(B). H_spec is
Hermitian if and only if for every B

    κ(B*) = conj(κ(B)) · ∏_{v : B_v = E_rc} w_r/w_c,

where B* replaces every E_rc by E_cr and keeps I and P. The coefficients are Gaussian rationals.
Let K^♯ have the entries (K^♯)_cr = conj(K_rc) w_r/w_c, for a single site and for the full space. (i) If the formal sum of the terms of K and of
−K^♯ is empty, where a term is a coefficient times single-site matrices, each divided by its first nonzero entry, identities are left out and equal
products are collected, then H_spec is Hermitian. (ii) In general H_spec is Hermitian if and only if that formal sum is the zero operator. (iii) Let the
sum be Σ_t a_t ⊗_v M_{t,v}; if at a site the products M_{t,1} ⊗ … ⊗ M_{t,v} are written as the rows of a matrix over t and that matrix is replaced by a maximal
set of linearly independent columns, whether the full sum vanishes does not change. If H_spec on the full
space is Hermitian, so is its restriction to every set of basis states.

**Lemma H2 (leak).** If no monomial with a nonzero coupling and nonzero local amplitudes maps a state of `states`
outside it, then ⟨s′|H_spec|s⟩ = 0 for s ∈ `states`, s′ ∉ `states`; with Hypothesis H, span(`states`) reduces H_spec and
every eigenvalue of the restriction is an eigenvalue of H_spec.

**Leak.** The statements assume leak = 0. `build_bitwise` reports a positive leak whenever a monomial with a nonzero
coupling and nonzero local amplitudes maps a state of `states` outside it, also when its computed amplitude or the
square of it underflows (then at least 2⁻¹⁰⁷⁴, as also when the sum of the squares is nan after an overflow). Where no
matrix is built (the matrix-free paths of S1, and `variational`), `declared.contributions_leave` applies the same test
to the same monomials. On the sector path and in `compose` the audit space is the full space, which no monomial leaves,
or a U(1) block, which `restrict_to_u1` returns only when its leak is 0 (that `u1_state_set`, `index_of` and
`_finalize` are correct is a condition). `sweep` tests the leak of its derivative operator and of every grid point.

**Lemma A1′ (entrywise builder error, any range).** |H_ref − H_spec|_{ij} ≤ γ_{m+2L_max−1}(|H|_abs)_{ij} +
(1 + γ_{m−1}) p_{ij} ê, and every row and every column of H_ref receives at most m monomials (Σ_j p_{ij} ≤ m,
Σ_i p_{ij} ≤ m). The computed sums r̂ = max(`abs_matvec(ones)`) and ĉ = max(`abs_rmatvec(ones)`) satisfy
r ≤ (r̂ + mê)/(1 − γ_{m+2L_max−1}) and c ≤ (ĉ + mê)/(1 − γ_{m+2L_max−1}).

**Lemma A2′ (symmetrisation, any range).** Under Hypothesis H, for fl(Ĥ) = `construct.hermitian_part`(H_ref), |fl(Ĥ) −
H_spec|_{ij} ≤ γ_{m+2L_max}((|H|_abs)_{ij} + (|H|_abs)_{ji})/2 + (1 + γ_m)(p_{ij} + p_{ji})ê/2 + √2 u_min, and so ≤
γ_{m+2L_max} max((|H|_abs)_{ij}, (|H|_abs)_{ji}) + (1 + γ_m)(p_{ij} + p_{ji})ê/2 + √2 u_min; the last term only for
the at most 2m entries of a row, and of a column, that receive a monomial in (i, j) or (j, i).

**Lemma A3′ (the builder shift, any range).** With X ≥ mê and E ≥ (1 + γ_{m+1})X + 2√2 m u_min, ‖H_ref − H_spec‖₂ ≤ B
and, under Hypothesis H, ‖fl(Ĥ) − H_spec‖₂ ≤ B, where B := γ_{m+2L_max}/(1 − γ_{m+2L_max−1}) · √(r̂ + X) · √(ĉ + X) +
E. `certify._builder_shift` returns a Δ_builder that bounds both norms, computing X and E upward
(`_builder_underflow_terms`); in branches (a) to (c) Δ_builder ≥ B, and in (d) Δ_builder = 0 equals them: (a) where
fl(r̂ĉ) is a normal number, X ≤ u·min(r̂, ĉ) and E ≤ u²√(r̂ĉ) (each right-hand side taken one step down), the
expression of 3.3.1, up(γ̂ √fl(r̂ĉ) / fl(1 − γ̂) · (1 + 4u)) with γ̂ = `gamma(W)`, bit for bit; (b) otherwise G √(r̂ +
X) √(ĉ + X) + E with G ≥ γ_W/(1 − γ_W) and every operation one step up, γ_W/(1 − γ_W) ≥ γ_{m+2L_max}/(1 −
γ_{m+2L_max−1}), a nan (from a nan X or E) returned as +∞; (c) where fl(r̂ĉ) is +∞ or nan, the expression of 3.3.1,
+∞, with a nan returned as +∞ (a nan is not a bound; 3.3.1 returned it); (d) a spec whose couplings are all 0, an
empty state set and a spec without terms (the test is on the couplings, not on r̂ĉ, which is 0 also when every
monomial underflows): Δ_builder = 0 (H_ref = H_spec = 0; H_spec has no part outside the couplings of its terms). X and
E are +∞ at least when the upward count m√2 Σ_{k<L_max} (F(1 + u))^k exceeds the binary64 range (before it is scaled
by u_min), and then, outside (d), Δ_builder = +∞ (a loss of use, not of soundness; no local space of the library comes
near it). `certify` refuses a spec with a non-finite coupling: `check_model_fidelity`, the first statement, hashes the
spec, and the canonical JSON of `spec.sha256` raises for a nan or an infinity (`ModelSpec.to_dict` writes the
couplings with `_coeff_to_json`, and `certify`, which forms S1 before it uses the model shift, does not catch the
exception; `tests/test_model_shift_underflow.py` checks that `certify` raises); there a nan reaches `_builder_shift`
only from an overflow inside the build (an infinite component and the nan that NumPy's complex multiply forms from
it). A spec with a non-finite coupling has no H_spec, and where it reaches `_builder_shift` otherwise the value bounds
nothing: it is +∞ when that coupling has a monomial mapping a state of `states` into `states`, and may be finite when
every monomial of that coupling vanishes on `states` or leaves it. Theorem A4 holds with this Δ_builder in any range,
and so do the uses of the model shift (S2 to S4, S8, E-05, Corollary 5, Theorem 8 Step 4, the sweep), which need Δ ≥
‖H_h − H_spec‖₂. Branch (a) never gives a value below 2⁻⁹⁰⁰ (there r̂ĉ ≥ 2⁻¹⁰²², so Δ_builder ≥ γ_W 2⁻⁵¹¹). `certify`
scans eps_shift, the model shift (with a sector audit up(e + model shift), at least the exact sum), for a claim whose
values and vectors are finite: a positive eps_shift below 2⁻⁹⁰⁰ is a finding of the scan of INT-01 (reason code
UNDERFLOW_RISK; with `underflow_check=False` its hypothesis is assumed). Then no statement whose status rests on the
shift is CERTIFIED: `certify` passes it to S2, and as eps_s3 (the model shift off the sector path, 0 on it) to S3, S4,
S7 and S8; each of these has a branch for the finding that makes it INCONCLUSIVE, and the branches before it (budget
gates, FP_GUARD_RANGE, NOT_CHECKED for an eigenvalue-only claim, a missing matrix, or a part not requested or too
large) and after it (reached when its condition on the enclosures or on the claim kind fails) do not certify either.
S1 records the shift and keeps its status. Conditions of this sentence: `_gate` never returns CERTIFIED,
`underflow_scan` reports every positive value below its threshold, and S6, the statements formed before the scan other
than S1, and the code after the statements are formed (among it the probe) set no status from the shift. Under a
finding S8 is not CERTIFIED and does not reach `degeneracy_counts`, to which it passes eps_s3 otherwise (it is
NOT_CHECKED for an eigenvalue-only claim and INCONCLUSIVE with enclosures). A claim with non-finite values or vectors
is not scanned; it gets no enclosure, and S2 and S3 are not CERTIFIED for it. Among the records formed with the shift,
the intervals of S7 (`intervals_from_enclosure`) and its truncated upper bound, the Kato-Temple bounds, the gap
records, which need S2 and S3 CERTIFIED and take the radii with the shift added upward, and the exported radii, which
are formed also under a finding, add it with `add_up` and `sub_down` (that the functions not shown with this appendix
do so is a condition); the shift terms of S4 are not part of this appendix, and that they are sound is a condition:
the growth of its cluster bounds with the shift is Lemma S of `thm6_projector.md`, and the labels rest on Corollary C12′ of `labels_underflow.md`; a model shift that is not finite
makes S1 INCONCLUSIVE where it would be CERTIFIED, and a shift that is not finite is exported as +∞ (section 3). The
accuracy test of S2 compares the sum of radius and shift, rounded to nearest, with the target, itself rounded to
nearest in the default case, so it can keep CERTIFIED where the exact sum exceeds the target by a rounding; it decides
only whether an enclosure meets the presumed accuracy, and the bound is the directed sum of the exported arrays (the
evidence holds radius and shift separately, and the summary prints them, or their rounded sum on the sector path). On
the sector path S2 to S4, S7 and S8 concern the producer's sector block; the accuracy test of S2 and the exported
radii include the shift to the full operator. `variational` scans the shift in the same way; in `compose` the
shift enters only through additions, which have no underflow error (`up` and `add_up` step them up).

## 2 Proof

**Lemma A1.** Fix a monomial with exact amplitude t = c f₁ ⋯ f_L (an exact sign is absorbed in one f). Each
f̂_ℓ = f_ℓ(1 + δ_ℓ), |δ_ℓ| ≤ u (one rounding when f_ℓ is irrational, δ_ℓ = 0 otherwise). Each multiplication
is complex × real or complex × purely-imaginary (the only amplitude types produced by `shift_components`): for
z = a + ib and real f, fl(z f) = (fl(af), fl(bf)) = (af(1 + δ′), bf(1 + δ″)), and |fl(zf) − zf|² = (δ′af)² + (δ″bf)²
≤ u²|zf|², so the product carries a relative error ≤ u in modulus; the same holds for a purely imaginary
factor (the components are swapped and one is negated, exactly). After L multiplications
t̂ = t Π_{ℓ}(1 + δ_ℓ)(1 + δ′_ℓ) with 2L factors, so |t̂ − t| ≤ γ_{2L}|t| (Higham 2002, Lemma 3.1: a product of k factors
(1 + δ_i), |δ_i| ≤ u, equals 1 + θ_k with |θ_k| ≤ γ_k). A floating-point sum of p complex terms in any order
satisfies fl(Σ t̂_k) = Σ t̂_k(1 + θ_k^{(p−1)}) with |θ_k^{(p−1)}| ≤ γ_{p−1} (Higham 2002, §4.2, eq. (4.4), applied
componentwise: complex addition rounds each component with relative error ≤ u, which is a relative error ≤ u
in modulus). With p ≤ m, the computed entry is Σ_k t_k(1 + θ_k^{(2L)})(1 + θ_k^{(p−1)}) = Σ_k t_k(1 + θ_k) with
|θ_k| ≤ γ_{2L+m−1} (Lemma 3.3 of Higham: (1 + θ_a)(1 + θ_b) = 1 + θ_{a+b}). The exact entry is Σ_k t_k, so the
error is ≤ γ_{m+2L−1} Σ_k |t_k| = γ_{m+2L−1}(|H|_abs)_{ij}. For L ≤ L_max, γ_{m+2L−1} ≤ γ_{m+2L_max−1}. The
`_finalize` steps (`sum_duplicates`, `eliminate_zeros`, taking the real part of a real spec whose imaginary
parts are exactly zero, sorting indices) add no rounding. The computed |H|_abs sums (`abs_matvec(ones)`,
`abs_rmatvec(ones)`) are sums of the |t̂_k| (|t̂_k| ≤ |t_k|(1 + γ_{2L}) and ≥ |t_k|(1 − γ_{2L})) with p − 1 roundings,
hence within a factor (1 ± γ_{m+2L_max−1}) of the exact sums (all terms non-negative, no cancellation). ∎

  *Erratum (10 Nov 2026, found by the Lean formalization, `FP.abs_sum_bounds_real` and `FP.abs_sum_bounds_complex`, docs/lean/ENCLOSURE.md).* For complex amplitudes `np.abs` of a computed amplitude is itself rounded, so the factor of the second sentence of Lemma A1 is (1 ± γ_{m+2L_max}), one index more than stated; for real amplitudes (1 ± γ_{m+2L_max−1}) holds as written. The code divides by `(1 - gamma(width))` with `width` = m + 2L_max + 2 (`certify._builder_shift`, `val = up(g * math.sqrt(row * col) / (1 - gamma(width)) * (1 + 4 * U))`, the expression of 3.3.1), which covers either index, so no computed bound changes.

**Lemma A2.** H_spec is Hermitian, so Ĥ − H_spec = (E + Eᴴ)/2 and ‖(E + Eᴴ)/2‖ ≤ (‖E‖ + ‖Eᴴ‖)/2 = ‖E‖ for a
unitarily invariant norm; entrywise |(E + Eᴴ)/2|_{ij} ≤ (|E_{ij}| + |E_{ji}|)/2. The rounding of
fl((H_ref,ij + conj(H_ref,ji))/2) is one operation (the division by 2 is exact): relative error ≤ u on an entry of
modulus ≤ ((|H|_abs)_{ij} + (|H|_abs)_{ji})/2 · (1 + γ_{m+2L_max−1}). Altogether
|fl(Ĥ) − H_spec|_{ij} ≤ (γ_{m+2L_max−1} + u(1 + γ_{m+2L_max−1})) · max((|H|_abs)_{ij}, (|H|_abs)_{ji})
≤ γ_{m+2L_max} · max(…) ≤ γ_W · max(…), using γ_a + u(1 + γ_a) ≤ γ_{a+1} (Higham Lemma 3.3) and W ≥ m + 2L_max. ∎

**Lemma A3.** ‖E‖₂² = λ_max(EᴴE) ≤ ‖EᴴE‖_∞ ≤ ‖Eᴴ‖_∞ ‖E‖_∞ = ‖E‖₁ ‖E‖_∞ (the spectral radius of a matrix is at
most any induced norm; ‖·‖_∞ is submultiplicative; ‖Eᴴ‖_∞ = ‖E‖₁); √(ab) ≤ max(a, b). With |E| ≤ γ_W |H|_abs
entrywise (Lemma A1), ‖E‖_∞ ≤ γ_W r and ‖E‖₁ ≤ γ_W c, so ‖E‖₂ ≤ γ_W √(rc). For the symmetrised
matrix: ‖fl(Ĥ) − H_spec‖₂ ≤ ‖Ĥ − H_spec‖₂ + ‖fl(Ĥ) − Ĥ‖₂ ≤ ‖E‖₂ + u(1 + γ)‖(|H|_abs + |H|_absᵀ)/2‖₂
≤ γ_{m+2L_max−1}√(rc) + u(1 + γ_{m+2L_max−1})√(rc) ≤ γ_W √(rc), since ‖(|H|_abs + |H|_absᵀ)/2‖₂ ≤ (‖|H|_abs‖₂ +
‖|H|_absᵀ‖₂)/2 = ‖|H|_abs‖₂ ≤ √(rc). ∎

**Theorem A4.** ‖H_h − H_spec‖₂ ≤ ‖H_h − H_ref‖₂ + ‖H_ref − H_spec‖₂ ≤ √(‖D‖₁‖D‖_∞) + Δ_builder ≤ max(‖D‖₁, ‖D‖_∞) +
Δ_builder by Lemma A3 twice. Without a producer matrix, H_h is fl(Ĥ) (D is not formed; Lemma A3's
symmetrised case) or the exact spec operator applied matrix-free (then the "operator" of S2 *is* H_spec up to
the rounding of its application, which is part of the Theorem 1 accounting, and Δ_builder is an upper
bound on nothing that is needed — it is still added, harmlessly). ∎

**Theorem A5.** Weyl's inequality (Horn–Johnson, *Matrix Analysis*, 2nd ed., Cor. 4.3.15). For S2: if
|λ_i(H_h) − μ| ≤ r then |λ_i(H_spec) − μ| ≤ r + Δ for the same index i, so an injection into distinct indices of
H_h is an injection into distinct indices of H_spec. For S3: λ_j(H_spec) < σ − β − Δ ⇒ λ_j(H_h) < σ − β, so the
count below σ − β − Δ for H_spec is ≤ the count below σ − β for H_h ≤ ν; and λ_j(H_h) ≤ σ + β ⇒
λ_j(H_spec) ≤ σ + β + Δ, so ν ≤ #{λ(H_spec) ≤ σ + β + Δ}. ∎

**Proofs of the correction of 2026-12-08.** Write a := m + 2L_max − 1, so that W = a + 3.

*Products.* A stored local amplitude f̂ is real or purely imaginary, so for z = x + iy the product z f̂ has the
components x f̂ and y f̂ up to an exact swap and sign: NumPy forms each component as one real product plus or minus a
product with an exact zero, which adds nothing (also under fused multiply-add, fma(p, q, ±0) = fl(pq)). Hence fl(z f̂)
= z f̂ (1 + δ_z) + η_z with |δ_z| ≤ u and |η_z| ≤ √2 u_min. Along a monomial, with the letters numbered in the order
in which they act, t̂_0 = c and t̂_ℓ = fl(t̂_{ℓ−1} f̂_ℓ), so

    t̂_L = c Π_ℓ f̂_ℓ (1 + δ_ℓ) + Σ_ℓ η_ℓ Π_{k>ℓ} f̂_k (1 + δ_k).

The first part is t(1 + θ_{2L}) with |θ_{2L}| ≤ γ_{2L} (Lemma A1, with the rounding of f̂ = fl(f)); the second has
modulus at most √2 u_min Σ_{ℓ=1}^{L} (F(1 + u))^{L−ℓ} ≤ ê, since |f̂_k| ≤ F. So |t̂ − t| ≤ γ_{2L}|t| + ê.

*Counts.* Every component of a letter (`shift_components`) moves the digit of its site by a fixed amount or keeps it,
and is injective on the digits where its amplitude is nonzero. A monomial whose stored amplitudes are nonzero at a
state therefore maps each state to at most one state and at most one state to each state; a monomial with a zero
amplitude contributes an exact 0 to the build and to the exact operator. With m monomials, Σ_i p_{ij} ≤ m and
Σ_j p_{ij} ≤ m.

*Lemma A1′.* Entry (i, j) of H_ref is the floating-point sum of the p := p_{ij} computed amplitudes t̂_k. Additions
have η = 0, so the sum is Σ_k t̂_k (1 + θ_k) with |θ_k| ≤ γ_{p−1} (Lemma A1), and with e_k := t̂_k − t_k(1 + θ_{2L})

    |H_ref,ij − H_spec,ij| ≤ Σ_k (|t_k| |(1 + θ_{2L})(1 + θ_k) − 1| + |e_k| (1 + γ_{p−1}))
                           ≤ γ_a (|H|_abs)_{ij} + (1 + γ_{m−1}) p ê.

`abs_matvec(ones)` sums upper moduli (`fp.modulus_up`) of the computed amplitudes, non-negative numbers added with η =
0, so its entry i, a sum of at most m terms, is at least (1 − γ_{m−1}) Σ_k |t̂_k| ≥ (1 − γ_{m−1})((1 − γ_{2L}) Σ_k |t_k| − m ê) ≥ (1 − γ_a) r_i −
m ê, where r_i is the exact row sum of |H|_abs. Taking the largest row, r ≤ (r̂ + mê)/(1 − γ_a); columns
(`abs_rmatvec`) likewise. ∎

*Lemma A2′.* Under Hypothesis H, Ĥ − H_spec = (E + Eᴴ)/2 with E = H_ref − H_spec. `hermitian_part` forms
fl((H_ref,ij + conj(H_ref,ji))/2): the addition carries a relative error ≤ u, the halving is exact unless a component
of the result is subnormal, and then errs by at most u_min in that component. So |fl(Ĥ)_{ij} − Ĥ_{ij}| ≤ u|Ĥ_{ij}| +
√2 u_min, the last term only where H_ref,ij or H_ref,ji is stored (elsewhere the entry is an exact 0), which is at
most Σ_j (p_{ij} + p_{ji}) ≤ 2m entries of row i, and as many of a column. With |Ĥ_{ij}| ≤ (|H_ref,ij| + |H_ref,ji|)/2
and |H_ref,ij| ≤ (1 + γ_a)(|H|_abs)_{ij} + (1 + γ_{m−1}) p_{ij} ê (Lemma A1′), the bound of Lemma A2′ follows from
γ_a + u(1 + γ_a) ≤ γ_{a+1} and (1 + u)(1 + γ_{m−1}) ≤ 1 + γ_m. ∎

*Lemma A3′.* For any matrix M, ‖M‖₂ ≤ ‖|M|‖₂, and 0 ≤ A ≤ B entrywise gives ‖A‖₂ ≤ ‖B‖₂. With P := (p_{ij}),
‖P‖₂ ≤ √(‖P‖₁‖P‖_∞) ≤ m (Lemma A3 and the counts), and ‖|H|_abs‖₂ ≤ √(rc). Lemma A1′ gives

    ‖H_ref − H_spec‖₂ ≤ γ_a √(rc) + (1 + γ_{m−1}) m ê,

and r ≤ (r̂ + X)/(1 − γ_a), c ≤ (ĉ + X)/(1 − γ_a), mê ≤ X, so this is at most γ_a/(1 − γ_a) · √(r̂ + X) · √(ĉ + X) + E ≤
B. For the symmetrised matrix, under Hypothesis H, ‖fl(Ĥ) − H_spec‖₂ ≤ ‖Ĥ − H_spec‖₂ + ‖fl(Ĥ) − Ĥ‖₂, where
‖Ĥ − H_spec‖₂ ≤ ‖E‖₂ (Lemma A2) and, by the proof of Lemma A2′, ‖fl(Ĥ) − Ĥ‖₂ ≤ u ‖|Ĥ|‖₂ + √2 u_min ‖S‖₂ with S the
0/1 matrix of the entries that may be subnormal, ‖S‖₂ ≤ √(‖S‖₁‖S‖_∞) ≤ 2m. The modulus term goes through the
symmetric part of a matrix, not through entrywise maxima: |Ĥ| ≤ (|H_ref| + |H_ref|ᵀ)/2 entrywise and ‖(M + Mᴴ)/2‖₂ ≤
‖M‖₂ for M = |H_ref|, so ‖|Ĥ|‖₂ ≤ ‖|H_ref|‖₂ ≤ (1 + γ_a)√(rc) + (1 + γ_{m−1}) m ê. Altogether

    ‖fl(Ĥ) − H_spec‖₂ ≤ γ_{a+1} √(rc) + (1 + γ_m) m ê + 2√2 m u_min ≤ B,

with √(rc) ≤ √(r̂ + X) √(ĉ + X)/(1 − γ_a). ∎

*The upward terms (`_builder_underflow_terms`).* F is at least the modulus of every stored amplitude (`modulus_up`);
`Fu = mul_up(F, 1 + 2u)` ≥ F(1 + u) (1 + 2u = 1 + 2⁻⁵² is exact); the loop keeps p ≥ Fu^k and forms geo ≥ Σ_{k<L_max}
Fu^k, one step up per operation (the last p is not used); √2 is taken one step up; `umin_term(count)` ≥ count · u_min
(`labels_underflow.md`, Lemma A), +∞ for an infinite or nan count. So X ≥ m√2 geo u_min ≥ mê. (m + 1)u and 1 − (m + 1)u
are exact, g1 = `div_up` ≥ γ_{m+1}, and E = `add_up(mul_up(X, add_up(1, g1)), umin_term(2m√2))` ≥ (1 + γ_{m+1})X +
2√2 m u_min.

*Branch (a).* Let P := r̂ĉ (exact) and g := `gamma(W)`. `gamma` rounds 1 − Wu and the quotient, so g ≥ γ_W(1 − u)² ≥
γ_{W−1} (multiplied by the positive denominators and divided by u, the difference of the two sides is (1 − Wu)(1 − 2Wu
+ Wu²) + Wu(1 − u)², positive for Wu < 1/2, where `gamma` returns). The expression of 3.3.1 rounds six times: fl(P),
which is a normal number here, so fl(P) ≥ P(1 − u); the square root; the product by g; fl(1 − g) ≤ (1 − g)(1 + u) in
the denominator; the quotient; the product by 1 + 4u. `up(x)` = fl(x(1 + 8u)) is a seventh rounding. Hence the value V
satisfies

    V ≥ √P · g/(1 − g) · (1 + 4u)(1 + 8u)(1 − u)^{5.5}/(1 + u) ≥ (1 + 2u) · γ_{W−1}/(1 − γ_{W−1}) · √P.

The guards give X ≤ u·min(r̂, ĉ) and E ≤ u²√P (`mul_down` is at or below the exact product, and the square root of
`mul_down(r̂, ĉ)` ≤ P, taken one step towards 0, is at most √P). So √(r̂ + X) √(ĉ + X) = √(P + X(r̂ + ĉ) + X²) ≤
√P (1 + u), and

    B ≤ √P (γ_{a+1}(1 + u)/(1 − γ_a) + u²) ≤ (1 + 2u) γ_{a+2}/(1 − γ_a) · √P ≤ V,

using γ_{a+2} ≥ γ_{a+1} + u, γ_{a+2}/(1 − γ_{a+2}) ≥ γ_{a+2}/(1 − γ_a) and W − 1 = a + 2. ∎

*Branch (b).* Wu and 1 − Wu are exact, `g_up` ≥ γ_W, G = `div_up(g_up, sub_down(1, g_up))` ≥ γ_W/(1 − γ_W); a square
root never underflows and is rounded to nearest, so one step up from fl(√(`add_up`(r̂, X))) is at least √(r̂ + X), and
likewise for ĉ; the value `add_up(mul_up(G, mul_up(s_r, s_c)), E)` is at least γ_W/(1 − γ_W) · √(r̂ + X) √(ĉ + X) + E ≥
B, since γ_W/(1 − γ_W) ≥ γ_{a+1}/(1 − γ_a). The directed steps bound also a product that underflows or overflows
(`fp.py`, the note before `mul_up`); an infinite or nan operand gives +∞ or nan (`nextafter` keeps both), and a nan is
returned as +∞. ∎

*Branches (c) and (d).* (c) fl(r̂ĉ) = +∞ makes g √fl(r̂ĉ) and `up` of it +∞; a nan gives nan, returned as +∞; +∞ bounds
every norm. (d) Python's `c == 0` holds for ±0.0, 0j and Fraction(0). Every exact monomial is then 0, and every computed
one is ±0 (the stored amplitudes are finite, so fl(c f̂_1) = ±0 and every later product is ±0); sums of signed zeros
are ±0 and the halving is exact. So H_ref = fl(Ĥ) = H_spec = 0 on every `states`, and both norms are 0. The leak is 0,
since `build_bitwise` counts leaving monomials with a nonzero coupling only. ∎

*Lemma H1.* For fermions I, P, E₁₀, E₀₁ are linearly independent 2 × 2 matrices, and otherwise I and the E_rc with
(r, c) ≠ (0, 0) are q² linearly independent matrices (E₀₀ = I − Σ_{k>0}E_kk); products of bases are a basis of the
tensor product. Every term of the spec is a product of single-site matrices, the sign strings of fermions being factors
P on other sites, so its expansion is a finite sum of such products, and κ is the sum over the terms. The entries of
D⁻¹oD are rational for every letter o (Lemma 10 of `exact_layer.md`), so κ(B) is a Gaussian rational. D is a product of
diagonal matrices: D(⊗B_v)D⁻¹ = ∏ √(w_r/w_c) ⊗B_v, the product over the sites with B_v = E_rc, since I and P commute with
D. So H_spec = Σ κ(B)σ(B)⊗B_v with σ(B) = ∏√(w_r/w_c) > 0 and σ(B*) = 1/σ(B), and H_specᴴ = Σ conj(κ(B))σ(B)⊗B*_v. The map
B ↦ B* is an involution of the basis. Comparing coefficients, H_spec = H_specᴴ if and only if κ(B*)σ(B*) = conj(κ(B))σ(B)
for every B, which is the stated condition because σ(B)² = ∏ w_r/w_c. A principal submatrix of a Hermitian matrix is
Hermitian. (i) and (ii): on one site (D o D⁻¹)ᴴ = D o^♯ D⁻¹ for o^♯ as defined, and D is a product over the sites, so H_specᴴ = D K^♯ D⁻¹ and K^♯ is the sum of the
terms with conjugated coefficients and factors M^♯; H_spec = H_specᴴ if and only if K − K^♯ = 0, and collecting equal products does not change
the operator. (iii) The rows of the matrix are the coordinates of the left products, so Σ_t a_t L_t ⊗ N_t = 0 if and only if Σ_t a_t A_{tc} N_t = 0 for
every column c; the dropped columns are linear combinations of the kept ones, with coefficients that do not depend on t, so the conditions for the kept columns imply the others. At the last site N_t = 1. ∎
The code tests (i) first; then κ, which names an operator; and (iii) in place of κ when an upper count of the products of the expansion, Σ Π (entries + q), exceeds 2²⁰. When the full operator is not Hermitian, its restriction to a proper subset can still be; that is decided
on the exact matrix up to `Options.exact_max_dim` states (D is real, diagonal and positive and (D⁻¹MD⁻¹)ᴴ = D⁻¹MᴴD⁻¹, so
H_spec = D⁻¹(W K)D⁻¹ is Hermitian if and only if W K is, which `is_hermitian_exact` tests entry by entry), and above that
dimension S1 is INCONCLUSIVE.

*Lemma H2.* The entry ⟨s′|H_spec|s⟩ is the sum of the monomials that map s to s′, and there is none. With H_spec =
H_specᴴ also ⟨s|H_spec|s′⟩ = 0, so H_spec is block diagonal for the decomposition span(`states`) ⊕ its complement. ∎

*The leak.* The stored amplitudes satisfy f̂ ≠ 0 exactly when f ≠ 0, so the flag `ok` of `construct._apply_string` marks
exactly the monomials with nonzero local amplitudes, whatever their computed product. `build_bitwise` raises the leak to
at least 2⁻¹⁰⁷⁴ when such a monomial with a nonzero coupling leaves `states`, and `contributions_leave` returns True. S1
is then FAILED, and no statement about the restriction of H_spec to span(`states`) is issued. (The test is on single
monomials: a set that is closed only because contributions cancel is refused.) ∎

## 3 Where the code implements it

`certify_ed/certify.py` (branch `fix/numerics-3.4`; the code is cited by function and variable names, not by line
numbers, since the file moves with every change).

| quantity | code | direction |
|---|---|---|
| m, L_max, W | `_builder_shift`: `max_len = max(len(t.op))`, `width = spec.n_terms * 2 ** max_len + 2 * max_len + 2` | W = m + 2L_max + 2 ≥ m + 2L_max (Lemma A2) with two spare roundings for `gamma()`'s own |
| r, c | `row = max(op.abs_matvec(ones))`, `col = max(op.abs_rmatvec(ones))` (`construct.SpecOperator`) | computed sums ≥ exact (1 − γ_{m+2L_max−1}) (Lemma A1); the division by `(1 - gamma(width))` restores an upper bound |
| Δ_builder | `up(g * sqrt(row * col) / (1 - gamma(width)) * (1 + 4 U))`, `g = gamma(width)` | six roundings covered by (1 + 4u)(1 + 8u); `gamma(width)` ≥ γ_W(1 − u)², absorbed by the two spare units of W (before this branch the factor was `(1 + gamma(width))`, which is ≥ 1/(1 − γ_{W−3}) only for Wu ≲ 10⁻⁸) |
| D, ‖D‖_∞, ‖D‖₁ | `Dm = (Hh - Href).tocsr()`; `inf_norm_upper(Dm)`, `inf_norm_upper(Dm.conj().T)` | the entrywise subtraction rounds once (relative u); `inf_norm_upper` = max row sum × (1 + γ_{width+1})(1 + 8u) covers the sum's γ_{width−1} and that u |
| Δ | `ev["model_shift_bound"] = up(max(inf_norm_upper(Dm), inf_norm_upper(Dm.conj().T.tocsr())) + ev["model_shift_bound"])` (`certify._check_model_fidelity`, the branch of a producer matrix within the tolerance) | one addition inside `up` |
| H_h | `certify()`: `op = (opm + opm.conj().T) / 2` when `opm` is not exactly Hermitian; `OperatorAdapter(op)` | S2–S4 concern H_h |
| no producer matrix | `op = Href` (then symmetrised by the same lines) or `SpecOperator`; `model_shift_bound = _builder_shift(spec, states)` | Lemma A2/A3 symmetrised case |
| sector claim | `H_full_ref = hermitian_part(H_full_ref)`; `_builder_shift(spec, st_u1 or None)` | Theorem 8 / Theorem 2 need a Hermitian full operator |
| S2 transfer | `eps_shift = model_shift`; `enc.radius.max() + eps_shift` (accuracy presumption), `add_up(enc.radius, eps_s3)` in the exported radii (INT-03) and in `gaps.py` | Theorem A5 (S2) |
| S3 transfer | `_certify_lowest(..., eps_shift)`: `rad = add_up(radius, eps_shift)`, `beta = add_up(r.beta, eps_shift)`; `_certify_window`, `_certify_window_vectorless` likewise | Theorem A5 (S3), outward rounding |
| compose | `m_build = max(_builder_shift(spec, st_a))` over audit spaces; `eps = up(rho + m_build + given_shift)`, `given_shift` ≥ the norm of the difference between a matrix from the caller and the reference, 0 without one | Theorem 8 Step 4 |

Rounding direction: Δ is rounded towards +∞ relative to ‖H_h − H_spec‖₂ at every step.

**Code of the correction of 2026-12-08** (commits 18e18f7 and 4af383a). X and E: `_builder_underflow_terms(spec, m,
max_len)`, with F from `modulus_up` of the stored amplitudes, `geo` by `add_up` and `mul_up`, and `umin_term`; every
operation is upward. Δ_builder: `_builder_shift` returns 0 when every coupling is 0 (branch (d)); it forms `rc = row *
col` and evaluates the expression of 3.3.1 when `rc` is not finite (c) or when `rc >= _NORMAL_MIN` and the two guards
hold (a); otherwise `G`, `s_r` and `s_c` one step up (b); a nan is returned as `math.inf`. Hypothesis H:
`declared.non_hermitian_part` (Lemma H1: `_letter_matrix`, `_site_factors`, `_formal_difference`, `_formal_sum_is_zero`, `_column_basis`, `_expand`, `_coefficients`, `EXPANSION_MAX`, in `Fraction` arithmetic),
called by `certify._spec_not_hermitian` for every path of S1, by `compose.certify_low_energy`,
`variational.certify_variational` and `sweep`. The leak: `construct.build_bitwise` sets `leaves` for a leaving
monomial with a nonzero coupling and nonzero amplitudes, and the leak is then at least 2⁻¹⁰⁷⁴;
`declared.contributions_leave` is the same test without a matrix. S1 is FAILED for a leaving contribution of any size
(`certify._hypothesis_failure`).

**A model shift that is not finite** (ruling of 2026-12-08): where S1 would be CERTIFIED, `check_model_fidelity` makes
it INCONCLUSIVE (reason code NONFINITE_BOUND; its summary says that the model shift is not finite, and the stored
shift is +∞, for a nan as well); a FAILED S1 keeps its status, and the statements then refer to the operator used, not
to the declared model. `certify` takes the shift as +∞ whenever S1 is INCONCLUSIVE with a shift that is not finite.
Outside a sector, S2 (whose accuracy test requires a finite shifted radius, also against a target +∞), S3, S4, S7 and
S8 (each with a branch for it) are then not CERTIFIED. On the sector path S3, S4, S7 and S8 take the shift 0 and
concern the producer's sector block (section 1), while S2 adds the sector lift shift, which contains the model shift,
and is not CERTIFIED; a sector lift shift that is not finite, a nan included, is taken as +∞. The exported radii are
then +∞, which `crossings.level_interval` refuses and from which the sweep forms no tube. S6, the exact re-check of
the spec, does not use the shift.

**What is rounded in the builder (`construct.py`, `localops.py`).** `shift_components`: `np.sqrt(S(S+1) − m(m±1))`
for spins (the argument is an exact dyadic number; one rounding of the root; exact for S = ½ where the roots
are 0 and 1), `np.sqrt(k + 1)`, `np.sqrt(k)` for bosons, exact entries for fermions, exact scalings by 2, ½, ∓i/2.
`_apply_string`: `amp = amp * factor`, one complex × (real or imaginary) multiplication per letter; the sign
`np.where(parity, −1, 1)` is exact. `build_bitwise`: `coo_matrix(...).tocsr()` sums duplicate (row, col) pairs
in floating point. `hermitian_part`: `(H + H.conj().T) / 2`, one rounding per entry. Nothing else rounds.

**Correction (2026-11-18), moduli of complex amplitudes.** The erratum of 10 Nov 2026 in
section 2 counts `np.abs` of a computed complex amplitude as one rounding. No bound on NumPy's complex absolute value
is established (2.47u measured on the reference host, `docs/proofs/fp_modulus-up.md`). Since 3.3.0.dev0 `construct.SpecOperator._apply`
takes the moduli from `fp.modulus_up` (≥ the modulus of the stored amplitude, Lemma M there), so the lower side used
by Lemma A3, computed |H|_abs sums ≥ (1 − γ_{m+2L_max−1}) times the exact ones, holds with the index of Lemma A1 as
first written. The upper side of "within a factor (1 ± …)" gains a factor (1 + 12u) for complex amplitudes; no
bound uses it (`_builder_shift` divides the computed sums by 1 − γ). The code's division by (1 − `gamma(width)`) does
not change.

## 4 Computational verification

`docs/proofs/verify_appA_model-shift.py`:

- N1 (exact rationals): random real matrices with rational entries: ‖E‖₂² (mpmath, 60 digits, from the exact
  rationals) ≤ ‖E‖₁ ‖E‖_∞ (exact Fractions) and `inf_norm_upper` ≥ the exact ∞-norm; complex matrices in mp;
- B1 (Lemma A1/A3, planted specs): spin-1 and boson chains with random non-dyadic couplings and strings of
  length 1–4 (including S^x S^y products, so that both two-component letters and imaginary factors occur):
  H_spec from `checker.exact_matrix` (the rational matrix K = D⁻¹HD, exact), H_ref from `build_bitwise`;
  entrywise |H_ref − H_spec| ≤ γ_{m+2L_max−1}|H|_abs (Fractions for the entries, |H|_abs from the exact monomials
  via mp), ‖H_ref − H_spec‖₂ (mp) ≤ `_builder_shift(spec)`; the same for `hermitian_part(H_ref)` (Lemma A2);
- W1 (Theorem A5): sorted eigenvalues of H_ref and of H_spec differ by at most `_builder_shift` (mp);
- D1 (Theorem A4): a planted producer matrix H_p = H_ref + P with P within `product_tolerance` (so that S1 is
  CERTIFIED), through `check_model_fidelity`: the reported `model_shift_bound` ≥ ‖H_h − H_spec‖₂ (mp); negative
  control: P beyond the tolerance → S1 FAILED (no shift is reported as a bound);
- adversarial: couplings 10^{±100} (scale), a spec with a single term, L_max = 4 strings, a boson chain with
  n_max = 4 (√k roundings), a coupling that is a huge integer (exact) next to one that is not.

Counts (run of 2026-11-03, `--cases 400 --seed 5`, 235 min wall on the Windows workstation, output in `docs/proofs/runs/appA_model-shift.txt`): N1 norm inequality / `inf_norm_upper` 100 random cases; B1 builder error (Lemmas A1-A3) 180 random + 363 adversarial; W1 Weyl transfer (Theorem A5) 47 random + 99 adversarial; D1 model shift Δ (Theorem A4) 59 random + 80 adversarial (1 skipped, hypothesis not met); 139 negative controls, all detected; 0 violations in every counter (386 random + 681 adversarial in total).

**Part U (correction of 2026-12-08; `--underflow-only` runs it alone).** U1: ‖H_ref − H_spec‖₂ and ‖fl(Ĥ) − H_spec‖₂
(mpmath, 60 digits, from the exact rationals of `checker.exact_matrix`) are at most `_builder_shift` for random specs
scaled by 2⁻ᵏ with k from 0 to 1074, for specs whose monomials all underflow, for mixed scales and on S^z sectors
(Lemma A3′); U2: where the first evaluation applies, the value is the expression of 3.3.1 bit for bit; U3: Lemma A1′
entrywise, with p_{ij} ≤ m; U4: Hypothesis H (specs that are not Hermitian make S1 FAILED, through the
terms of the spec, Lemma H1; Hermitian ones do not); U5: a leaving contribution that underflows makes S1 FAILED; U6: Theorem
A4 at a scale where r̂ĉ is subnormal. The negative controls, each to be detected: the expression of 3.3.1 in the
underflow range (the gap of round 15b), the second evaluation without E, the leak of 3.3.1 (the square root of the sum
of the squares of the nonzero computed amplitudes) and the test of Hypothesis H removed. X, which enters inside the
square roots, has no control of its own: its effect on the value is at most about γ_W X, far below E ≥ X. Branch (d)
and the mapping of a nan to +∞ are checked by `tests/test_model_shift_underflow.py`. The tolerance of the comparisons
is relative to the largest entry since 835f3e9; before, it was TOL(1 + scale), which made the comparisons at the scale
10⁻¹⁰⁰ vacuous.

Counts (run of 2026-12-08 at 835f3e9 from a clean worktree, `--underflow-only --cases 1000 --seed 7`, 817 s wall on
the Windows workstation, output in `docs/proofs/runs/appA_model-shift_U_r16.txt`): U1 1000 random + 10 adversarial;
U2 491 random + 2 adversarial; U3 1000 random + 10 adversarial; U4 12 random + 6 adversarial; U5 3 adversarial; U6 4
adversarial; 0 skipped; the four controls detected in 331, 34, 2 and 3 cases; 0 violations.

## 5 Analytic cross-check

(i) *Spin-½ Heisenberg with dyadic couplings.* All amplitudes are exact (0, 1, ½) and all monomial products
and sums are dyadic numbers of bounded size, so H_ref = H_spec exactly; Lemma A1's bound is then slack by its
whole value, and Δ_builder is a pure guard (it is still > 0, so every exported radius moves by one ulp — INT-03).

(ii) *A single monomial per entry (m = 1, L = 1, one irrational amplitude).* The entry is fl(c · fl(√a)) with two
roundings: exact error ≤ (2u + u²)|c√a| ≤ γ₂|c√a|; Lemma A1 gives γ_{m+2L−1} = γ₂ — tight.

(iii) *Diagonal E.* For a diagonal error matrix ‖E‖₂ = ‖E‖₁ = ‖E‖_∞ = max|E_ii|: Lemma A3 is an equality.

(iv) *Rank-one check of Lemma A3.* E = xyᴴ: ‖E‖₂ = ‖x‖₂‖y‖₂, ‖E‖_∞ = ‖x‖_∞‖y‖₁, ‖E‖₁ = ‖x‖₁‖y‖_∞, and
‖x‖₂² ≤ ‖x‖_∞‖x‖₁ gives ‖E‖₂² ≤ ‖E‖₁‖E‖_∞.

(v) *Weyl transfer, k = 1.* A single enclosure |λ − μ| ≤ r for H_h and ‖H_h − H_spec‖ ≤ Δ give, for the same
sorted index, |λ′ − μ| ≤ r + Δ: the statement of Theorem 1 for the declared model with the radius `add_up(r, Δ)`
reported since INT-03.

(vi) *A build that underflows (correction of 2026-12-08).* Spin ½, two sites, the single term S^x on site 0 with the
coupling 2⁻¹⁰⁷⁴: every exact entry is ±2⁻¹⁰⁷⁵, which rounds to 0 (to even), so H_ref = 0 while ‖H_ref − H_spec‖₂ =
‖H_spec‖₂ = 2⁻¹⁰⁷⁵. The computed row and column sums are 0, so the expression of 3.3.1 gives 0, which bounds nothing;
branch (b) gives 10 · 2⁻¹⁰⁷⁴ (X and E), and the scan of INT-01 makes S2 INCONCLUSIVE with reason code UNDERFLOW_RISK.
A spin-1 pair with couplings of size 10⁻²⁰⁰ shows the same in a milder form: 3.3.1 gave 0, the corrected value is
3.37 · 10⁻²¹⁵, and the exact error is 2.05 · 10⁻²¹⁶.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to d854f86 (machine check:
docs/proofs/runs/verify_appA_model-shift_d854f86.txt; independent re-derivation: VERDICTS.md row appA_model-shift,
AGREES-WITH-REMARKS at e2775d0; further re-derivation: docs/proofs/independent/appA_model-shift.md, GAP at bb87e0a;
further re-derivation: docs/proofs/independent/appA_model-shift.md, AGREES at ab7d1d7; further re-derivation:
docs/proofs/independent/appA_model-shift.md, AGREES at d854f86; machine-check exceptions: none; review: round 19; rests
on: the statements of the derivation documents that its content names, each of which has this status; remarks: all
resolved except the open conditions; open conditions: the correct rounding of the elementary operations of the builder;
that `u1_state_set`, `index_of` and `_finalize` list and find the states correctly). Not a human check.

Derived on 2026-10-30; machine-checked (386 random + 681 adversarial cases, 0 violations; run of 2026-11-03, `docs/proofs/runs/appA_model-shift.txt`); independent re-derivation: done 2026-10-30 (written before the original proof was read, not a human check; verdict AGREES-WITH-REMARKS, docs/proofs/VERDICTS.md).
Correction for complex moduli on 2026-11-18 (end of section 3).
Correction of 2026-12-08 (the model shift in any range, Hypothesis H, the leak; section 1):
machine-checked by part U of the verify script (run of 2026-12-08 at 835f3e9 from a clean worktree: 1000 random + 35
adversarial cases, four negative controls detected, 0 violations; `docs/proofs/runs/appA_model-shift_U_r16.txt`).
Second independent re-derivation (`docs/proofs/independent/appA_model-shift_r16.md`, from section 1 and the code at
18e18f7, with every statement and step that uses the model shift, before section 2 contained the proofs of the
correction; not a human check): AGREES-WITH-REMARKS, with a GAP outside the changed part (E-05 step (v), open item).
Its adversarial script (`docs/proofs/independent/adversarial_appA_model-shift_r16.py`, two recorded amendments: the
import of the module, and check B2′ for branch (d), which was added after the script was written) ran at 18e18f7 (80
cases, 0 violations) and at 835f3e9 (400 cases: 1 violation of check B2 before amendment 2, a spec whose couplings all
round to 0, where branch (d) returns the exact 0; 0 violations after it); its four controls were detected in every run
after the first, in which no check ran (`docs/proofs/runs/adversarial_appA_model-shift_r16*.txt`). Third independent
re-derivation (`docs/proofs/independent/appA_model-shift_r16b.md`, of the change 18e18f7..4af383a and the amended
statement, with every use of the model shift at Δ = +∞, 0 and below 2⁻⁹⁰⁰; not a human check): AGREES-WITH-REMARKS,
with one GAP in a consumer that predates the correction (the exported radii drop a shift that is not finite, open
item). What was done with the remarks of both is in `docs/proofs/VERDICTS.md`.
Section 1 of the correction was re-derived again after it was first committed (ca46740), and each amendment that
followed by a fresh re-derivation of the change with the code it names (fourth to fourteenth rounds,
`docs/proofs/independent/appA_model-shift_r16c.md` to `appA_model-shift_r16m.md`; not a human check). The fourth round
found two sentences that rested on code not shown (the reach of the arithmetic probe; which statements a model shift
below 2⁻⁹⁰⁰ stops); the rounds after it narrowed the wording, named conditions and open conditions, rewrote the
builder paragraph (the rightmost letter acts first, at the digit of the current state), and found conditions that
predate the branch (the leak is not tested on the paths without a stored reference and with a full reference supplied
by the caller; the records formed with the statements stay after a failed probe; the growth of the S4 cluster bounds
with the shift has no derivation document; open items). No round found an error in a bound, and no code changed after
4af383a; one test was added (`certify` refuses a spec with a non-finite coupling). The twelfth round:
AGREES-WITH-REMARKS; the thirteenth, on the amendment that followed it: GAP (the S4 sentence); the fourteenth, on the
text as it stands: AGREES-WITH-REMARKS (`docs/proofs/VERDICTS.md`).
Round 16b (ruling of 2026-12-08, e686152 to 46ed5dc): a model shift that is not finite makes S1 INCONCLUSIVE where it
would be CERTIFIED and is exported as +∞ (section 3), and Corollary S4′ of `labels_underflow.md` tests the commutation
for the declared model exactly up to `exact_max_dim` states. The fifteenth to eighteenth re-derivations
(`docs/proofs/independent/appA_model-shift_r16n.md` to `appA_model-shift_r16q.md`; not a human check), each on the
change with the code and then on the answers to the round before: GAP, GAP, AGREES-WITH-REMARKS, AGREES-WITH-REMARKS.
The answers changed the code once (a lift shift that is not finite is +∞; the comment and the label of S2; the note of
the commutation test), the tests (claims that split no multiplet, the reason code of each statement, a save and a
load) and the text (sections 1 and 3, Corollaries S4′ and C12′, the limitation of 3.4.0); no round found an error in a
bound (`docs/proofs/VERDICTS.md`).
