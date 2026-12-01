# The S4 quantum-number bound and the Lemma 5 term, evaluated upward

Derivation document in the D-59 format (the six sections of `docs/proofs/`; `docs/theory.md`, section 10). Implements
`certify_ed/fp.py` (`mul_up`, `mul_down`, `div_up`, `gamma_dot_up`), `certify_ed/eigenspace.py`
(`quantum_number_bound`, used by `certify_quantum_numbers`) and the Lemma 5 term `theta_source_vs_contracted` of
`certify_ed/variational.py` (`certify_variational`).
**UNVERIFIED (D-12):** new mathematics of 2026-12-01; it is not checked by Sarang, and nothing below says it is.

**Context.** Statement S4 certifies the quantum numbers of a degenerate or nearly degenerate cluster. Proposition 7 of
`docs/theory.md` (section 4) gives, for [A, S] = 0 with eigenvalues q_j of S on the range of the spectral projector
P and the eigenvalues m_j of X^H S X,

    |m_j − q_j| ≤ 2s²‖S‖ + (2κ + κ²)(1 + η)‖S‖,    κ = (1 − η)^(−1/2) − 1,

with s ≥ ‖Q̂Q̂^H − P‖₂ (Theorem 6) and η ≥ ‖X^H X − I‖₂. `eigenspace.certify_quantum_numbers` adds a rounding term
rnd = γ_{w+n+4}‖S‖(1 + η)g + 10g²u‖S‖(1 + η) for the formation of M = X^H S X in floating point and for the
eigensolver applied to M (the second part an allowance for the backward error of LAPACK's symmetric eigensolver,
p(g)u‖M‖ with p(g) ≤ 10g², as in `davis_kahan.py`; an assumption, not proved here), and compares the sum with half
the lattice spacing of the labels. This document does not re-derive Proposition 7 or the rounding term; it is about
the evaluation of their sum in binary64.

Until 3.3.0 the sum was evaluated as `up(2 * s ** 2 * S + (2 * kappa + kappa ** 2) * (1 + eta) * S + rnd)` with
`kappa = 1 / sqrt(1 - eta) - 1` rounded to nearest. Review round 12b (finding F20-1, 28 November 2026) found two gaps:
the formula for κ cancels (for η below 2⁻⁵⁴ it gives κ = 0, while κ ≈ η/2, and in general it is short by a few u
in absolute terms, which a relative factor cannot cover), and the path of the κ term had seven operations, ten with
those of κ, among them a library power whose error has no established bound, under one `up`, whose factor 1 + 8u
covers about six roundings. No wrong bound was found: the allowance rnd carried
the shortfall, with a thin margin in the smallest case (g = n = 1: a shortfall up to about 3.5u‖S‖ against 16u‖S‖).
The review rounds of fix/cluster-square also noted the square `(xl - e) ** 2` in the denominator of the Lemma 5 term
of `variational.py`. Since
3.3.1.dev0 both are evaluated with one directed step per operation, and 2κ + κ² is formed as a quotient.

References: Theorem 1-fl (`docs/proofs/thm1_fp-accounting.md`) for the model of the floating-point environment,
Lemma 5 of E-05 (`docs/proofs/E-05_variational.md`), IEEE Std 754-2019 (sections 4.3 and 5.4), and N. J. Higham,
*Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002 (Lemma 3.1 for γ_n).

## 1 Statement

**Model (M-RN).** Binary64 arithmetic with rounding to nearest, ties to even, and gradual underflow (subnormal
numbers are produced and read, no flush to zero); +, −, ×, / and √ return the correctly rounded value of the exact
result (IEEE 754-2019, 5.4.1). `numpy.nextafter(x, ±∞)` returns the neighbour of x in the direction given (the
largest finite number Ω for nextafter(+∞, −∞), 2⁻¹⁰⁷⁴ for nextafter(0, +∞)), and NumPy's default handling of
floating-point exceptions is in force (overflow and underflow warn or pass; under `numpy.errstate(under="raise")` a
step from 0 raises). `fp.probe_float_environment` checks part of this at run time (the rounding direction, ties to
even, gradual underflow and subnormal operands); the correct rounding of × and / over the whole range and nextafter
are assumed from IEEE 754 and are not checked. Write F for the binary64 numbers with ±∞, succ and pred for nextafter
towards +∞ and −∞, and u = 2⁻⁵³.

**Lemma N (one step).** Let z be the exact real result of a + b, a − b, a · b or a / b (b ≠ 0) for finite binary64 a
and b, and ẑ ∈ F the result in (M-RN). Then pred(ẑ) ≤ z ≤ succ(ẑ) (the proof needs only that ẑ is one of the two
elements of F next to z, faithful rounding, which every IEEE rounding direction gives; gradual underflow is needed).
Hence `add_up`, `mul_up` and `div_up` return upper bounds and `add_down`, `sub_down` and `mul_down` lower bounds on
the exact results, including results that are subnormal, that underflow to zero and that overflow to ±∞.

**Lemma G (the constant).** For an integer n ≥ 1 let m = n (real arithmetic) or m = n + 4 (complex arithmetic) with
mu < 1/2. Then `gamma_dot_up(n, c)` = succ(fl(ν / d)) with ν = mu and d = pred(fl(1 − ν)), doubled for complex
arithmetic, is at least γ_m = mu/(1 − mu) (2γ_{n+4} for complex arithmetic), the constant of `gamma_dot`.

**Lemma Q (the κ term).** For binary64 η with 0 ≤ η < 1, q = succ(fl(η / pred(fl(1 − η)))) is finite and

    q ≥ η/(1 − η) = 2κ + κ²,    κ = (1 − η)^(−1/2) − 1.

**Lemma E (the bound).** Let s ≥ 0, 0 ≤ η < 1 and S ≥ 0 be binary64 numbers (S = ∞ allowed), g, n, w ≥ 1 integers
with g < 2²⁴ and (w + n + 8)u < 1/2, and c a flag for complex arithmetic. Then B = `quantum_number_bound(s, η, S, g,
n, w, c)` is +∞ or

    B ≥ E := 2s²S + η(1 + η)/(1 − η) · S + γ S(1 + η)g + 10g²u S(1 + η),

with γ the exact constant of Lemma G for w + n + 4. B = +∞ when the computed sum is not finite (a term overflowed,
or ∞ · 0 gave nan) or lies within eight ulps of Ω (the final guard overflows); for η outside [0, 1) or nan, B = +∞.
The final guard `up` of the code is not used in the account.

**Corollary S4.** If s ≥ ‖Q̂Q̂^H − P‖₂, η ≥ ‖X^H X − I‖₂ with η < 1, and S ≥ ‖S‖₂, then B is at least the right-hand
side of Proposition 7 at the exact quantities plus the rounding term rnd at the given bounds (the value the account
of the code assigns to it). `certify_quantum_numbers` passes S = `inf_norm_upper(S)` ≥ ‖S‖_∞ ≥ ‖S‖₂, and s and η of
the eigenspace certificate. That S is Hermitian (needed for ‖S‖₂ ≤ ‖S‖_∞ and for Proposition 7) and that an `S_norm`
given by the caller bounds ‖S‖₂ are hypotheses: the code checks neither.

**Lemma V (the Lemma 5 term).** Let r, x̄, x̲, e, H̄ and M be finite binary64 numbers with r, x̄, H̄, M ≥ 0 and e > 0
(an infinite or nan one gives +∞ or nan, which the record stores as +∞). e is the binary64 number that
`_contraction_error_upper` makes of the given contraction error ε: float(ε), exact for binary16, binary32 and binary64
values and integers below 2⁵³, stepped up once when it is below ε (a wider type, a Fraction, a large integer), so that
e ≥ ε; a nan, negative or non-numeric ε gives e = +∞, recorded with a note, and θ_d = +∞.
With d = pred(fl(x̲ − e)) and, when d > 0, den = pred(fl(d · d)), the code returns θ_d = up(succ(fl(N / den))),
N = succ(fl(succ(fl(succ(fl(2r · x̄)) · e)) + succ(fl(succ(fl(succ(fl(H̄ + M)) · e)) · e)))), when den > 0 and +∞
otherwise. Then θ_d = +∞ or

    θ_d ≥ (2 r x̄ e + (H̄ + M) e²) / (x̲ − e)²,

and x̲ > e whenever θ_d is finite. With r the stored residual radius, x̄ ≥ ‖ψ̂‖ ≥ x̲ (`norm2_upper`, `norm2_lower`),
e ≥ ‖ψ − ψ̂‖ (the contraction error), H̄ ≥ ‖H‖ and M ≥ |θ(ψ̂)| (the larger modulus of the ends of the Rayleigh
interval), the right-hand side is at least the bound of Lemma 5 of E-05, ( 2 r(ψ̂) ‖ψ̂‖ e + (‖H‖ + |θ(ψ̂)|) e² ) /
(‖ψ̂‖ − e)², so θ_d bounds |θ(ψ) − θ(ψ̂)| (r ≥ r(ψ̂), the residual radius of E-05, is used there).

## 2 Proof

**Lemma N.** If ẑ is finite and z > succ(ẑ), then succ(ẑ) is a finite binary64 number strictly between ẑ and z, so
|succ(ẑ) − z| < |ẑ − z|, and ẑ was not a nearest element of F to z; with ẑ = Ω and z > Ω, succ(ẑ) = +∞ ≥ z. Hence
z ≤ succ(ẑ), and pred(ẑ) ≤ z by the same argument on the other side. With gradual underflow the subnormal numbers
and ±0 belong to F, so the argument holds for results in the subnormal range and for results that round to ±0
(then |z| ≤ 2⁻¹⁰⁷⁵ and pred(ẑ) = −2⁻¹⁰⁷⁴ ≤ z ≤ 2⁻¹⁰⁷⁴ = succ(ẑ)). If ẑ = +∞, rounding to nearest overflowed, which
happens only for z ≥ Ω + ulp(Ω)/2 > Ω = pred(+∞), and succ(+∞) = +∞ ≥ z; ẑ = −∞ is symmetric. The six helpers apply
one step in the stated direction to the result of one IEEE operation. ∎

**Lemma G.** ν = m · 2⁻⁵³ is exact (m < 2⁵³ is an integer, scaling by a power of two, no underflow). ν < 1/2 gives
1 − ν > 1/2, so fl(1 − ν) ≥ 1/2 and d = pred(fl(1 − ν)) > 0; by Lemma N, d ≤ 1 − ν. Then ν/d ≥ ν/(1 − ν) = γ_m and,
by Lemma N, succ(fl(ν/d)) ≥ ν/d. Doubling is exact (a power of two; the value is far below Ω). ∎

**Lemma Q.** The largest binary64 number below 1 is 1 − 2⁻⁵³, so 1 − η ≥ 2⁻⁵³. For η ≥ 1/2 the difference 1 − η is
exact (Sterbenz), for η < 1/2 it exceeds 1/2; in both cases fl(1 − η) ≥ 2⁻⁵³ and d = pred(fl(1 − η)) ≥ 2⁻⁵³ − 2⁻¹⁰⁶
> 0, and d ≤ 1 − η by Lemma N. Since η ≥ 0, η/d ≥ η/(1 − η), and q ≥ η/d by Lemma N. q is finite because η/d < 2⁵⁴.
For the identity: (1 + κ)² = 1/(1 − η), so 2κ + κ² = (1 + κ)² − 1 = 1/(1 − η) − 1 = η/(1 − η). ∎

**Lemma E.** The code (section 3) returns +∞ for η outside [0, 1) and otherwise forms, in this order,
q (Lemma Q), ē = succ(fl(1 + η)), σ = succ(fl(s · s)), t_s = succ(fl(2σ · S)), t_k = succ(fl(succ(fl(q · ē)) · S)),
γ̄ = `gamma_dot_up(w + n + 4, c)`, r₁ = succ(fl(succ(fl(succ(fl(γ̄ · S)) · ē)) · g)), c₂ = 10 · g · g · u,
r₂ = succ(fl(succ(fl(c₂ · S)) · ē)), ρ = succ(fl(r₁ + r₂)), T = succ(fl(succ(fl(t_s + t_k)) + ρ)) and B = up(T),
replaced by +∞ when not finite. Every exact counterpart is non-negative, and x · y and x + y are non-decreasing in
each non-negative argument. By Lemma N each computed quantity is at least the exact operation applied to the computed
operands, and by induction over the order above it is at least the exact operation applied to the exact quantities:
ē ≥ 1 + η, σ ≥ s², t_s ≥ 2s²S, t_k ≥ (η/(1 − η))(1 + η)S (Lemma Q), γ̄ ≥ γ (Lemma G), r₁ ≥ γS(1 + η)g,
r₂ ≥ 10g²uS(1 + η), ρ ≥ r₁ + r₂ and T ≥ E. The doublings 2σ and the constant c₂ are exact (a power of two; an
integer 10g² < 2⁵³ formed by products of integers, scaled by 2⁻⁵³ without underflow), and g is exact. An
infinite operand propagates +∞, or nan through ∞ · 0, and both are mapped to +∞. Finally, for finite T ≥ 0,
up(T) = fl(T · (1 + 8u)) + 0 ≥ fl(T) = T by the monotonicity of rounding, so B ≥ T ≥ E. ∎

**Corollary S4.** E = R(s, η, S) + rnd(η, S) with R the right-hand side of Proposition 7 (2κ + κ² = η/(1 − η) by
the identity of Lemma Q). η ↦ η(1 + η)/(1 − η) is increasing on [0, 1), so R is non-decreasing in s, η and S, and for
the exact quantities s* ≤ s, η* ≤ η and ‖S‖₂ ≤ S, R(s*, η*, ‖S‖₂) + rnd(η, S) ≤ E ≤ B (Lemma E). For Hermitian S,
‖S‖₂ ≤ (‖S‖₁ ‖S‖_∞)^(1/2) = ‖S‖_∞. ∎

**Lemma V.** If d > 0 then x̲ − e ≥ d > 0 (Lemma N), so x̲ > e and (x̲ − e)² ≥ d² ≥ den by Lemma N (d · d is
non-negative); den > 0 is tested. The numerator N is at least 2 r x̄ e + (H̄ + M) e² by Lemma N and monotonicity, as
in Lemma E (2r is exact below Ω/2; above, 2r = +∞ and θ_d = +∞). Then N/den ≥ (2 r x̄ e + (H̄ + M) e²)/(x̲ − e)²,
succ(fl(N/den)) ≥ N/den by Lemma N, and up does not decrease a non-negative finite number. If d ≤ 0 or den ≤ 0 the
code returns +∞. For the last sentence: the right-hand side is non-decreasing in r, x̄, e, H̄ and M and non-increasing
in x̲ on x̲ > e; with r ≥ r(ψ̂) (the stored radius bounds the residual of ψ̂ at its Rayleigh quotient, E-05), e ≥ ε ≥
‖ψ − ψ̂‖ (Lemma V's conversion), x̄ ≥ ‖ψ̂‖, x̲ ≤ ‖ψ̂‖ (so ‖ψ̂‖ − e ≥ x̲ − e > 0, as Lemma 5 requires), H̄ ≥ ‖H‖ and M
≥ |θ(ψ̂)| it bounds the right-hand side of Lemma 5. ∎

## 3 Where the code implements it

| statement | code |
|---|---|
| Lemma N | `fp.add_up`, `add_down`, `sub_up`, `sub_down` (since 3.0), `fp.mul_up`, `mul_down`, `div_up` (3.3.1.dev0) |
| Lemma G | `fp.gamma_dot_up` |
| Lemma Q | `eigenspace.quantum_number_bound`, the line `q = div_up(eta, sub_down(1.0, eta))` |
| Lemma E | `eigenspace.quantum_number_bound` (the order of section 2); `certify_quantum_numbers` calls it with ec.sin_theta, ec.eta, `inf_norm_upper(S)`, g, n and the largest row count of S |
| Lemma V | `variational._contraction_error_upper` (e from the given error); `variational.certify_variational`, the block after `if e_up > 0` (`d = float(sub_down(xl, e))` to `dth = float(up(float(div_up(num, den))))`) |

`tests/test_s4_quantum_numbers_fp.py` checks the five statements in exact rational arithmetic on random and chosen
cases, and the conversion of an `np.float32`, a nan and a negative contraction error; `tests/test_e6_pins.py` writes
the evaluation of Lemma E out with `numpy.nextafter` and pins the library to it bit for bit (so that a mutant of any
step is seen); `tests/test_cluster_square.py` checks that `certify_quantum_numbers`, `quantum_number_bound` and
`certify_variational` contain no library power of a computed value.

## 4 Computational verification

`docs/proofs/verify_s4_quantum-numbers.py` checks every statement in exact rational arithmetic (`fractions.Fraction`,
no rounding in the checks) and runs four negative controls, each of which must be detected at least once. Run
`python docs/proofs/verify_s4_quantum-numbers.py --cases 200000 --seed 7` (Windows workstation, Python 3.11, NumPy
2.4.4; output in `docs/proofs/runs/s4_quantum-numbers.txt`):

* Lemma N: 200 000 random pairs of finite binary64 operands (both signs, subnormal and huge values, so that
  products and quotients underflow and overflow) for each of `mul_up`, `mul_down`, `div_up`, `add_up`, `add_down`
  and `sub_down`: 0 violations.
* Lemma G: 11 998 cases (n = 1 to 1 999 and 4 000 random n below 2⁵⁰, real and complex, those with mu < 1/2):
  `gamma_dot_up` ≥ γ_m and > `gamma_dot` in every case.
* Lemma Q: 20 037 values of η (chosen values near 0, 2⁻⁵⁴, 1/2 and 1 − 2⁻⁵³ with their successors, uniform and
  log-uniform down to 2⁻¹⁰⁷⁴): 0 violations; largest relative excess of q over η/(1 − η) 4.46u (η ≥ 2⁻¹⁰⁰⁰).
* Lemma E: 20 037 cases (η as for Lemma Q; s = 0 or log-uniform in [2⁻⁶⁰¹, 1); S log-uniform in [2⁻⁵⁰¹, 2⁵⁰⁰),
  every 101st near 2¹⁰²³; g ≤ 64, n < 10⁶, w ≤ n, real and complex; the first 40 the case g = n = w = 1, s = 0,
  S = 1): the library ≥ E or +∞ in every case (+∞ in 33, all near the top of the range); a replica of the evaluation
  equals the library bit for bit in every case; the replica without the final guard ≥ E, and without the guard and
  the rounding terms ≥ E₀ = 2s²S + η(1 + η)/(1 − η)S, in every case.
* Lemma V: 20 000 random arguments of the replica, with and without the final guard: 0 violations; the library on
  100 MPS trial states (eight sites, bond dimension 3, contraction errors raised to random values in [10⁻¹⁴, 10⁻¹])
  ≥ the exact expression and equal to the replica bit for bit in every case.
* Negative controls, all detected: (a) the product rounded to nearest without the step is below the exact product
  in 87 509 of 200 000 cases; (b) 2κ + κ² from κ = 1/√(1 − η) − 1 rounded to nearest is below η/(1 − η) in
  14 687 of 20 037 cases; (c) the 3.3.0 evaluation of the bound without its rounding terms and its guard is below E₀
  in 12 712 of 20 037 cases; (d) the 3.3.0 evaluation of the Lemma 5 term without its guard is below the exact value
  in 9 952 of 20 000 cases. Controls (c) and (d) remove terms that the 3.3.0 code had (rnd and the guard), so they
  show that those terms carried the account, not that the 3.3.0 bounds were wrong; no wrong 3.3.0 bound is known.

The independent re-derivation ran its own exact search (`docs/proofs/independent/adversarial_s4_quantum-numbers.py`,
output in `docs/proofs/runs/adversarial_s4_quantum-numbers.txt`): 1 709 512 exact checks inside the hypotheses, 0
violations, eight negative controls detected. Outside the hypotheses it found an `np.float32` contraction error for
which the 34eaf64 code formed x̲ − e in binary32 (θ_d below the right-hand side of Lemma V in 24 of 54 cases, 12 of
them below the Lemma 5 bound at the exact quantities) and a nan error that left no term in the record; both are
resolved by the conversion of Lemma V (`tests/test_s4_quantum_numbers_fp.py`).

## 5 Analytic cross-check

* The identity of Lemma Q, 2κ + κ² = η/(1 − η), agrees with the series κ = η/2 + 3η²/8 + O(η³): 2κ + κ² = η + η²
  + O(η³) = η/(1 − η) + O(η³). The quantity T* = s + η/(1 − η) of C-03 (`docs/theory.md`, section 10.1) has the same
  term.
* The relative excess of q over η/(1 − η) is at most about 6u to first order (u from rounding 1 − η, 2u from the step
  down, u from the quotient, 2u from the step up); the run measures the largest excess (section 4).
* E differs from the value the 3.3.0 code computed by a few ulps on ordinary arguments, so certificates on this path
  can change in their last bits; a label status changes only when the bound sits at half the lattice spacing.
* For g = n = w = 1, s = 0 and η = 2⁻⁶⁰ (the smallest case of round 12b) the κ term is η(1 + η)/(1 − η)S ≈ 2⁻⁶⁰S;
  the 3.3.0 code computed 0 for it, and the evaluation of Lemma E keeps it (`tests/test_s4_quantum_numbers_fp.py`,
  `test_kappa_rounded_to_nearest_loses_the_term_below_2_to_minus_54`).

## 6 Status

Derived on 2026-12-01; machine-checked (sampled, exact rational checks: 1 200 000 + 11 998 + 20 037 + 20 037 + 20 100
cases, 0 violations; four negative controls detected, section 4); independent re-derivation: done 2026-12-01 (written
before the original proof was read, not a human check; verdict GAP on Lemma V, AGREES-WITH-REMARKS on Lemmas N and E
and the corollary, AGREES on Lemmas G and Q, docs/proofs/independent/s4_quantum-numbers.md, docs/proofs/VERDICTS.md);
resolved 2026-12-01 by converting the contraction error upward before Lemma V (`_contraction_error_upper`; a nan,
negative or non-numeric error is recorded as inf with a note) and by the corrections of section 1 (the checks of the
probe named and the rest assumed, NumPy's default error handling, faithful rounding, the overflow of the guard, the
hypotheses of the corollary) and of the proof of Lemma V (r ≥ r(ψ̂), the overflow of 2r);
Sarang's check (D-12): pending. UNVERIFIED (D-12) until that check. Proposition 7 itself, the rounding term rnd and its
eigensolver allowance are outside this document and keep their status.
