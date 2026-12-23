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

**Model (M-RN).** Binary64 arithmetic with rounding to nearest, ties to even, and gradual underflow (subnormal numbers
are produced and read, no flush to zero); +, −, ×, / and √ return the correctly rounded value of the exact result
(IEEE 754-2019, 5.4.1). `numpy.nextafter(x, ±∞)` returns the neighbour of x in the direction given (the largest finite
number Ω for nextafter(+∞, −∞), 2⁻¹⁰⁷⁴ for nextafter(0, +∞)), and NumPy's default handling of floating-point exceptions
is in force (overflow and underflow warn or pass; under `numpy.errstate(under="raise")` a step from 0 raises, except the
one step of `fp.upper_float`, which runs with overflow and underflow ignored). `fp.probe_float_environment` checks part
of this at run time (the rounding direction, ties to even, gradual underflow and subnormal operands); the correct
rounding of × and / over the whole range and nextafter are assumed from IEEE 754 and are not checked. Write F for the
binary64 numbers with ±∞, succ and pred for nextafter towards +∞ and −∞, and u = 2⁻⁵³.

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

**Lemma C (the conversion).** For a real number x given as a Python int, float, Fraction or Decimal, a NumPy integer or
floating scalar, or a 0-d array, `fp.upper_float(x)` returns (f, True) with f the least binary64 number ≥ x (so f = x
when x is a binary64 number, binary16 and binary32 values included), or f = +∞ above the binary64 range, or f = −Ω, the
most negative finite binary64 number, below −Ω; for nan, a bool, a NumPy duration or date, a string, a complex value or
any other object it returns (+∞, False), and with `nonnegative=True` also for x < 0 (tested on the exact value of x,
before the conversion to binary64). An infinite float or Decimal x gives (x, True), the least binary64 value ≥ x (with
`nonnegative=True`, −∞ is refused). A `numbers.Real` of another type is converted by its own float() and compared with
the result by its own comparison; Lemma C claims nothing for such types (wording added on 2026-12-03).

**Lemma E (the bound).** Let s, η, S and S_r be real numbers (S = ∞ and S_r = ∞ allowed), g, n, w ≥ 1 integers with
g < 2²⁴ and (w + n + 8)u < 1/2, and c a flag for complex arithmetic. Then B = `quantum_number_bound(s, η, S, g, n, w,
c, S_round=S_r)` (S_r = S when it is not given) is +∞ or

    B ≥ E := 2s²S + η(1 + η)/(1 − η) · S + γ S_r(1 + η)g + 10g²u S_r(1 + η),

with γ the exact constant of Lemma G for w + n + 4 (γ_{w+n+4} for real arithmetic, 2γ_{w+n+8} for complex arithmetic).
The arguments are first converted by Lemma C with the sign test; B = +∞ when a conversion fails, when s, η, S or S_r
is negative, when η is outside [0, 1), when the computed sum is not finite (a term overflowed, or ∞ · 0 gave nan) or
when it lies within eight ulps of Ω (the final guard overflows). The final guard `up` of the code is not used in the
account.

**Corollary S4.** If s ≥ ‖Q̂Q̂^H − P‖₂, η ≥ ‖X^H X − I‖₂ with η < 1, S ≥ ‖S‖₂ and S_r ≥ ‖S‖_∞, S Hermitian and
c set for complex vectors or a complex S, then B is at least the right-hand side of Proposition 7 at the exact
quantities plus the rounding term rnd at the given bounds (the value the account of the code assigns to it; its
derivation, E-07, uses ‖S‖_∞). `certify_quantum_numbers` checks that S equals S^H exactly (otherwise NOT-CERTIFIED),
sets c from the vectors and S, passes S_r = `inf_norm_upper(S)` ≥ ‖S‖_∞, and S = S_r or a norm given by the caller,
which it records and refuses (NOT-CERTIFIED) when it fails Lemma C, is negative, or is below the largest component of
an entry of S (a lower bound on ‖S‖₂). That a given norm bounds ‖S‖₂ remains a hypothesis; it is recorded
(`S_norm_bound`, `S_norm_given`, and `S_inf_norm_bound` for the rounding term). The rounding term covers the formation
of M when every nonzero entry of S has components 0 or at least 2⁻⁹⁰⁰ in modulus and the computed M̂ is finite, for
cluster vectors of any magnitude (Lemma F and Corollary S4′ of `docs/proofs/labels_underflow.md`, 2026-12-03, with
Assumption C there for complex data; they replace the no-underflow hypothesis INT-01 that the independent
re-derivation of `docs/proofs/c12_labels.md` found necessary on 2026-12-02), and its eigensolver part is the allowance
10g²u(1 + η)S_r assumed for LAPACK; `certify_quantum_numbers` checks the condition by `fp.underflow_scan` of S (a
nonzero entry below 2⁻⁹⁰⁰ makes the record INCONCLUSIVE with reason code UNDERFLOW_RISK; `underflow_check=False`
assumes it) and by the finiteness of M̂ (INCONCLUSIVE otherwise), records a bound that is not finite as INCONCLUSIVE,
and decides the labels in exact rational arithmetic (Lemma X there).

*A rounded build of S.* When the statement is about a Hermitian S₀ and S is a stored build of it with ‖S − S₀‖₂ ≤ ε_S (total spin: the Casimir
operator, whose build has the bound `certify._builder_shift`), `quantum_number_bound` takes ‖S‖ + ε_S for ‖S₀‖ and adds (1 + η)ε_S, since
‖Xᴴ(S − S₀)X‖ ≤ ‖X‖²ε_S ≤ (1 + η)ε_S and Weyl's inequality moves the sorted eigenvalues by at most that.

**Lemma V (the Lemma 5 term).** Let r, x̄, x̲, e, H̄ and M be finite binary64 numbers with r, x̄, H̄, M ≥ 0 and e > 0
(an infinite or nan one gives +∞ or nan, which the record stores as +∞). e is the binary64 number that
`_contraction_error_upper` makes of the given contraction error ε by Lemma C with the sign test, so that e ≥ ε (e = ε
for a binary16, binary32 or binary64 value); an ε that Lemma C refuses or that is negative gives e = +∞, recorded with
a note, and θ_d = +∞. With d = pred(fl(x̲ − e)) and, when d > 0, den = pred(fl(d · d)), the code returns θ_d =
up(succ(fl(N / den))), N = succ(fl(succ(fl(succ(fl(2r · x̄)) · e)) + succ(fl(succ(fl(succ(fl(H̄ + M)) · e)) · e)))),
when den > 0 and +∞ otherwise (2r is formed exactly, or is +∞ when r ≥ 2¹⁰²³, and then θ_d = +∞). Then θ_d = +∞ or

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

**Lemma C.** A 0-d array is replaced by its element, a NumPy integer by the Python integer of the same value and a
finite Decimal by the Fraction of the same value (all exact); the sign test, when asked for, is an exact comparison
of that value with 0. float(x) is exact for a binary64 value and for integers below 2⁵³; otherwise it is the binary64
number nearest to x or raises OverflowError (then x lies beyond the binary64 range, and +∞ is returned for x > 0,
−Ω for x < 0). Python compares a float with an int or a Fraction exactly, and NumPy compares a float with a wider
NumPy float in the wider type, which holds every binary64 number; so the test f < x is exact. If f ≥ x, f is the
nearest binary64 number and lies above x, so no binary64 number lies in [x, f); if f < x, succ(f) is the next binary64
number, ≥ x because f was nearest. A nonzero finite Decimal with adjusted exponent a has 10^a ≤ |x| < 10^(a+1) and
its sign in its sign bit; for a > 308, |x| ≥ 10³⁰⁹ > Ω, and +∞ (x > 0) or −Ω (x < 0) is returned without the
Fraction, for a < −324, |x| < 10⁻³²⁴ < 2⁻¹⁰⁷⁴, and 2⁻¹⁰⁷⁴ (x > 0) or −0 (x < 0) is returned; in each case this is
the least binary64 number ≥ x, as the conversion would give, and the sign test is the sign bit of a nonzero value.
The other types are refused before any conversion. ∎

**Lemma E.** The code (section 3) converts s, η, S and S_r by Lemma C (so each converted value is at least the given
one), returns +∞ in the cases of the statement, and otherwise forms, in this order,
q (Lemma Q), ē = succ(fl(1 + η)), σ = succ(fl(s · s)), t_s = succ(fl(2σ · S)), t_k = succ(fl(succ(fl(q · ē)) · S)),
γ̄ = `gamma_dot_up(w + n + 4, c)`, r₁ = succ(fl(succ(fl(succ(fl(γ̄ · S_r)) · ē)) · g)), c₂ = 10 · g · g · u,
r₂ = succ(fl(succ(fl(c₂ · S_r)) · ē)), ρ = succ(fl(r₁ + r₂)), T = succ(fl(succ(fl(t_s + t_k)) + ρ)) and B = up(T),
replaced by +∞ when not finite. Every exact counterpart is non-negative, and x · y and x + y are non-decreasing in
each non-negative argument. By Lemma N each computed quantity is at least the exact operation applied to the computed
operands, and by induction over the order above it is at least the exact operation applied to the exact quantities:
ē ≥ 1 + η, σ ≥ s², t_s ≥ 2s²S, t_k ≥ (η/(1 − η))(1 + η)S (Lemma Q), γ̄ ≥ γ (Lemma G), r₁ ≥ γS_r(1 + η)g,
r₂ ≥ 10g²uS_r(1 + η), ρ ≥ r₁ + r₂ and T ≥ E. Since E is non-decreasing in s, η, S and S_r, E at the converted values
is at least E at the given ones. The doublings 2σ and the constant c₂ are exact (a power of two; an
integer 10g² < 2⁵³ formed by products of integers, scaled by 2⁻⁵³ without underflow), and g is exact. An
infinite operand propagates +∞, or nan through ∞ · 0, and both are mapped to +∞. Finally, for finite T ≥ 0,
up(T) = fl(T · (1 + 8u)) + 0 ≥ fl(T) = T by the monotonicity of rounding, so B ≥ T ≥ E. ∎

**Corollary S4.** E = R(s, η, S) + rnd(η, S_r) with R the right-hand side of Proposition 7 (2κ + κ² = η/(1 − η)
by the identity of Lemma Q). η ↦ η(1 + η)/(1 − η) is increasing on [0, 1), so R is non-decreasing in s, η and S, and
for the exact quantities s* ≤ s, η* ≤ η and ‖S‖₂ ≤ S, R(s*, η*, ‖S‖₂) + rnd(η, S_r) ≤ E ≤ B (Lemma E). For Hermitian
S, ‖S‖₂ ≤ (‖S‖₁ ‖S‖_∞)^(1/2) = ‖S‖_∞, so S = S_r = `inf_norm_upper(S)` satisfies both hypotheses; the exact test
S = S^H is a comparison of binary64 entries (a − b = 0 only for a = b). The refusal of a given norm below
max |Re S_ij|, |Im S_ij| is a consistency check: |S_ij| ≤ ‖S‖₂. ∎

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
| Lemma C | `fp.upper_float`; `variational._contraction_error_upper` |
| Lemma E | `eigenspace.quantum_number_bound` (the order of section 2); `certify_quantum_numbers` calls it with ec.sin_theta, ec.eta, the norm (given or `inf_norm_upper(S)`), g, n, the largest row count of S, the complex flag of the vectors and S, and `S_round=inf_norm_upper(S)`, after `_is_hermitian(S)` and the check of a given norm (`_entry_bound_below`) |
| Lemma V | `variational._contraction_error_upper` (e from the given error, Lemma C); `variational.certify_variational`, the block after `if e_up > 0` (`d = float(sub_down(xl, e))` to `dth = float(up(float(div_up(num, den))))`) |

`tests/test_s4_quantum_numbers_fp.py` checks the six statements in exact rational arithmetic on random and chosen cases
(Lemma C on NumPy integers above 2⁵³, Fractions, Decimals, 0-d arrays, binary16 and binary32 values, negative values
that round to −0.0, Decimals beyond the binary64 range, decided without a Fraction, and the refused objects; the exact
Hermitian test on sparse and dense S; the refusal of a given norm below a real or an imaginary entry), and pins the
evaluation of Lemma E (`test_the_bound_is_pinned_step_by_step`, 400 seeded arguments in four regimes) and of Lemma V
(`test_the_lemma5_term_is_pinned_step_by_step`) bit for bit against replicas written with `numpy.nextafter`, so that a
step changed to rounding to nearest is seen; `tests/test_e6_pins.py` pins the bound on two planted cases;
`tests/test_cluster_square.py` checks that `certify_quantum_numbers`, `quantum_number_bound` and `certify_variational`
contain no library power of a computed value.

The statements and the proof also rely on these functions and module-level constants of the package: `fp.U`,
`fp.UNDERFLOW_THRESHOLD`, `fp._GUARD`, `fp.norm2_upper`, `fp.underflow_scan`, `fp.up`.

## 4 Computational verification

`docs/proofs/verify_s4_quantum-numbers.py` checks every statement except the corollary in exact rational arithmetic
(Lemma C since review round 13b, and Lemma E with a separate S_r in half of its cases) (`fractions.Fraction`, no
rounding in the checks) and runs four negative controls, each of which must be detected at least once. Run
`python docs/proofs/verify_s4_quantum-numbers.py --cases 200000 --seed 7` (Windows workstation, Python 3.11, NumPy
2.4.4; at 34eaf64, again with the same lines at 96502f1, at 9551ef7 with Lemma C and the second norm added, at 476d38d
with 52 values near the ends of the range added to Lemma C, and at 487645f with 12 more (5E-324, 9E-324, 1E-323 and
three zeros, with their negatives); output with its header in `docs/proofs/runs/s4_quantum-numbers.txt`; the counts
below are those of 487645f):

* Lemma N: 200 000 random pairs of finite binary64 operands (both signs, subnormal and huge values, so that products and
  quotients underflow and overflow) for each of `mul_up`, `mul_down`, `div_up`, `add_up`, `add_down` and `sub_down`: 0
  violations.
* Lemma G: 11 998 cases (n = 1 to 1 999 and 4 000 random n below 2⁵⁰, real and complex, those with mu < 1/2):
  `gamma_dot_up` ≥ γ_m and > `gamma_dot` in every case.
* Lemma Q: 20 037 values of η (chosen values near 0, 2⁻⁵⁴, 1/2 and 1 − 2⁻⁵³ with their successors, uniform and
  log-uniform down to 2⁻¹⁰⁷⁴): 0 violations; largest relative excess of q over η/(1 − η) 4.46u (η ≥ 2⁻¹⁰⁰⁰).
* Lemma E: 20 037 cases (η as for Lemma Q; s = 0 or log-uniform in [2⁻⁶⁰¹, 1); S log-uniform in [2⁻⁵⁰¹, 2⁵⁰⁰), every
  101st near 2¹⁰²³; g ≤ 64, n < 10⁶, w ≤ n, real and complex; the first 40 the case g = n = w = 1, s = 0, S = 1; in
  every second case a separate bound S_r on ‖S‖_∞ between S and 4S, except near the top of the range): the library ≥ E
  or +∞ in every case (+∞ in 33, all near the top of the range); a replica of the evaluation equals the library bit for
  bit in every case; the replica without the final guard ≥ E, and without the guard and the rounding
  terms ≥ E₀ = 2s²S + η(1 + η)/(1 − η)S, in every case.
* Lemma V: 20 000 random arguments of the replica, with and without the final guard: 0 violations; the library on 100
  MPS trial states (eight sites, bond dimension 3, contraction errors raised to random values in [10⁻¹⁴, 10⁻¹]) ≥ the
  exact expression and equal to the replica bit for bit in every case.
* Lemma C: 38 961 values (Python integers to 2⁶², and multiples of them by powers of two up to 2⁴⁰ plus a remainder,
  NumPy int64 and uint64 over their whole ranges, Fractions, Decimals with exponents −330 to 300, binary64 values of
  every exponent, binary32 values, 0-d arrays, long doubles, and 32 values near the top and the bottom of the range with
  their negatives): f ≥ x, f the least binary64 number ≥ x (+∞ only for x > Ω), and f = x for binary64 values, in every
  case; 19 refused objects and negative values with the sign test give (+∞, False).
* Negative controls, all detected: (a) the product rounded to nearest without the step is below the exact product in
  87 509 of 200 000 cases; (b) 2κ + κ² from κ = 1/√(1 − η) − 1 rounded to nearest is below η/(1 − η) in 14 687 of 20 037
  cases; (c) the 3.3.0 evaluation of the bound without its rounding terms and its guard is below E₀ in 12 674 of 20 037
  cases; (d) the 3.3.0 evaluation of the Lemma 5 term without its guard is below the exact value in 9 994 of 20 000
  cases (at 34eaf64 and 96502f1, without the second norm: 12 712 and 9 952). Controls (c) and (d) remove terms that the
  3.3.0 code had (rnd and the guard), so they show that those terms carried the account, not that the 3.3.0 bounds were
  wrong; no wrong 3.3.0 bound is known.

The independent re-derivation ran its own exact search (`docs/proofs/independent/adversarial_s4_quantum-numbers.py`,
output in `docs/proofs/runs/adversarial_s4_quantum-numbers.txt`): 1 709 512 exact checks inside the hypotheses, 0
violations, eight negative controls detected. Outside the hypotheses it found an `np.float32` contraction error for
which the 34eaf64 code formed x̲ − e in binary32 (θ_d below the right-hand side of Lemma V in 24 of 54 cases, 12 of
them below the Lemma 5 bound at the exact quantities) and a nan error that left no term in the record; both are
resolved by the conversion of Lemma V (`tests/test_s4_quantum_numbers_fp.py`). Rerun at 96502f1, after the conversion
(`docs/proofs/runs/adversarial_s4_quantum-numbers_96502f1.txt`): the same 1 709 512 exact checks, 0 violations, the
controls detected, and the `np.float32` finding at 0 of 54. Lemma C was added in review round 13, after the
independent re-derivation; `tests/test_s4_quantum_numbers_fp.py` checks it on the listed types (NumPy integers above
2⁵³, Fractions, Decimals, 0-d arrays, binary16 and binary32 values, and the refused objects). In the stored run of
34eaf64 the third line names the repository and the commit where the script printed the host path of its clone; those
words were put in after the run (the script prints the commit since 96502f1).

## 5 Analytic cross-check

* The identity of Lemma Q, 2κ + κ² = η/(1 − η), agrees with the series κ = η/2 + 3η²/8 + O(η³): 2κ + κ² = η + η²
  + O(η³) = η/(1 − η) + O(η³). The quantity T* = s + η/(1 − η) of C-03 (`docs/theory.md`, section 10.1) has the same
  term.
* The relative excess of q over η/(1 − η) is at most about 6u to first order (u from rounding 1 − η, 2u from the step
  down, u from the quotient, 2u from the step up); the run measures the largest excess (section 4).
* The bound moves by up to about 3.5u‖S‖ (the κ term), or by up to about ten ulps of the bound where the bound is large
  (the outward steps; at η = 0.9988 and s = 0.879, where the bound is about 1.7·10³‖S‖, it rises by 7 to 10 ulps, review
  round 13c), against the value the 3.3.0 code computed, mostly downward: the 3.3.0 κ was a difference of two numbers
  near 1, so a multiple of 2u that was usually rounded up. On 15 label records of three small models (review round 13)
  every bound was smaller, by 0.012 to 0.97 per cent; on 40 000 ordinary arguments the change ranged from −6.8 to +1.7
  per cent, −3.50 to +3.42 in units of u‖S‖. A label status can change in either direction when half the spacing, or a
  distance |snapped − est|, lies within that distance of the bound; none changed on the records of the test suite.
* For g = n = w = 1, s = 0 and η = 2⁻⁶⁰ (the smallest case of round 12b) the κ term is η(1 + η)/(1 − η)S ≈ 2⁻⁶⁰S;
  the 3.3.0 code computed 0 for it, and the evaluation of Lemma E keeps it (`tests/test_s4_quantum_numbers_fp.py`,
  `test_kappa_rounded_to_nearest_loses_the_term_below_2_to_minus_54`).

## 6 Status

Status: Verified under D-62 on 2026-12-12; content and mapped functions identical to 05b3795 (machine check:
docs/proofs/runs/verify_s4_quantum-numbers_05b3795.txt; independent re-derivation: VERDICTS.md row s4_quantum-numbers,
GAP at 34eaf64; further re-derivation: docs/proofs/independent/s4_quantum-numbers.md, AGREES-WITH-REMARKS at 7bced5b;
further re-derivation: docs/proofs/independent/s4_quantum-numbers.md, AGREES at 83b6907; further re-derivation:
docs/proofs/independent/s4_quantum-numbers.md, AGREES-WITH-REMARKS at 3cd2d34; further re-derivation:
docs/proofs/independent/s4_quantum-numbers.md, AGREES-WITH-REMARKS at 05b3795; machine-check exceptions: Lemma G and
Lemma C have no negative control (the controls (a) to (d) cover Lemmas N, Q, E and V); (M-RN), Corollary S4 with its
INT-01 term and the refusals of Lemma V for nan and float32 values are not exercised by the script; review: round 17d;
rests on: Lemmas F, X and A, Corollary S4′ and Assumption C of labels_underflow.md at 05b3795, the model shift (Theorem
A4) of appA_model-shift.md at 05b3795 for the declared-model case, Theorem 2′ of thm2prime_eps-star.md at 05b3795,
Proposition 7 of docs/theory.md (no derivation document) and the growth of the S4 cluster bounds with the model shift
(Theorems 2′ and 4 for the operator used, hypothesis √(1 + η) + δ < 2.5), which has no derivation document; remarks: all
resolved except the open conditions; open conditions: the parts of (M-RN) that the probes do not test; the eigensolver
allowance; g < 2²⁴, which no test exercises; the norm of S given by the caller; Assumption C for complex data). Not a
human check. None of these is a re-derivation by an author. The record below keeps the status labels of D-12 that held
when each entry was written.

Derived on 2026-12-01; machine-checked (sampled, exact rational checks:
1 200 000 + 11 998 + 20 037 + 20 037 + 20 100 + 38 980 cases, 0 violations; four negative controls detected, section 4);
independent re-derivation: done 2026-12-01 (written before the original proof was read, not a human check; verdict GAP
on Lemma V, AGREES-WITH-REMARKS on Lemmas N and E and the corollary, AGREES on Lemmas G and Q,
docs/proofs/independent/s4_quantum-numbers.md, docs/proofs/VERDICTS.md); resolved 2026-12-01 by converting the
contraction error upward before Lemma V (`_contraction_error_upper`; a nan, negative or non-numeric error is recorded as
inf with a note) and by the corrections of section 1 (the checks of the probe named and the rest assumed, NumPy's
default error handling, faithful rounding, the overflow of the guard, the hypotheses of the corollary) and of the proof
of Lemma V (r ≥ r(ψ̂), the overflow of 2r); review round 13 (three reviewers) added Lemma C, the exact Hermitian test,
the record and the refusal of a given norm, the infinity norm of the rounding term and the complex flag from S, which
the independent re-derivation did not cover; the independent re-derivation of C-12 (2026-12-02) found that the rounding
term needs the no-underflow hypothesis, which the corollary named and a scan checked in part; since 2026-12-03 Lemma F
of `docs/proofs/labels_underflow.md` replaces that hypothesis by a condition on S that the scan checks fully and the
finiteness of M̂, and the label decision is exact (Lemma X there; UNVERIFIED, D-12); Sarang's check (D-12):
pending. UNVERIFIED (D-12) until that check. Proposition 7 itself, the rounding term rnd and its eigensolver allowance
are outside this document and keep their status.

Re-derivation of the resolution on 2026-12-08 (written before the author's proof of the resolution was read, not a human
check; docs/proofs/independent/s4_quantum-numbers.md, last section; run
docs/proofs/runs/adversarial_resolutions_upward.txt): Lemma C AGREES-WITH-REMARKS (the branch below −Ω now named), Lemma
V AGREES, Corollary S4 AGREES-WITH-REMARKS; the Lemma V finding RESOLVED, INT-01 a hypothesis that the scan checks in
part. UNVERIFIED (D-12).
