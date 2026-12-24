# Independent re-derivation: s4_quantum-numbers (Lemmas N, G, Q, E, Corollary S4 and Lemma V)

Written on 2026-12-01 (not a human check); the third leg of rule D-12 (a derivation, a machine check, an independent
re-derivation written before the original proof was read; format of D-59). Written from the 'Context' and section 1
('Statement') of `docs/proofs/s4_quantum-numbers.md` as they stood at commit 34eaf64 of branch `fix/s4-kappa`
(statement-only extract with the code excerpts of `certify_ed/fp.py`, `certify_ed/eigenspace.py` and the Lemma 5 block
of `certify_ed/variational.py`), and from the code of that commit (in addition `fp.probe_float_environment`,
`fp.norm2_upper`, `fp.norm2_lower`, `enclosure.rayleigh_interval`, `variational.state_from_mps` and the record code
of `certify_variational`). The author's proof (sections 2 to 6 there), `docs/proofs/verify_s4_quantum-numbers.py` and
`tests/test_s4_quantum_numbers_fp.py` were not read before sections 0 to 5 of this document and the script of
section 5 were complete and the script had been run; section 6 compares afterwards. The script is
`docs/proofs/independent/adversarial_s4_quantum-numbers.py`, its output
`docs/proofs/runs/adversarial_s4_quantum-numbers.txt`.
**UNVERIFIED (D-12):** this document is the independent leg only. It is not checked by Sarang, and nothing below says
it is.

Notation: as in the statement, u = 2⁻⁵³, F the binary64 numbers with ±∞, succ and pred the neighbours towards +∞ and
−∞ (`numpy.nextafter`), Ω the largest finite binary64 number, T := 2⁻¹⁰⁷⁴ the smallest positive one. fl(t) is the
binary64 result of round to nearest, ties to even, with gradual underflow and the IEEE overflow rule: fl(t) = ±∞
exactly when |t| ≥ 2¹⁰²⁴ − 2⁹⁷⁰ (the midpoint between Ω and 2¹⁰²⁴). γ_m = mu/(1 − mu). All inequalities between a
binary64 number and a real number are between the exact values; +∞ is at least every real number.

## 0 Statement as read

* (M-RN) +, −, ×, /, √ correctly rounded to nearest (ties to even), subnormal results produced and read; nextafter
  as described, including nextafter(+∞, −∞) = Ω and nextafter(0, +∞) = T. The statement adds that
  `fp.probe_float_environment` checks these properties at run time ("ops_full_range", "gradual_underflow").
* Lemma N: for finite a, b (b ≠ 0 for /) and z the exact result, pred(fl(z)) ≤ z ≤ succ(fl(z)); hence the six
  helpers `add_up`, `mul_up`, `div_up` (upper) and `add_down`, `sub_down`, `mul_down` (lower) bound the exact result,
  also for subnormal results, results that underflow to zero and results that overflow.
* Lemma G: for an integer n ≥ 1 and m = n (real) or n + 4 (complex) with mu < 1/2, `gamma_dot_up(n, c)` =
  succ(fl(ν/pred(fl(1 − ν)))), ν = mu, doubled for complex, is at least γ_m (2γ_{n+4} for complex).
* Lemma Q: for binary64 η with 0 ≤ η < 1, q = succ(fl(η/pred(fl(1 − η)))) is finite and q ≥ η/(1 − η) = 2κ + κ²,
  κ = (1 − η)^(−1/2) − 1.
* Lemma E: for binary64 s ≥ 0, 0 ≤ η < 1, S ≥ 0 (S = +∞ allowed), integers g, n, w ≥ 1 with g < 2²⁴ and
  (w + n + 8)u < 1/2, and a flag c, B = `quantum_number_bound(s, η, S, g, n, w, c)` is +∞ or
  B ≥ E := 2s²S + η(1 + η)/(1 − η)·S + γS(1 + η)g + 10g²uS(1 + η), γ the exact constant of Lemma G for w + n + 4.
  B = +∞ exactly when the computed sum is not finite; η outside [0, 1) or nan gives +∞; the final guard is not used.
* Corollary S4: with s ≥ ‖Q̂Q̂^H − P‖₂, η ≥ ‖X^H X − I‖₂, η < 1 and S ≥ ‖S‖₂, B is at least the right-hand side of
  Proposition 7 at the exact quantities plus rnd at the given bounds; `certify_quantum_numbers` passes
  S = `inf_norm_upper(S)` ≥ ‖S‖_∞ ≥ ‖S‖₂ (S Hermitian) and s, η of the eigenspace certificate.
* Lemma V: for finite binary64 r, x̄, x̲, e, H̄, M with r, x̄, H̄, M ≥ 0 and e > 0, the code's θ_d (formula of the
  statement: d = pred(fl(x̲ − e)), den = pred(fl(d·d)), a numerator N of seven upward steps, θ_d = up(succ(fl(N/den))),
  +∞ unless d > 0 and den > 0) is +∞ or θ_d ≥ (2r x̄ e + (H̄ + M)e²)/(x̲ − e)², and x̲ > e whenever θ_d is finite.
  With the quantities of `certify_variational` the right-hand side is at least the bound of Lemma 5 of E-05, so θ_d
  bounds |θ(ψ) − θ(ψ̂)|. An infinite or nan input "gives +∞ or nan, which the record stores as +∞".

## 1 Result

**Verdicts.** AGREES = I reach the same statement by my own proof and the exact check finds no violation.
AGREES-WITH-REMARKS = the same, with a remark that does not change the claim (a sentence of the statement that is
imprecise, a hypothesis that is stronger than needed, a cited check that does not exist). GAP = true in substance,
but the statement needs a hypothesis or a restriction it does not state, or the code accepts inputs outside it.
ERROR = false. No claim is filed as ERROR. The verdicts were fixed before the comparison of section 6 and did not
change there.

| Claim | Verdict | Where |
|---|---|---|
| Lemma N (one step) | AGREES-WITH-REMARKS | 2.2, 3, 5 |
| Lemma G (the constant) | AGREES | 2.3, 5 |
| Lemma Q (the κ term) | AGREES | 2.4, 5 |
| Lemma E (the bound) | AGREES-WITH-REMARKS | 2.5, 3, 5 |
| Corollary S4 | AGREES-WITH-REMARKS | 2.6, 5 |
| Lemma V (the Lemma 5 term) | GAP (small) | 2.7, 4, 5 |
| Context: the old formula and its shortfall | AGREES | 2.4, 5 |

Evidence, claim by claim:

1. Lemma N. It holds under faithful rounding, so round to nearest is more than it needs; gradual underflow is
   needed. 0 violations in 1,264,326 exact checks of the six helpers (and `sub_up`), among them 93,002 results that
   round to 0 (40 exact ties at 2⁻¹⁰⁷⁵), 52,684 subnormal results and 88,775 overflows. Remark: the run-time check
   `ops_full_range` that the statement cites does not exist in `fp.probe_float_environment` (section 3).
2. Lemma G. 0 violations in 93,844 exact checks (n = 1..30,000, log-uniform n up to 2⁵², 208 values of n just
   below 2⁵², real and complex); ValueError for mu ≥ 1/2. The result lies in γ(1 + [1.50, 4.33]u).
3. Lemma Q. 0 violations and no infinite q in 249,525 exact checks (0 of both signs, subnormal η, every binade,
   2000 neighbours of 2⁻⁵⁴, 2⁻⁵³, 2⁻⁵², 1/4 and 1/2, every η = 1 − k2⁻⁵³ for k ≤ 100,000, random values).
4. Lemma E. 0 violations of B ≥ E (and of σ ≥ E, the sum before the guard) in 101,010 exact checks; B is never nan;
   η outside [0, 1) or nan gives +∞. Remarks: "B = +∞ exactly when the computed sum is not finite" is false for
   sums within eight ulps of Ω, where the guard overflows (883 cases; harmless); under
   `np.errstate(under="raise")` the function raises for s = 0 or η = 0.
5. Corollary S4. 240 end-to-end cases of `certify_quantum_numbers` (real, complex, unit basis with η < 2⁻⁵⁴, near
   the threshold): 0 violations of B ≥ E, of B ≥ Proposition 7 at the exact quantities + rnd, of |m_j − q_j| ≤ B;
   195 CERTIFIED, 45 INCONCLUSIVE, none with a wrong value. Remark: S Hermitian and a caller's `S_norm` are not
   checked by the code (they are hypotheses of the corollary).
6. Lemma V. For binary64 inputs: 0 violations in 567 library cases (θ_d ≥ right-hand side, x̲ > e when finite, the
   chain to Lemma 5 at the exact quantities, and 528 exact worst-case perturbations; closest approach 1 − 136u). The
   code equals the statement's formula bit for bit. Gap: the parenthetical on non-finite inputs fails for e = nan
   (no term is recorded and the record stores `contraction_error` = nan; 21 of 21 cases), and an `np.float32`
   contraction error is accepted and breaks d ≤ x̲ − e (24 of 54 cases below the right-hand side, 12 of them below the
   Lemma 5 bound; the final claim was not violated in them).
7. Context. The old formula gives κ = 0 for all 78,646 tested 0 < η < 2⁻⁵⁴ (and at 2⁻⁵⁴, a tie). The old
   evaluation against E, for η ≤ 1/2 and S ≥ 2⁻¹⁰⁰⁰: largest shortfall 2.60u·S (g = n = w = 1, real) and 3.45u·S
   (other cases), inside the allowance (16u(1 + η)S for g = n = w = 1); the old κ term alone is short by up to
   10.19u. This agrees with "a shortfall up to about 3.5u‖S‖ against 16u‖S‖".

**What the statement should change.** (1) Model (M-RN): delete the name `ops_full_range` or add the check (correct
rounding of ×, / over the range and nextafter at 0, Ω, ±∞). (2) Lemma E: "B = +∞ when the computed sum is not
finite or within eight ulps of Ω (the guard overflows)", or drop "exactly". (3) Lemma V: either convert the
contraction error in the code (`float()` for binary16/32/64, upward for wider types; nan and negative values as +∞
or refused) or add "e is a Python float or np.float64" to the statement and say that a nan e leaves no term in the
record. (4) Optional: "NumPy's default floating-point error handling" in (M-RN).

## 2 Derivation

**2.1 Rounding facts.** (F1) fl is monotone (s ≤ t implies fl(s) ≤ fl(t)) and leaves elements of F unchanged.
(F2) If fl(t) is finite, t lies in the closed interval between the midpoints of fl(t) with its two neighbours in F;
at Ω the upper end is 2¹⁰²⁴ − 2⁹⁷⁰ (open), at −Ω the lower end likewise. Both midpoints lie strictly between
pred(fl(t)) and succ(fl(t)), so pred(fl(t)) < t < succ(fl(t)) whenever fl(t) is finite, with succ(Ω) = +∞ and
pred(−Ω) = −∞ (and pred(0) = −T < t < T = succ(0) for |t| ≤ 2⁻¹⁰⁷⁵, the values that round to zero). (F3) If
fl(t) = +∞ then t ≥ 2¹⁰²⁴ − 2⁹⁷⁰ > Ω = pred(+∞); symmetrically for −∞. (F4) For a, b in [0, +∞] ⊂ F: a·b and a + b
are exact when one operand is +∞ (the result is +∞), except 0·∞, which is nan; nextafter(+∞, +∞) = +∞ and
nextafter(nan, ·) = nan. (F5) Multiplication by 2 and by u = 2⁻⁵³ is exact for operands in the normal range whose
result stays in [2⁻¹⁰²², Ω]; a binary64 multiple of 2 that exceeds Ω is +∞. (F6) Integers below 2⁵³ are binary64
numbers.

**2.2 Lemma N.** Let a, b be finite (b ≠ 0 for /), z the exact result and ẑ = fl(z), which (M-RN) says is the result
of the operation. ẑ is not nan (finite operands, nonzero divisor). If ẑ is finite, (F2) gives pred(ẑ) < z < succ(ẑ).
If ẑ = +∞, (F3) gives pred(ẑ) = Ω < z and succ(ẑ) = +∞ ≥ z; if ẑ = −∞, symmetrically. Hence pred(ẑ) ≤ z ≤ succ(ẑ),
and the six helpers, which return succ(ẑ) (`*_up`) or pred(ẑ) (`*_down`, `sub_down`) of the numpy result, are upper
and lower bounds. The cases of the statement are inside (F2): a subnormal ẑ (the grid spacing is T there, still the
neighbours), an underflow to zero (|z| ≤ 2⁻¹⁰⁷⁵ < T = succ(0); a zero of either sign, nextafter(−0, +∞) = T), an
overflow (F3). ∎

*What the proof uses.* Only that ẑ is one of the two elements of F that bracket z (at overflow: Ω or +∞). That is
faithful rounding; round to nearest is stronger than needed, and Lemma N holds in all four IEEE rounding directions.
Gradual underflow is needed: under flush to zero a product with 2⁻¹⁰⁷⁴ < |z| < 2⁻¹⁰²² returns 0 and succ(0) = T may
be below z; under denormals-are-zero the operands are not the binary64 numbers the bound is about. The bound is
strict in every case (the step result differs from z), so `mul_up(0, 0)` = T > 0: an upward product of non-negative
operands is never 0. That fact matters in 2.5.

**2.3 Lemma G.** Let n ≥ 1, m = n or n + 4, mu < 1/2, so m ≤ 2⁵² − 1. The code forms ν = m·U with the Python integer
m: m is converted exactly (F6) and the product with 2⁻⁵³ is exact (F5), so ν = mu, and the test ν ≥ 0.5 is exact
(an argument with m ≥ 2⁵² raises ValueError). 1 − mu lies in (1/2, 1) and is a multiple of 2⁻⁵³, hence in F, and
fl(1 − ν) = 1 − mu. Its predecessor is d = 1 − mu − 2⁻⁵³ ≥ 1/2 > 0 (the spacing in [1/2, 1) is 2⁻⁵³). So
0 < d < 1 − mu and ν/d > mu/(1 − mu) = γ_m, and by Lemma N succ(fl(ν/d)) ≥ ν/d > γ_m. The quotient is below 1, so the
result is finite. For complex arithmetic the code doubles it; doubling a number below 2 is exact (F5), so the result
is ≥ 2γ_{n+4}. ∎ (The pred step is one more than the exact 1 − mu needs; it is harmless. Observed: the result lies
between γ(1 + 1.50u) and γ(1 + 4.33u).)

**2.4 Lemma Q.** Let η ∈ F, 0 ≤ η < 1 (η = −0 passes the test 0 ≤ η and behaves as 0). Since η ≤ pred(1) = 1 − 2⁻⁵³,
1 − η ≥ 2⁻⁵³ ∈ F, so w := fl(1 − η) ≥ 2⁻⁵³ (F1), and d := pred(w) ≥ pred(2⁻⁵³) = 2⁻⁵³ − 2⁻¹⁰⁶ > 0. Lemma N gives
d ≤ 1 − η. So 0 < d ≤ 1 − η and η/d ≥ η/(1 − η) ≥ 0. Also η/d ≤ (1 − 2⁻⁵³)/(2⁻⁵³ − 2⁻¹⁰⁶) = 2⁵³, so fl(η/d) ≤ 2⁵³
and q = succ(fl(η/d)) ≤ 2⁵³ + 2 is finite. Lemma N gives q ≥ η/d ≥ η/(1 − η). Finally (1 + κ)² = 1/(1 − η), so
2κ + κ² = (1 + κ)² − 1 = η/(1 − η) exactly. ∎

*Remarks.* (1) η = 0 gives q = succ(0) = T > 0. (2) For η ≥ 1/2, 1 − η is exact (Sterbenz) and the pred step is not
needed. (3) Not claimed, observed: for η ≥ 2⁻¹⁰⁰⁰ the result lies between η/(1 − η)·(1 + 1.05u) and ·(1 + 4.52u);
in the subnormal range q can be up to twice η/(1 − η) (q = 2T for η = T), which is an absolute T. (4) The old formula
1/√(1 − η) − 1 gives κ = 0 for every 0 < η ≤ 2⁻⁵⁴ (at η = 2⁻⁵⁴ too: 1 − 2⁻⁵⁴ is a tie and rounds to 1), as the
context says; checked on 78,646 values below 2⁻⁵⁴.

**2.5 Lemma E.** Assume the hypotheses. Write a ≥ b for "a is +∞, or a is a number ≥ the real b", and call x̂ an
*upper value* of a real x ≥ 0 if x̂ ∈ [0, +∞] and x̂ ≥ x. Composition rule (from Lemma N and F4): if â, b̂ are upper
values of a, b ≥ 0, then `add_up(â, b̂)` is an upper value of a + b, and `mul_up(â, b̂)` is an upper value of ab
unless {â, b̂} = {0, +∞}, where it is nan. (Proof: âb̂ ≥ ab and â + b̂ ≥ a + b by monotonicity on non-negatives; for
finite operands Lemma N; with a +∞ operand and no 0 the operation gives +∞ exactly and the step keeps +∞.) The code
of `quantum_number_bound`, step by step:

1. 0 ≤ η < 1 passes the first test. q = `div_up(η, sub_down(1, η))` is a finite upper value of η/(1 − η) (2.4), and
   q ≥ T > 0.
2. a := `add_up(1, η)` is a finite upper value of 1 + η (Lemma N), a ≥ 1; `float()` is exact.
3. p := `mul_up(s, s)` ≥ s², p ≥ T > 0 (2.2), finite for finite s (it is +∞ only for s² ≥ Ω − ...). 2·p is exact
   or +∞ (F5), an upper value of 2s². t_s := `mul_up(2p, S)` is an upper value of 2s²S, or nan exactly when 2p = +∞
   and S = 0 (2p > 0 excludes the other order).
4. t_k := `mul_up(mul_up(q, a), S)`: q·a > 0 is finite, so the inner product is a finite positive upper value of
   η(1 + η)/(1 − η), and t_k is an upper value of η(1 + η)S/(1 − η) (never nan).
5. G := `gamma_dot_up(w + n + 4, c)`: with n′ = w + n + 4 ≥ 6, m = n′ (real) or n′ + 4 = w + n + 8 (complex), and
   (w + n + 8)u < 1/2 gives mu < 1/2 in both cases, so no exception and G ≥ γ, G finite and positive (2.3).
   `mul_up(mul_up(mul_up(G, S), a), float(g))` is an upper value of γS(1 + η)g: `float(g)` is exact (F6,
   g < 2²⁴), all left operands are positive, never nan.
6. c₁₀ := `10.0 * g * g * U` is evaluated left to right: 10g < 2²⁸ and 10g² < 10·2⁴⁸ < 2⁵² are integers below 2⁵³,
   so both products are exact (F6), and the product with U is exact (F5), so c₁₀ = 10g²u. `mul_up(mul_up(c₁₀, S), a)`
   is an upper value of 10g²uS(1 + η); `add_up` with step 5 gives an upper value of the allowance rnd.
7. σ := `add_up(add_up(t_s, t_k), rnd)` is an upper value of E, or nan exactly when step 3 gave nan (a sum of upper
   values in [0, +∞] is never nan otherwise).
8. B′ := `up(σ)` = fl(σ(1 + 8u)) + 0: for σ ∈ [0, +∞], fl(σ(1 + 8u)) ≥ fl(σ) = σ (F1), so B′ ≥ σ; up(nan) = nan.
   The code returns B′ if it is finite, else +∞.

Hence B = +∞ or B ≥ σ ≥ E (only "B′ ≥ σ" is used of the guard, not its size). For η outside [0, 1) or nan the test
`not 0 <= η < 1` is true (every comparison with nan is false), and B = +∞. ∎

*When is B = +∞?* (a) σ is not finite: a term overflowed (possible from s² ≥ Ω/2, from S near Ω, from S = +∞) or
step 3 gave ∞·0. With finite s, ∞·0 needs 2·`mul_up(s, s)` = +∞ and S = 0, that is s ≥ 2^511.5 roughly; no other
product can be nan, because every upward product of non-negative operands is ≥ T (2.2). (b) σ is finite but
σ(1 + 8u) ≥ 2¹⁰²⁴ − 2⁹⁷⁰, so the guard overflows: this happens for the eight largest finite values,
Ω − 7·ulp(Ω) ≤ σ ≤ Ω. Case (b) contradicts the sentence "B = +∞ exactly when the computed sum is not finite" if "the
computed sum" is σ (the account's sum, which the statement says is used without the guard). The run finds such
cases (section 5). It is harmless, since +∞ is a valid bound; the sentence should say "when the computed sum is not
finite or within eight ulps of Ω (where the guard overflows)", or drop "exactly".

*Sharpness, not claimed.* Observed (B/E − 1)/u between 11.05 and 26.9 for E ≥ 2⁻¹⁰⁰⁰: the account carries one
step per operation plus the guard.

**2.6 Corollary S4.** Let s* := ‖Q̂Q̂^H − P‖₂, η* := ‖X^H X − I‖₂ and σ* := ‖S‖₂, with s* ≤ s, η* ≤ η < 1,
σ* ≤ S. Proposition 7 (taken as given) bounds |m_j − q_j| by R(s*, η*, σ*) with R(s, η, σ) := 2s²σ +
(2κ + κ²)(1 + η)σ = 2s²σ + η(1 + η)σ/(1 − η). R is non-decreasing in each argument on s ≥ 0, 0 ≤ η < 1, σ ≥ 0
(η ↦ η(1 + η)/(1 − η) has derivative (1 + 2η − η²)/(1 − η)² > 0 there). So R(s*, η*, σ*) ≤ R(s, η, S). E of Lemma E
is R(s, η, S) + rnd(η, S) with rnd(η, S) = γS(1 + η)g + 10g²uS(1 + η), the allowance at the given bounds. Lemma E
then gives B = +∞ or B ≥ R(s*, η*, σ*) + rnd(η, S). For the second sentence: for Hermitian S, ‖S‖₂² ≤ ‖S‖₁‖S‖_∞ =
‖S‖_∞², so `inf_norm_upper(S)` ≥ ‖S‖_∞ (Theorem 1-fl, not re-derived) is an admissible S; `certify_quantum_numbers`
passes s = `ec.sin_theta`, η = `ec.eta` (`certify_eigenspace` refuses η ≥ 1 and nan), g = number of members,
n = rows of X, w = n (dense) or the largest row count of S (sparse), c = X complex, which are the arguments of
Lemma E. A value B = +∞ makes `bound < lattice/2` (or `< half_gap`) false, so no value is certified on it. ∎

*Hypotheses the code does not check* (they are the corollary's, not gaps in it): S Hermitian (needed both for
Proposition 7 and for ‖S‖₂ ≤ ‖S‖_∞); a caller-supplied `S_norm` is used as given; [A, S] = 0 is the caller's flag
`commutation_certified`; g < 2²⁴ is not tested (and is far beyond any cluster this code forms).

**2.7 Lemma V.** Let r, x̄, x̲, e, H̄, M be finite binary64 numbers, r, x̄, H̄, M ≥ 0, e > 0. By Lemma N,
d = pred(fl(x̲ − e)) ≤ x̲ − e. If d ≤ 0 the code returns +∞. If d > 0 then x̲ − e ≥ d > 0, and den = pred(fl(d·d)) ≤
d² ≤ (x̲ − e)² (Lemma N, then 0 < d ≤ x̲ − e). If den ≤ 0 (d² ≤ 2⁻¹⁰⁷⁵ rounds to 0 and the step gives −T) the code
returns +∞. Otherwise 0 < den ≤ (x̲ − e)². The numerator: the code doubles r first (exact, or +∞ when r > Ω/2,
F5), then forms `mul_up(2r, x̄)`, `mul_up(·, e)`, `add_up(H̄, M)`, `mul_up(·, e)` twice and `add_up` of the two
branches. By the composition rule of 2.5 (all operands non-negative, e > 0) N is an upper value of
2r x̄ e + (H̄ + M)e², or nan in the one case 2r = +∞ and x̄ = 0. Then `div_up(N, den)` is an upper value of
N/den ≥ (2r x̄ e + (H̄ + M)e²)/(x̲ − e)², and `up` keeps an upper value (2.5, step 8). So θ_d = +∞ or θ_d ≥ the
right-hand side, and a finite θ_d needs d > 0, hence x̲ > e. ∎

*The code against the formula.* The statement writes succ(fl(2r·x̄)), one rounding of the exact 2r x̄; the code
rounds 2r first. The two agree except when 2r > Ω, where the code gives +∞ (or nan with x̄ = 0), which the record
stores as +∞. Safe; worth a word in the statement.

*The chain to Lemma 5.* For ψ = ψ̂ + δ, ‖δ‖ ≤ e < ‖ψ̂‖, ρ := (H − θ̂)ψ̂ with θ̂ = θ(ψ̂) (so ⟨ψ̂, ρ⟩ = 0):
θ(ψ) − θ̂ = (2 Re⟨δ, ρ⟩ + ⟨δ, (H − θ̂)δ⟩)/‖ψ‖², and ‖ψ‖ ≥ ‖ψ̂‖ − e, so |θ(ψ) − θ̂| ≤ (2r(ψ̂)‖ψ̂‖e +
(‖H‖ + |θ̂|)e²)/(‖ψ̂‖ − e)² with r(ψ̂) = ‖ρ‖/‖ψ̂‖. This is Lemma 5 of E-05 (re-derived here in two lines, not part of
this document's claims). The right-hand side of Lemma V dominates it term by term when r ≥ r(ψ̂), x̄ ≥ ‖ψ̂‖ ≥ x̲ > e,
H̄ ≥ ‖H‖₂ and M ≥ |θ̂|: the numerator is non-decreasing in r, x̄, H̄, M and the denominator (x̲ − e)² ≤ (‖ψ̂‖ − e)².
In the code r is the stored radius `up(r_hat + max(th_hi − th, th − th_lo))` (a bound on the residual at the exact
θ̂, by E-05; and the Rayleigh quotient minimises ‖(H − c)ψ̂‖ over real c, so a radius at any shift bounds r(ψ̂)),
x̄ and x̲ come from `norm2_upper` and `norm2_lower` (Theorem 1-fl), H̄ = `adapter.norm_upper() or inf`, and
M = max(|th_lo|, |th_hi|) with th_lo ≤ θ̂ ≤ th_hi (`rayleigh_interval`). These are prior results, not re-derived;
the run checks each of them on every case (0 failures).

*Non-finite and non-binary64 inputs (the parenthetical of the statement).* Input by input, as the code is written:
r: `r_stored` may be +∞ or nan; N is then +∞ or nan and the record stores +∞. x̄: +∞ only when the norm overflowed,
and then x̲ = 0 (`norm2_lower` returns 0 for a non-finite norm), so d < 0 and θ_d = +∞. x̲: always finite. H̄: None,
0 and +∞ become +∞; nan gives N = nan, stored as +∞. M: Python's `max` returns its first argument when the second
is nan, so `max(|th_lo|, nan)` would be |th_lo|; `rayleigh_interval` never returns a finite th_lo with a nan th_hi
(either all four results are nan, or th_lo = nan with th_hi = +∞, or th_lo = −∞ with th_hi = nan), so M is nan or +∞
whenever an end is nan. Correct as the code stands, by an ordering property of `max`. e: +∞ gives d = −∞ and θ_d =
+∞. **e = nan is not handled as stated:** the block is guarded by `st.contraction_error > 0`, which is false for nan,
so no `theta_source_vs_contracted` and no note are recorded, and the record stores `contraction_error` = nan. Nothing
false is stated (the term is absent rather than +∞), but the record does not say that the source MPS is not covered,
and the statement's sentence is wrong for this input. **e of a numpy type other than binary64 is not converted:**
the statement assumes binary64 e, `state_from_mps` always returns a Python float, but `TrialState` is public and its
`contraction_error` is used as given. With NumPy 2 promotion (NEP 50) `sub_down(xl, e)` for a Python float x̲ and an
`np.float32` e is evaluated in binary32: x̲ is rounded to binary32 to nearest, and one binary32 step down does not
cover that rounding when x̲ − e is much smaller than x̲. Then d > x̲ − e is possible and θ_d falls below the
right-hand side. In the run (section 5), with e one to three binary32 steps below fl32(x̲), θ_d is below the
right-hand side of Lemma V in 24 of 54 cases (by a factor up to 3.76), 12 of them also below the Lemma 5 bound
at the exact quantities. The final claim |θ(ψ) − θ(ψ̂)| ≤ θ_d was not violated in these cases (at e ≈ x̲
the Lemma 5 bound exceeds the largest possible change of θ by a large factor), but the inequality the statement
proves fails.
A `np.longdouble` e wider than binary64 (not available on this host) would be subtracted in extended precision
and d rounded to nearest by `float()`, which can also exceed x̲ − e.
Fix: `e = float(st.contraction_error)` for binary16/32/64 (exact), round wider types upward, and treat a non-finite
or negative e as +∞ (or refuse it).

## 3 The hypotheses: where each is used, what is stronger than needed, what is missing

**(M-RN).** Correct rounding of +, −, ×, / is used through Lemma N only, which needs faithful rounding (2.2); round
to nearest and ties to even are stronger than needed for every claim here. √ is not used by the new code. Gradual
underflow is needed (Lemma N with subnormal results; Lemma E with S subnormal: the run reaches 0 < |z| < 2⁻¹⁰⁷⁵ and
the tie |z| = 2⁻¹⁰⁷⁵). The nextafter properties are used at 0 (succ(±0) = T: 2.2 and the strictness of upward
products), at Ω (succ(Ω) = +∞) and at ±∞ (pred(+∞) = Ω, succ(+∞) = +∞).

**The run-time check named in the statement does not exist.** `fp.probe_float_environment` at 34eaf64 has the checks
`gradual_underflow`, `subnormal_operands`, four round-to-nearest checks, `ties_to_even`, `blas_full_precision` and
`gemm_full_precision`; there is no `ops_full_range`, and nothing checks correct rounding of × and / over the full
range or nextafter at 0, Ω and ±∞. The proof does not need a run-time check (M-RN is a hypothesis), but the
statement should not cite one that is absent; either add the check or delete the name. On this host the run checks
(M-RN) for the operations used: every numpy +, −, ×, / result in 1,264,326 cases is a nearest value (exact
comparison with the midpoints, the overflow rule included), and the six nextafter edge values are as stated.

**NumPy's error state.** The statement's model is about values. Under `np.errstate(all="raise")` (or `under="raise"`)
the steps from 0 raise FloatingPointError (nextafter(0, +∞) produces the subnormal T): `quantum_number_bound` raises
for s = 0 or η = 0, which are common values; under `over="raise"` an overflow raises instead of giving +∞. NumPy's
default (underflow ignored, overflow a warning) gives the values of the proof. A sentence in the statement
("NumPy's default floating-point error handling") would close this.

**Integer ranges.** g < 2²⁴ makes 10g²u exact (2.5, step 6); 10g² < 2⁵³ (g < 2^24.8) would do. (w + n + 8)u < 1/2 is
exactly what `gamma_dot_up` needs for both flags; outside it the code raises ValueError rather than returning a bound
(the run confirms). n, w ≥ 1 are not used by the proof of Lemma E (w = 0, from a sparse S without stored entries,
gives the same inequality with w = 0).

**Lemma Q's range.** The proof uses η ≤ pred(1) (so d > 0) and η ≥ 0 (signs). Below 2⁻¹⁰⁷⁴ there is nothing; the
hypotheses are exact.

**Lemma V.** "Finite binary64" is used for e in d ≤ x̲ − e (2.7); the code does not enforce it (finding above). e > 0
is used only to keep `mul_up(·, e)` away from ∞·0; e = 0 means no contraction and the code skips the block, as it
should.

## 4 The code against the statement

Read line by line at 34eaf64. `quantum_number_bound` is the sequence of section 2.5, operation by operation; the run
confirms that it equals `up()` of that sequence bit for bit in 101,110 cases. The Lemma 5 block of
`certify_variational` is the formula of Lemma V; the run confirms bit identity for binary64 contraction errors in
567 cases (the doubling of r differs from "fl(2r·x̄)" only above Ω/2, section 2.7). Points where the code does
something the statement does not describe:

1. `quantum_number_bound` does not convert its arguments; `certify_quantum_numbers` passes Python floats
   (`ec.sin_theta`, `ec.eta`, `float(S_norm)`), so the corollary's path is binary64. A direct caller with mixed
   numpy types (a Python float s with an `np.float32` S, say) would get some products in binary32 with a Python float
   rounded to nearest first; outside the statement, not on the library's path.
2. `certify_variational` uses `st.contraction_error` as given (section 2.7: nan, and narrower or wider numpy types).
3. The parenthetical of Lemma V relies, for M, on the order of the arguments of Python's `max` and on the shape of
   `rayleigh_interval`'s non-finite results. Correct now; `math.fmax`-free code with an explicit test would not
   depend on it.
4. `up()` in `quantum_number_bound` can turn a finite sum into +∞ (section 2.5).
5. `probe_float_environment` has no `ops_full_range` check (section 3).
6. The docstring of `quantum_number_bound` writes rnd with γ_{w+n+4} for both flags; for complex arithmetic the
   constant is 2γ_{w+n+8} (as Lemma E says: "the exact constant of Lemma G for w + n + 4"). Cosmetic.

## 5 Machine check

Script `docs/proofs/independent/adversarial_s4_quantum-numbers.py`, run on 2026-12-01 against `certify_ed`
3.3.1.dev0 of this branch (34eaf64), Python 3.11.17, NumPy 2.4.4, SciPy 1.17.1, mpmath 1.4.1, Windows (build 26200),
seed 20261201, scale 1, 322 s; output `docs/proofs/runs/adversarial_s4_quantum-numbers.txt`. Every pass/fail decision
on Lemmas N, G, Q, E and on the inequality of Lemma V compares rational numbers (`float.as_integer_ratio`, integer
cross-multiplication, `fractions.Fraction`); the final claim of Lemma V is checked with rational perturbed vectors.
mpmath is used for the spectral quantities of Corollary S4 (50 digits) and for the chain through Lemma 5 (40 digits),
with a comparison closer than 10⁻³⁰ (relative) counted as undecided (none occurred).

**Lemma N** (the library helpers on arrays, compared with the exact result): 1,264,326 checks of `mul_up`,
`mul_down`, `div_up`, `add_up`, `add_down`, `sub_up`, `sub_down` and of pred(fl(z)) ≤ z ≤ succ(fl(z)) in 13 sets:
random over the whole range; products and quotients with exponent sums near −1075 (the subnormal range and the
values that round to 0); products, quotients and sums at the overflow border; exact midpoints of +, × (54-bit odd
mantissa products at every scale) and on the subnormal grid (odd multiples of 2⁻¹⁰⁷⁴ divided by 2^j); the overflow
tie (2²⁷ − 1)(2²⁷ + 1)·2⁹⁷⁰ = 2¹⁰²⁴ − 2⁹⁷⁰; cancellation; 62 special values in all ordered pairs; division by
subnormal numbers. Regions reached: 93,002 results below or at 2⁻¹⁰⁷⁵ (40 exact ties), 52,684 subnormal, 88,775
overflows, 200 between Ω and 2¹⁰²⁴ − 2⁹⁷⁰. Violations: 0. Host check of (M-RN): every numpy result is a nearest
value, 0 deviations. Negative control: the plain result taken as an upper bound is below z in 130,006 (×), 154,653
(/), 136,694 (+), 136,515 (−) cases.

**Lemma G**: 93,844 exact checks, 0 violations; 8 arguments with mu ≥ 1/2 raise ValueError; n ≤ 0 is treated as 1.
Negative control: `gamma_dot` (to nearest) is below the exact constant in 47,656 cases.

**Lemma Q**: 249,525 exact checks of the code's line `div_up(eta, sub_down(1.0, eta))`, 0 violations, 0 infinite q;
scalar and array calls agree. Negative controls: the quotient to nearest without steps is below η/(1 − η) in 163,495
cases; the old κ formula in 159,831, among them all 78,646 values 0 < η < 2⁻⁵⁴ (where it gives κ = 0).

**Lemma E**: 101,110 calls in 8 sets (typical values; tiny η with s = 0 and g = n = w = 1; η = 1 − k2⁻⁵³ with k up to
2⁵²; subnormal and tiny S; sums placed within a few ulps of Ω; s with an underflowing or overflowing square;
(w + n + 8) up to 2⁵² − 1 and g up to 2²⁴ − 1 for both flags; special values with S, s ∈ {0, ±0, T, Ω, +∞}), 101,010
exact comparisons with E: 0 violations of B ≥ E, 0 of σ ≥ E (the sum before the guard), 0 finite B with an infinite
s or S, B never nan, the code equal to up(σ) in all cases, 21 values of η outside [0, 1) or nan all give +∞, and
the three arguments outside (w + n + 8)u < 1/2 raise ValueError. (B/E − 1)/u lies in [10.45, 26.90] for
E ≥ 2⁻¹⁰⁰⁰. Observation for the remark of 2.5: B = +∞ with a finite σ in 883 cases, all with σ in the top eight
ulps below Ω. Under `np.errstate(all="raise")` three of four probe calls raise FloatingPointError (underflow).
Negative controls: NC-E1, the library with every outward step replaced by round to nearest (guard kept), gives
B < E in 13,874 cases (mostly subnormal S); NC-E2, the evaluation before 3.3.1.dev0, gives B < E in 33,587 and a
κ term below its exact value in 51,515 cases; its largest shortfall against E for η ≤ 1/2 and S ≥ 2⁻¹⁰⁰⁰ is 2.60u·S
(g = n = w = 1, real) and 3.45u·S (other cases), consistent with the context's "about 3.5u‖S‖".

**Corollary S4**: 240 cases. S = diag(labels) with integer labels in [−3, 3] (lattice 1), an exactly orthogonal
rational R block-diagonal in the sectors of S (Givens rotations with Pythagorean cosines), so that every column of R
is an exact eigenvector of S; X is R rounded, with the cluster columns mixed with columns of other sectors (s > 0)
and rescaled (η > 0); four kinds of 60 (rotated real, complex phase 0.6 + 0.8i, a signed unit basis giving η below
2⁻⁵⁴ in 10 cases, and mixing tuned to put the bound near half the lattice spacing); dense and sparse S, lattice
and `allowed_values`. The exact side: s* = ‖Q̂Q̂^H − P‖₂, η* = ‖X^H X − I‖₂, the eigenvalues m_j of X^H S X and
‖S‖₂ in mpmath; the certificate gets s and η two binary64 steps above them. Results: 0 violations of B ≥ E (exact),
of B ≥ Proposition 7 at the exact quantities + rnd at the given bounds, and of |m_j − q_j| ≤ B; 195 CERTIFIED,
45 INCONCLUSIVE, no certified value wrong; the smallest margin (B − Prop. 7 − rnd)/B is 15.3u. Negative control
NC-S4, the bound without the κ term: the exact deviations exceed it in 66 cases.

**Lemma V**: 24 MPS trial states (3 or 4 sites, bond dimensions 1 to 3, real and complex) for dense real, sparse real
and dense complex H, with H scaled by 2^h, h ∈ {0, ±40, ±300, 900}, and the first tensor by 2^k, k ∈ {0, ±30, ±200,
−500}; for each, `certify_variational` on `dataclasses.replace(state, contraction_error=e)` for 34 binary64 values of
e (x̲·2⁻ᵏ for k = 1..100; x̲(1 − 2⁻ᵏ) for k = 1..50, so that x̲ − e is tiny and den underflows; pred(x̲), x̲,
succ(x̲), 2x̲, 10³⁰⁰; T, 2⁻¹⁰⁶⁰, 2⁻⁶⁰⁰ so that e² underflows; the original contraction error), the four special values
+∞, nan, −1, 0, and up to three `np.float32` values. x̲, x̄ are recomputed with `norm2_lower`, `norm2_upper`
(deterministic), r, th_lo, th_hi and H̄ are read from the record. 567 binary64 cases with Rayleigh data (93 more had
none: the underflow check or a norm too small to resolve), 437 with a finite θ_d, 130 with θ_d = +∞: 0 violations of
θ_d ≥ (2r x̄ e + (H̄ + M)e²)/(x̲ − e)² (exact), 0 of x̲ > e, 0 of θ_d ≥ the Lemma 5 bound at the exact quantities
(437, mpmath), 0 failures of the hypotheses r ≥ r(ψ̂), x̄ ≥ ‖ψ̂‖ ≥ x̲, H̄ ≥ ‖H‖₂, M ≥ |θ(ψ̂)|; 528 worst-case
perturbations (real cases; directions from a projected-gradient search, then a rational ψ with ‖ψ − ψ̂‖ ≤ e checked
exactly): 0 with |θ(ψ) − θ(ψ̂)| > θ_d, the closest at 1 − 136u (e = x̲·2⁻⁶⁰, where Lemma 5 is tight to first order);
the exact source MPS (contracted in rationals) lies inside θ_d in all 204 checks. Code against the formula:
bit-identical in all binary64 cases. Special e: +∞ gives θ_d = +∞ (21 of 21); nan gives no term and
`contraction_error` = nan in the record (21 of 21); −1 and 0 give no term (21 each). Negative controls: NC-V1, the
formula to nearest without steps and guard, is below the exact right-hand side in 249 of 485 cases; NC-V2, the
denominator (x̄ + e)², is exceeded by an exact perturbation in 295 of 588. Finding (outside the statement's
hypothesis): with an `np.float32` e one to three binary32 steps below fl32(x̲), θ_d differs from the formula in 48 of
54 cases, is below the right-hand side in 24 (by a factor up to 3.76), 12 of them also below the Lemma 5 bound
at the exact quantities; no exact perturbation exceeded θ_d there.

**Totals.** 1,709,512 exact checks inside the hypotheses (N 1,264,326, G 93,844, Q 249,525, E 101,010, S4 240,
V 567), 0 violations; every negative control detected (8 of 8); expectations not met: 0.

**Limits of this check.** One host (binary64 long double, so the wider-type path of 2.7 is reasoning only); the
corollary's side uses mpmath, not rationals; Proposition 7, Theorem 1-fl (`inf_norm_upper`, `norm2_*`), the radius
of E-05 and the eigensolver allowance are taken as given, as the statement says, and only their outputs are
checked; the worst-case perturbations come from a search, so they are evidence, not a maximum; matrices are small
(N ≤ 16 for Lemma V, N ≤ 12 for S4).

## 6 Comparison with the original proof (read after sections 0 to 5 and the run were complete)

Sections 0 to 5 above were written and the script run before sections 2 to 6 of `docs/proofs/s4_quantum-numbers.md`,
its verify script and its tests were opened; they were not changed in substance afterwards (SHA-256 of sections 0 to 5
as then saved: d99d75574c780ab9221bde3efa6f057f93e0afd9524c815fc95acc4dbdc90b87). Correction of 2026-12-01, after
review of this document: sections 1, 2.7 and 5 first gave "36 of 54" float32 cases below the right-hand side of Lemma
V; 36 was the sum of two overlapping counters of the run (24 below the right-hand side, of which 12 also below the
Lemma 5 bound). The counts now read 24 and 12, the factor 3.76 (the largest over all 24 cases, now printed by the
script; 2.95 was the largest of the listed examples), and section 5 gives the wall time of the rerun that produced the
saved output (322 s; the first run took 173 s, with identical counts). Nothing else changed. Step by step:

1. Lemma N. The author argues from the nearest property (a finite succ(ẑ) strictly between ẑ and z would be nearer);
   section 2.2 argues from the midpoints. Same cases, same conclusion: subnormal results, results that round to ±0
   (|z| ≤ 2⁻¹⁰⁷⁵), overflow (z ≥ Ω + ulp(Ω)/2). The author does not note that faithful rounding suffices; that is a
   remark, not a gap. Neither proof uses a run-time check, so the citation of `ops_full_range` in (M-RN) stays a
   remark on the statement.
2. Lemma G. Same steps. The author writes m < 2⁵³ where the code's ValueError gives m < 2⁵²; both make ν exact.
   Section 2.3 adds that fl(1 − ν) is exact. Agree.
3. Lemma Q. Same steps (Sterbenz for η ≥ 1/2, 1 − η > 1/2 otherwise, d ≥ 2⁻⁵³ − 2⁻¹⁰⁶, Lemma N twice, the identity).
   The author bounds η/d < 2⁵⁴, section 2.4 by 2⁵³; both give a finite q. Agree.
4. Lemma E. The same induction over the same order of operations (the author's ē, σ, t_s, t_k, γ̄, r₁, c₂, r₂, ρ, T
   are steps 1 to 8 of section 2.5). Two differences, neither an error: (i) the author calls the doubling 2σ exact;
   it is exact unless 2σ > Ω, where it is +∞, which the author's next sentence ("an infinite operand propagates +∞")
   covers. (ii) The author's proof shows B ≥ T ≥ E for finite T and maps non-finite T to +∞; it does not prove, and
   does not need, the sentence "B = +∞ exactly when the computed sum is not finite". The guard overflow of section
   2.5 (b) is therefore in conflict with that sentence of the statement only. The author's run reports "+∞ in 33,
   all near the top of the range" without separating the two causes. Neither the proof nor section 4 mentions
   NumPy's error state.
5. Corollary S4. Same argument (R non-decreasing, η ↦ η(1 + η)/(1 − η) increasing, ‖S‖₂ ≤ ‖S‖_∞ for Hermitian S).
   Agree.
6. Lemma V. Same argument for the inequality (d ≤ x̲ − e, (x̲ − e)² ≥ d² ≥ den, the numerator by monotonicity, the
   steps, up). The author writes "2r is exact"; true unless r > Ω/2, where the code gives +∞ (or nan with x̄ = 0),
   stored as +∞; harmless. For the last sentence the author lists x̄, x̲, H̄ and M but not r ≥ r(ψ̂); with "r the
   stored residual radius" it is implicit that the stored radius bounds the residual of Lemma 5 (E-05: the radius
   at the exact θ̂). It should be named as a used fact, as in section 2.7. The author's proof does not treat the
   parenthetical on non-finite inputs, and section 4 of the original tests binary64 contraction errors in
   [10⁻¹⁴, 10⁻¹] only; the e = nan and `np.float32` findings of section 2.7 lie outside both. The gap stands; there
   is no error in the author's proof.
7. Section 4 of the original against section 5 here: consistent wherever they overlap (0 violations; both runs
   detect their negative controls, and two of the original's four, the product without the step and the old κ
   formula, have counterparts here). This run adds the overflow edge of the guard, subnormal S, every η = 1 − k2⁻⁵³ for
   k ≤ 100,000, the integer extremes, an end-to-end corollary against the exact quantities, worst-case perturbations
   for Lemma V and special and non-binary64 contraction errors.
8. Section 5 of the original: the series check of the identity agrees; "at most about 6u to first order" for the
   excess of q is consistent with the observed 4.52u (4.44u in the reduced original run); the κ term that the 3.3.0
   code computed as 0 for η = 2⁻⁶⁰ agrees with κ = 0 for all η ≤ 2⁻⁵⁴ found here.

**Original verify run (reduced).** `python docs/proofs/verify_s4_quantum-numbers.py --cases 20000 --seed 7` on this
host (2026-12-01, 3 s): Lemma N 20,000 per helper (six helpers), Lemma G 11,998, Lemma Q 2,037, Lemma E 2,037 (+∞ in
3), Lemma V 2,000 replica cases and 20 MPS library cases; 0 violations; controls detected 8,671 / 1,495 / 1,325 /
1,014; "OK".

## 7 Verdict and suggested edits

Lemma N AGREES-WITH-REMARKS; Lemma G AGREES; Lemma Q AGREES; Lemma E AGREES-WITH-REMARKS; Corollary S4
AGREES-WITH-REMARKS; Lemma V GAP (small). No ERROR, and no bound below its exact value inside the hypotheses
(1,709,512 exact checks). The proofs of the author and of this document agree step by step; the findings concern
sentences of the statement that neither proof covers and the code's handling of inputs outside the hypotheses.

Suggested edits (for the author; none changes the inequalities of Lemmas N to E or of Lemma V):

1. Code, `certify_variational`: convert the contraction error before use, `e = float(st.contraction_error)` (exact
   for binary16, binary32 and binary64; round a wider type upward or refuse it), and record
   `theta_source_vs_contracted` = +∞ (or refuse the state) for a nan or negative error, so that the record never
   claims coverage of the source without a term. A test with an `np.float32` error a few steps below fl32(x̲), and
   one with e = nan, would pin both.
2. Statement, (M-RN): delete `ops_full_range` or add that check to `fp.probe_float_environment` (correct rounding of
   × and / over the range, nextafter at 0, Ω and ±∞).
3. Statement, Lemma E: "B = +∞ when the computed sum is not finite or within eight ulps of Ω (the guard overflows)",
   or drop "exactly".
4. Proof, Lemma V: name r ≥ r(ψ̂) (the radius of E-05) among the facts used for the last sentence, and note that the
   doubling 2r is exact below Ω/2 only (above, +∞ is returned).
5. Optional: "NumPy's default floating-point error handling" in (M-RN) (under `under="raise"` the steps from 0
   raise); the docstring of `quantum_number_bound` could write the complex constant 2γ_{w+n+8}; the nan test for M
   could be explicit rather than resting on the argument order of `max`.

*Erratum to section 2.5, step 3 (wording only, found on re-reading; sections 0 to 5 are left as saved):* p =
`mul_up(s, s)` is +∞ exactly when s² > Ω − ulp(Ω)/2, not "for s² ≥ Ω − ...". Nothing else depends on it.

## Re-derivation of the resolution (2026-12-08)

Not a human check. Written from the current section 1 and the code of branch docs/d62-proofs only; the author's proof
of the resolution not read; the comparison follows below once written.

### Proofs

**Lemma C (the conversion).** Hypotheses: x of one of the listed types; binary64 round to nearest. Claim: f is the
least binary64 number ≥ x. Proof. Let f₀ = float(x). For a Python int, a Fraction or a finite Decimal converted to a
Fraction, float() rounds to nearest, so f₀ is one of the two neighbours of x and |f₀ − x| ≤ ulp; in particular
f₀ ≥ x or succ(f₀) ≥ x, and the test `f < x` at line 210 is exact (Python compares float with int and Fraction
exactly; NumPy integers are turned into Python ints at 185-186, finite Decimals into Fractions at 200). If f₀ ≥ x
then f₀ is the least binary64 ≥ x, because f₀ is a neighbour of x; if f₀ < x then succ(f₀) is the least binary64
≥ x, which is what 210-212 returns. For a binary16, binary32 or binary64 value float() is exact, so f = x. Above
the binary64 range float() raises OverflowError and 204-205 returns (+∞, True) for x > 0, which is the least
element of F that is ≥ x; for x < −Ω it returns (−Ω, True) — note −Ω is **not** ≥ x, so Lemma C's claim "least
binary64 ≥ x" fails there; but with `nonnegative=True` (every call site in the two bounds) such x is refused at
201-202, and without it the value is used only where a negative argument is refused downstream. Remark, not a
defect of the bounds, but the statement should say so. For nan, bool, timedelta64, datetime64, str, complex or any
other object, 181-183 and 188-189 and 208-209 return (+∞, False), as stated. The Decimal shortcuts at 195-198 are
upward: adjusted() > 308 implies |x| ≥ 10³⁰⁸ > Ω so (+∞, True) is correct for x > 0; adjusted() < −324 implies
0 < |x| < 10⁻³²³ < 2⁻¹⁰⁷⁴ wait — 10⁻³²⁴ < 2⁻¹⁰⁷⁴ ≈ 4.94·10⁻³²⁴, so adjusted() < −324 gives |x| < 10⁻³²⁴ < 2⁻¹⁰⁷⁴
and the return 2⁻¹⁰⁷⁴ is the least binary64 > x > 0: correct. The `nonnegative=True` test is on the exact value
(201 before the float at 203; for Decimal at 190-192 on the sign), so a negative value rounding to −0.0 is refused,
as the statement says. Lemma C **AGREES**, with the remark on x < −Ω.

**Lemma V (the Lemma 5 term).** Hypotheses: r, x̄, x̲, H̄, M finite binary64, r, x̄, H̄, M ≥ 0; e the output of
`_contraction_error_upper`. Step 1 (the earlier gap): `_contraction_error_upper` (226-234) calls
`upper_float(e, nonnegative=True)` and returns (∞, False) when `not ok or not f >= 0.0`. nan gives ok = False at
208-209 → e = ∞; a negative ε is refused at 201-202 → e = ∞; an np.float32 ε is a `numbers.Real` and float() of it
is exact, so f is a **Python float** — binary64 — and the subsequent `sub_down(xl, e)` runs in binary64. Both halves
of the earlier gap are closed by line 232 and the test at 233, and line 402 (`e = e_up`) makes the binary64 value
the one used. Step 2: e > 0 is tested at 400, so the recorded term exists; d = pred(fl(x̲ − e)) at 409 is ≤ x̲ − e
(Lemma N); if d ≤ 0 then den = 0 (410) and θ_d = ∞ (416), consistent with the claim "x̲ > e whenever θ_d is
finite" — indeed den > 0 forces d > 0 hence x̲ − e ≥ d > 0. Step 3: den = pred(fl(d·d)) ≤ d² ≤ (x̲ − e)² when
d > 0 (squaring is monotone on non-negatives). Step 4: the numerator at 412-413 is
succ(fl(succ(fl(2r·x̄))·e)) + … with every step `mul_up`/`add_up`, hence ≥ the exact 2r x̄ e + (H̄ + M)e² by
Lemma N and monotonicity of products and sums in non-negative arguments — all factors here are ≥ 0 (r, x̄, e > 0,
H̄ ≥ 0, M = max(|th_lo|, |th_hi|) ≥ 0 at 413). Step 5: `div_up` at 414 with den > 0 gives ≥ num/den ≥ the exact
quotient, since num ≥ exact numerator ≥ 0 and 0 < den ≤ (x̲ − e)². Hence θ_d ≥ (2r x̄ e + (H̄ + M)e²)/(x̲ − e)².
Needed hypotheses not in the statement: **2r must be exact**, which the statement does give ("2r is formed
exactly, or +∞ when r ≥ 2¹⁰²³"); but at 412 `2.0 * r_stored` is a plain multiplication — exact for r < 2¹⁰²³ and
+∞ otherwise, and then mul_up(∞, x̄) = ∞ unless x̄ = 0, where it is nan. x̄ = 0 is possible (a zero stored vector
gives norm2_upper = 0). Then num = nan and θ_d = nan, which line 417 maps to… `float(dth) if math.isfinite(dth)
else math.inf` — nan is not finite, so ∞ is recorded. The record is safe; the lemma's phrase "+∞ or nan, which the
record stores as +∞" covers it. Step 6 (the E-05 link): with r ≥ r(ψ̂), x̄ ≥ ‖ψ̂‖ ≥ x̲, e ≥ ‖ψ − ψ̂‖, H̄ ≥ ‖H‖,
M ≥ |θ(ψ̂)|, the right-hand side is monotone increasing in r, x̄, e, H̄, M and decreasing in x̲, hence ≥ the
Lemma 5 bound at the exact quantities, **provided x̲ ≤ ‖ψ̂‖ and ‖ψ̂‖ − e > 0**. The statement now names r ≥ r(ψ̂),
as the earlier remark asked. Monotonicity in e needs e ≥ ‖ψ − ψ̂‖ **and** ‖ψ̂‖ − e > 0: if e ≥ x̲ the computed
denominator is ≤ 0 and θ_d = ∞, so no claim is made. Lemma V **AGREES**.

**Corollary S4.** Hypotheses: s, η, S, S_r bound the stated quantities, η < 1, S Hermitian, c set, plus the
no-underflow hypothesis INT-01 for the formation of M. The code checks S = S^H exactly (216, `_is_hermitian`
180-186: a binary64 difference is 0 only for equal operands, so the check is exact), sets cplx from the vectors
and S (219), passes S_round = inf_norm_upper(S) ≥ ‖S‖_∞ (213, 227), and S_2 = S_inf or the caller's norm
(215), refusing (223-224) when Lemma C fails, when it is negative (`nonnegative=True` at 215) or when it is below
`_entry_bound_below(S)` = max_ij max(|Re|, |Im|) ≤ ‖S‖₂ (188-194; the inequality holds since |e_i^H S e_j| ≤ ‖S‖₂
and both real and imaginary parts are ≤ that modulus). By Lemma E the returned B ≥ E at the converted arguments,
and E is monotone increasing in s, η, S, S_r (each appears with a non-negative coefficient; η in η(1+η)/(1−η) and
in (1+η)), so B ≥ the Proposition 7 right-hand side plus rnd at the exact quantities. The INT-01 hypothesis is now
named in the statement, and the code checks it in part: `underflow_scan` of S and of the cluster vectors (225),
making the record INCONCLUSIVE with UNDERFLOW_RISK (240-243). Re-derivation of the sufficiency of the scan: a
product S_ik X_kj underflows only if |S_ik||X_kj| < 2⁻¹⁰²²; with both factors ≥ 2⁻⁹⁰⁰ the product is ≥ 2⁻¹⁸⁰⁰ —
**not** ≥ 2⁻¹⁰²². So the scan at 2⁻⁹⁰⁰ does **not** exclude underflow; it only excludes the easiest instances.
The statement is honest about this ("checks the hypothesis in part … the part of the no-underflow hypothesis that
the scan does not see … remains a hypothesis" — in c12_labels; here: "checks the hypothesis in part"). I verify the
earlier counterexample is caught: S = 5000·2⁻¹⁰⁷⁴ I has nonzero entries 5000·2⁻¹⁰⁷⁴ < 2⁻⁹⁰⁰, so the scan fires and
the record is INCONCLUSIVE, not CERTIFIED. Corollary S4 **AGREES-WITH-REMARKS** (the scan is a partial check, as
stated; a pair of entries each just above 2⁻⁹⁰⁰ still underflows — see Findings).

### Code

- Lemma C: `fp.py:169-213`; the 0-d unwrap `179-180`, the refusals `181-183`, the NumPy-integer exactification
  `185-186`, the Decimal path `187-200`, the sign test on the exact value `201-202`, the one upward step `210-212`.
- `_contraction_error_upper`: `variational.py:226-234` (line 232 the conversion, 233 the test). Call site: `400`
  (e > 0), `402` (e = e_up, binary64), `409` d = sub_down(xl, e), `410` den = mul_down(d, d) with the d > 0 guard,
  `412-413` the numerator (mul_up/add_up only), `414` div_up and the guard `up`, `416` the ∞ branch, `417` the
  nan → ∞ mapping in the record, `421-424` the note for an invalid error.
- Lemma E / Corollary S4: `eigenspace.py:163-166` (Lemma C with the sign test), `167-168` (refusal, η ∈ [0,1)),
  `169` q = η/(1−η) as a quotient (no cancellation), `170-175` the terms with one directed step each, `176-177` the
  final guard and the non-finite → ∞ mapping. Call site: `213` S_inf, `215` S_2, `216` Hermitian, `218` width,
  `219` cplx, `221-224` the refusals, `225` the underflow scan, `226-227` the bound, `228-231` the record fields,
  `240-243` INCONCLUSIVE/UNDERFLOW_RISK, `244-245` a non-finite bound → INCONCLUSIVE.

### Comparison with section 2 (read after the above)

**Lemma C.** The author's proof and mine agree throughout and in the same order: exactification of 0-d arrays, NumPy
integers and finite Decimals; the sign test on the exact value; exactness of float() for binary64 and for integers
below 2⁵³; nearest rounding otherwise; the exact comparison f < x; and the two cases f ≥ x (f is already least) and
f < x (succ(f) is least, because f was nearest). The author adds one justification I did not give: NumPy compares a
float with a *wider* NumPy float in the wider type, which contains every binary64 number, so the test is exact for
binary16/32 and for wider NumPy reals as well. That closes a case I had passed over silently.

On the Decimal shortcuts the author is more careful than I was about the direction of the second one: for adjusted
exponent a < −324 the proof returns 2⁻¹⁰⁷⁴ for x > 0 **and −0 for x < 0**, and states that in each case the value is
the least binary64 ≥ x. For x < 0 with |x| < 10⁻³²⁴, −0 is indeed the least binary64 ≥ x. My paragraph treated only
the positive case (and contained a false start on 10⁻³²⁴ versus 2⁻¹⁰⁷⁴ that the author's inequality 10⁻³²⁴ < 2⁻¹⁰⁷⁴
settles in the same direction). Agreed.

On x < −Ω the author states the behaviour plainly — OverflowError, "−Ω for x < 0" — and asserts it is the least
binary64 ≥ x. That is correct, and my Finding 2 already withdrew the suspicion: −Ω ≥ −10⁴⁰⁰. My remark stands only as
wording: the statement should say the overflow branch returns −Ω and flags ok = True, since a reader who expects
"least binary64 ≥ x" to be attainable may be surprised that it is not the rounded value of x. No disagreement on the
mathematics.

**Lemma V.** The author's proof is mine, with the same chain: d > 0 ⟹ x̲ − e ≥ d > 0 (Lemma N); (x̲ − e)² ≥ d² ≥ den
by monotonicity of squaring on non-negatives and Lemma N; the numerator at least 2 r x̄ e + (H̄ + M)e² by Lemma N and
monotonicity in non-negative arguments; div_up and then up(), which does not decrease a non-negative finite number;
and +∞ when d ≤ 0 or den ≤ 0. The author's treatment of 2r is sharper in one detail: "2r is exact below Ω/2; above,
2r = +∞ and θ_d = +∞". I had traced the sub-case x̄ = 0, where mul_up(∞, 0) is nan rather than +∞, and noted that
line 417 maps a non-finite θ_d to +∞ so the record is safe. The author's sentence does not name that sub-case; it is
covered by the statement's own phrase "+∞ or nan, which the record stores as +∞", so this is a completeness remark on
the proof, not a defect. The final sentence of the author's proof names exactly the monotonicity hypotheses I needed,
including x̲ ≤ ‖ψ̂‖ and ‖ψ̂‖ − e ≥ x̲ − e > 0, and r ≥ r(ψ̂) via E-05.

**Corollary S4.** Here the author supplies the piece I had left as an assertion: for Hermitian S,
‖S‖₂ ≤ (‖S‖₁‖S‖_∞)^(1/2) = ‖S‖_∞, which is why one call of `inf_norm_upper` legitimately serves as both S and S_r.
My re-derivation used ‖S‖₂ ≤ ‖S‖_∞ without proof. The rest coincides: 2κ + κ² = η/(1 − η), monotonicity of
η ↦ η(1 + η)/(1 − η) on [0, 1), monotonicity of R in s, η, S, the exact Hermitian test (a − b = 0 only for a = b) and
the consistency refusal via |S_ij| ≤ ‖S‖₂. The author's proof does not discuss the 2⁻⁹⁰⁰ scan at all — it assumes
INT-01 as a hypothesis — which is consistent with my Finding 1: the scan is a partial check of a hypothesis the proof
simply takes, and nothing in section 2 claims otherwise.

### Runs

Scale 1, seed 20261208. Section B: checked 14953, observations 2280, violations 0, exceptions of the code under test
0, script errors 0. The printed observations are the two expected kinds: a Decimal with exact value 0 passing the
non-negativity test (`Decimal('-0.0000')`), and θ_d non-finite, which the statement allows as +∞. No case inside the
hypotheses gave a bound below the exact quantity.

Negative controls. NC-B1 (upper_float without the step up) detected 1497 of 3000; the misses are inputs where
float(x) is already ≥ x (exact conversions, and roundings that happen to go up), so the inequality has slack there and
the control is informational on those inputs. NC-B3 (the cancelling κ formula of 3.3.0) detected 1621 of 2000 and
NC-B4 (η/(1 − η) to nearest) detected 1459 of 3000, with the same reading: the misses are the inputs where the
deleted directed step was not needed.

Two controls detected nothing. **NC-B2** (denominator rounded to nearest, guard up() kept) detected 0 of 1500 and
**NC-B2′** (same, without the final up()) detected 0 of 4000. These are informational, not ill-posed: the bound has
structural slack at that point. The four directed steps of the numerator and the quotient, plus the guard
`up()` = (1 + 8u) at `variational.py:414`, leave about 9u of relative slack, while one subtraction and one squaring
rounded to nearest lose at most about 3.1u. So no admissible input makes the inequality tight enough for the
perturbation to cross it, and the control cannot fire — the inequality is simply not tight there. NC-B2′ shows the
same with the guard removed, which drops the slack by 8u and still leaves about 1u against 3.1u… that margin is not
in fact comfortable, and the run's 0 of 4000 is therefore weaker evidence than NC-B2's: it says the sampled inputs
did not reach the tight corner, not that none exists. I record NC-B2′ as **informational with an open question**
rather than as a settled slack argument; it is a candidate for a targeted search over near-tight d and den.
**NC-B5** (the eigensolver allowance lowered to g²u) detected 400 of 400 but is marked informational: the constant is
an assumption on LAPACK, not a rounded quantity, so the comparison is a tautology and tells us nothing about the
rounding analysis. The run's "expectations not met: 1" is NC-B2′ under this reading.

### Findings

1. **The 2⁻⁹⁰⁰ scan does not exclude underflow in fl(X^H S X).** Unchanged, and confirmed by section 2, which
   assumes INT-01 outright. Exact instance: S = 2⁻⁶⁰⁰ I₂ with cluster components 2⁻⁶⁰⁰; every scanned magnitude is
   ≥ 2⁻⁹⁰⁰, the scan is empty, yet S₁₁X₁₁ = 2⁻¹²⁰⁰ flushes. Observation, not a violation; a sound pairwise criterion
   is min|S| · min|X| ≥ 2⁻¹⁰²².
2. **Lemma C for x < −Ω.** No finding; section 2 states the branch explicitly and −Ω ≥ x holds. Remark on wording
   only. None.
3. **Earlier gap of Lemma V (nan, np.float32):** resolved, as before (`variational.py:232-233`, `402`). None.
4. **2·r_stored with x̄ = 0.** The author's "2r = +∞ and θ_d = +∞" omits the nan sub-case; the statement covers it
   and line 417 maps it to +∞. Completeness remark on the proof. None.
5. **NC-B2′ (denominator to nearest, no final guard) detected nothing in 4000 cases.** The slack argument that makes
   NC-B2 informational leaves only ≈1u against ≈3.1u once the (1 + 8u) guard is removed, so the absence of detection
   is not explained by slack. Either the sampler does not reach the tight corner or the remaining margin is larger
   than this crude count suggests. Open; no counterexample in hand.

### Verdict

- **Lemma C:** AGREES-WITH-REMARKS (the author's wider-type comparison argument adopted; the x < −Ω branch is correct
  and should be named in the statement). Earlier finding **RESOLVED**.
- **Lemma V:** AGREES — the author's proof is mine, with 2r handled more briefly; the x̄ = 0 nan sub-case is covered
  by the statement. Earlier finding **RESOLVED**.
- **Corollary S4:** AGREES-WITH-REMARKS — section 2 supplies ‖S‖₂ ≤ ‖S‖_∞ for Hermitian S, which I had assumed;
  remark unchanged: INT-01 is a hypothesis and the 2⁻⁹⁰⁰ scan checks it only in part (Finding 1). Earlier finding
  **RESOLVED** for the parts it named.

**Verdict: AGREES-WITH-REMARKS; the earlier Lemma V gap is RESOLVED; one control (NC-B2′) left open.**
UNVERIFIED (D-12).

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**Changed part 1: Lemma C now also states the branch below −Ω (f = −Ω, the most negative finite binary64 number).**
The lemma now reads, for the accepted input types, that `fp.upper_float(x)` returns (f, True) with f the least
binary64 number ≥ x, **or f = +∞ above the binary64 range, or f = −Ω below −Ω**. The addition to be checked is the
third alternative, and whether it is consistent with "f ≥ x" — which it is **not**, and the lemma's new wording is
careful to present it as a separate alternative rather than as an instance of "the least binary64 number ≥ x". I
check the code, then the consistency with every user of the lemma.

*What the code does below −Ω.* Let x be real with x < −Ω, where Ω = (1 − 2^-53)·2^1024 is the largest finite binary64
number. Three routes reach the result.

(i) *x a finite Decimal with adjusted exponent > 308 and negative sign* (line 195–196). `x.adjusted() > 308` means
|x| ≥ 10^309 > Ω ≈ 1.7977·10^308, and `neg` is true, so line 196 returns `(-float(np.finfo(np.float64).max), True)` =
(−Ω, True). Correct per the new wording. Note the condition is a *sufficient* test for |x| > Ω, not a necessary one:
a Decimal with adjusted exponent exactly 308 and |x| > Ω (say x = −1.8E+308) falls through to `Fraction(x)` at line
200, then `float(x)` at 203 raises `OverflowError`, caught at 204, and line 205 returns
`(-float(np.finfo(np.float64).max), True)` = (−Ω, True) since x > 0 is false. Same answer by the other route.

(ii) *x a Python int or Fraction below −Ω* (line 203 → 204–205). `float(x)` raises `OverflowError` for an integer or
Fraction beyond the binary64 range; line 205 returns (−Ω, True) when `x > 0` is false. Correct.

(iii) *x a float or a NumPy floating scalar.* A binary64 float cannot be below −Ω and finite; it is either ≥ −Ω or
−∞. For −∞, `float(x)` = −∞, `math.isnan` false, and `f < x` is false (−∞ < −∞ is false), so line 213 returns
(−∞, True) — which the docstring and the lemma describe as "(x, True) for an infinite float". A NumPy float128 scalar
below −Ω would convert by `float(x)` to −∞ (not an OverflowError in NumPy), giving (−∞, True), **not** (−Ω, True); but
float128 is a `numbers.Real` of another type and the lemma explicitly claims nothing for such types (the wording
added 2026-12-03). Within the stated types, (iii) raises no issue.

*Is the returned value a bound?* For x < −Ω, f = −Ω satisfies **f > x**, so f ≥ x: the value **is** an upper bound on
x in the ordinary sense. The subtlety the new wording guards against is only that f is not the *least* binary64
number ≥ x — the least such number does not exist in F ∪ {+∞} restricted to the finite part, but it does exist in
F ∪ {±∞}, namely −Ω's predecessor direction… more precisely: the binary64 numbers ≥ x for x < −Ω are all of F
together with +∞, and the least of them is the most negative finite binary64 number, which **is** −Ω. So in fact
f = −Ω **is** the least binary64 number ≥ x, exactly. The branch is therefore not an exception to "the least binary64
number ≥ x" at all; it is an instance of it. The new wording states it separately, which is harmless and is a
clarification rather than a weakening. **Lemma C's claim f ≥ x holds in this branch, and the returned f is the least
such.** Established.

*Why the branch has to be stated.* Without it a reader could expect −∞ below −Ω (by symmetry with +∞ above Ω), and
−∞ would also satisfy… no: −∞ is **not** ≥ x, so −∞ would be a **violation** of Lemma C. The code's choice (−Ω) is
the correct one and the symmetric choice (−∞) would be wrong. So the branch is not cosmetic: it records that the
asymmetry is deliberate. This also explains `fp.lower_float`'s documented edges (215–229): `lower_float(x)` =
−`upper_float`(−x), so for x above Ω it returns (Ω, True) — the greatest binary64 number ≤ x, again correct and
again not ±∞ — and for x below −Ω it returns (−∞, True), which **is** ≤ x, correct. The two functions are each
outward on their own side and neither returns a value that crosses x.

*Interaction with `nonnegative=True`.* The sign test at lines 191–192 (Decimal) and 201–202 (everything else) runs on
the exact value **before** the conversion to binary64, so a negative x is refused with (+∞, False) whatever its
magnitude, including x < −Ω. (+∞, False) is a refusal; the callers treat `ok = False` as a failed conversion. So the
−Ω branch is reachable only with `nonnegative=False`. Lemma E and Lemma V both call with the sign test
(`quantum_number_bound` converts "with the sign test"; `_contraction_error_upper` likewise), so **no statement of
this document ever receives f = −Ω**: a negative argument is refused first and the bound becomes +∞. This is worth
recording because it means the new branch, while correct, is not load-bearing for Lemma E or Lemma V. It is
load-bearing for `lower_float` (which negates and so turns the +Ω branch of `upper_float` into its own) and for any
caller that converts a possibly-negative quantity without the sign test.

*Edge values, exactly.* Ω = 2^1024 − 2^971 = 1.7976931348623157·10^308. The branch tests:
`x.adjusted() > 308` for a Decimal catches every |x| ≥ 10^309; the `OverflowError` route catches every int/Fraction
with |x| ≥ 2^1024 − 2^970 (the rounding boundary above which `float()` overflows), i.e. every x strictly below
−(2^1024 − 2^970). Between −(2^1024 − 2^970) and −Ω, a Fraction converts by `float(x)` to exactly −Ω (round to
nearest), and then `f < x` is false (−Ω ≥ x is false here? no: x < −Ω means x is more negative, so −Ω > x, so
`f < x` is false), and line 213 returns (−Ω, True) — the correct least binary64 number ≥ x. So all three sub-ranges
agree. Checked exactly: for x = Fraction(−(2^1024 − 2^970) + 1, 1), `float(x)` = −Ω (the value rounds to the nearest
binary64, which is −Ω since the halfway point is 2^1024 − 2^970), `f < x` is false, return (−Ω, True). ✓.

**Changed part 2: the functions and constants newly named in the code mapping.**

*`fp.U = 2^-53` (34).* The binary64 unit roundoff under round to nearest, model (M-RN). Exact. Used in Lemma E's
10g²u term and in `_GUARD`. Agrees.

*`fp._GUARD = 1 + 8U` (35).* 8u = 2^-50; 1 + 2^-50 is exactly representable. `up(x) = float(x)*_GUARD + 0.0` (232–234)
rounds once, giving ≥ x(1 + 8u)(1 − u) ≥ x(1 + 6u) for x ≥ 0. Lemma E says "the final guard `up` of the code is not
used in the account", so for Lemma E the guard is pure slack (the account is complete without it) — which is the
strongest possible position: the bound is established from the `nextafter`-stepped operations alone, and `up` only
widens it. Lemma V **does** use `up` at the end (θ_d = `up`(succ(fl(N/den)))); there the account already has the
succ, so `up` is again slack on top of an established bound. **Direction: upward for non-negative arguments.**
Agrees. Remark: `up` is not an upper bound for a negative argument (it multiplies by 1 + 8u, moving a negative value
down); every use in this document is on a non-negative quantity (θ_d ≥ 0, B ≥ 0).

*`fp.UNDERFLOW_THRESHOLD = 2^-900` (52).* Exact. The default threshold of `underflow_scan`, which Corollary S4 names:
`certify_quantum_numbers` "checks the hypothesis in part by `fp.underflow_scan` of S and of the cluster vectors (a
nonzero entry below 2⁻⁹⁰⁰ makes the record INCONCLUSIVE with reason code UNDERFLOW_RISK)". The word "in part" is
exact and necessary: as I show in Findings (S2), two scanned quantities each ≥ 2^-900 can have a product that is
subnormal, so the scan does **not** establish INT-01 for the products that form M = XᴴSX. **Direction:** a refusal
(INCONCLUSIVE), the safe side. Agrees-with-remarks — the statement's own hedge "in part" is what makes it correct.

*`fp.norm2_upper(v)` (451–461).* Returns `s·(1 + γ_{n+2})·_GUARD + norm_underflow_term(_real_components(v))` with
s = fl(‖v‖) from `np.linalg.norm`, after `binary64` (457) and `check_guard_range` (459, raising above 2^26). The
claim is s·(1 + γ_{n+2})(1 + 8u) ≥ ‖v‖ up to the additive underflow term. Standard-model sketch: with the n squares,
n − 1 additions and one square root, each rounded once, the computed s satisfies s ≥ ‖v‖(1 − γ_{n+2})-ish, hence
‖v‖ ≤ s/(1 − γ_{n+2}) ≤ s(1 + γ_{n+2} + γ²…) — and since (1 − γ)(1 + γ) = 1 − γ² < 1, the factor (1 + γ_{n+2}) alone
is **not** obviously enough; the further `_GUARD = 1 + 8u` supplies the γ² and the square-root rounding. For
n ≤ 2^26 and u = 2^-53, γ_{n+2} ≤ (2^26 + 2)·2^-53/(1 − …) ≈ 2^-27, so γ² ≈ 2^-54 < 8u = 2^-50 — the guard covers it
with a factor of 16. The additive term covers the squares that underflow (INT-05). **Direction: upward.** Agrees.
Lemma V uses it as x̄ ≥ ‖ψ̂‖.

*`fp.underflow_scan(parts, threshold)` (593–609).* For each (name, array[, threshold]) it calls `tiny_nonzero(arr,
thr)` and, when that returns a finding, records it with `where` and `threshold`. An **empty list** means every
nonzero magnitude scanned is at or above its threshold. Two properties matter. (i) The scan is over **what was
passed**: `certify_quantum_numbers` passes S and the cluster vectors, so quantities not passed (intermediate
products, the eigenvector matrix of the compression, …) are not covered — the docstring says "the hypothesis holds
for what was scanned", which is exactly right. (ii) A per-part threshold overrides the default (line 603), so a
caller can tighten or loosen it; loosening it would weaken the check silently. **Direction:** a finding list that
drives a refusal; the safe side. Agrees — the function's contract is stated precisely and matches Corollary S4's
"in part".

*`fp.up(x)` (232–234).* As above. Agrees-with-remarks (non-negative arguments only).

### Code

`certify_ed/fp.py`, `upper_float` at 83b6907 — the branches Lemma C names:

* 179–180: a 0-d NumPy array is unwrapped to its scalar.
* 181–183: a bool, `np.bool_`, `np.timedelta64`, `np.datetime64`, or anything that is neither `numbers.Real` nor
  `decimal.Decimal` → (+∞, False). This is the "(+∞, False) for … a bool, a NumPy duration or date, a string, a
  complex value or any other object" of Lemma C. A complex value is not a `numbers.Real`, so it lands here. ✓
* 185–186: `np.integer` → Python `int`, exact (and the comment notes the least int64 would overflow on negation —
  which is `lower_float`'s concern).
* 187–200, the Decimal branch: nan → (+∞, False) at 188–189; the sign at 190; `nonnegative` refusal at 191–192;
  infinities mapped to float infinities at 193–194; **the above-Ω branch at 195–196**, returning (+∞, True) for
  positive and **(−Ω, True) for negative — the branch Lemma C now states**; the below-2^-1074 branch at 197–198,
  returning 2^-1074 for positive and −0.0 for negative (both correct least-upper-bounds: for 0 < x < 2^-1074 the
  least binary64 ≥ x is 2^-1074; for −2^-1074 < x < 0 it is −0.0, which equals 0 ≥ x); otherwise an exact `Fraction`
  at 200.
* 201–202: the sign test on the exact value, before `float()`.
* 203: `f = float(x)` — exact for binary16/binary32/binary64 values and for integers below 2^53.
* 204–205: `OverflowError` → (+∞, True) when x > 0, **(−Ω, True) otherwise — the same branch by the other route**.
* 206–207: other conversion errors → (+∞, False).
* 208–209: nan → (+∞, False).
* 210–212: `f < x` (the comparison is exact: int/Fraction against float in Python, NumPy floats in the wider type)
  → one step up with over/underflow ignored (the step to +∞ and the step to 2^-1074 are the intended values).
* 213: return (f, True).

Mapping of the statements (section 3 of the document) to lines:

| statement | code, lines |
|---|---|
| Lemma N | `fp.add_up`, `add_down`, `sub_up`, `sub_down`; `fp.mul_up` 154–156, `mul_down`, `div_up` 164–166 |
| Lemma G | `fp.gamma_dot_up` 114–123 (ν exact at 119, `sub_down` and `div_up` at 122, doubling at 123) |
| Lemma Q | `eigenspace.quantum_number_bound`, `q = div_up(eta, sub_down(1.0, eta))` |
| **Lemma C** | **`fp.upper_float` 169–213**; the −Ω branch at **196** and **205**; `variational._contraction_error_upper` |
| Lemma E | `eigenspace.quantum_number_bound`; `certify_quantum_numbers` (the call with `S_round=inf_norm_upper(S)`) |
| Lemma V | `variational._contraction_error_upper`; `certify_variational`, the block after `if e_up > 0` |

Newly named helpers, by line: `fp.U` 34, `fp._GUARD` 35, `fp.UNDERFLOW_THRESHOLD` 52, `fp.up` 232–234,
`fp.norm2_upper` 451–461, `fp.underflow_scan` 593–609. `norm2_upper` enters Lemma V as x̄; `underflow_scan` and
`UNDERFLOW_THRESHOLD` enter Corollary S4's INT-01 check; `up` is the final guard of Lemma V and the unused final
guard of Lemma E; `U` and `_GUARD` are the constants of both.

### Findings

**S1 (the new branch is correct, and the symmetric alternative would be wrong — exact instance).** For
x = Fraction(−2^1024, 1) (exactly −2^1024, below −Ω = −(2^1024 − 2^971)), `float(x)` raises `OverflowError`, line 205
returns (−Ω, True), and −Ω = −1.7976931348623157·10^308 > −2^1024 = x, so f ≥ x. ✓. Had the code returned −∞ by
symmetry with the +Ω branch, the result would satisfy f = −∞ < x, violating Lemma C's "f ≥ x". So the asymmetry is
required, and stating it in the lemma is a genuine addition. The same with a Decimal: x = Decimal("-1E+400") has
`adjusted()` = 400 > 308 and `is_signed()`, so line 196 returns (−Ω, True). ✓

**S2 (remark, `UNDERFLOW_THRESHOLD` does not by itself give INT-01).** Corollary S4 says the hypothesis is checked
"in part" by `underflow_scan` at 2^-900. Exact instance showing the "in part" is necessary: let g = 1, n = 2,
S = diag(2^-900, 0) (Hermitian, both entries exact binary64 numbers, the nonzero one exactly at the threshold, so the
scan reports nothing), and the cluster vector x = (2^-900, 0)ᵀ (likewise exactly at the threshold, nothing reported).
Then M = XᴴSX has the single entry 2^-900·2^-900·2^-900… more simply, the product S₁₁·x₁ = 2^-1800 is below
2^-1074 and **underflows to 0** in binary64, so the relative model fl(ab) = ab(1 + δ) fails for it (the absolute
error is the whole value, 2^-1800, not a relative u). The scan found nothing, yet a product in the formation of M
underflowed. The rounding term of Lemma E (γ·S_r(1 + η)g) is relative and does not cover this. The statement is saved
by its own hedge ("in part") and by the fact that the omitted quantity here is 2^-1800, far below the additive terms
of any bound that reaches a record — but the **step** "the scan establishes INT-01" is not available. Reported as a
remark on the constant and on the wording "checks the hypothesis in part", which I find accurate; a reader who drops
"in part" would be wrong.

**S3 (remark, the −Ω branch is unreachable from Lemma E and Lemma V).** Both call `upper_float` with the sign test
(`nonnegative=True`), and lines 191–192 and 201–202 refuse every negative x with (+∞, False) **before** the
magnitude is examined. So no argument of `quantum_number_bound` or of `_contraction_error_upper` can return −Ω: the
record gets +∞ and the bound is +∞. Exact instance: s = −1.0 gives (+∞, False) at line 202, so B = +∞ by Lemma E's
refusal list. The new branch is therefore load-bearing only for callers without the sign test and for
`fp.lower_float` (215–229), which negates and so converts the +Ω branch of `upper_float` into its own (Ω, True)
return above Ω. Observation; it means the change cannot alter any value Lemma E or Lemma V produces.

**S4 (remark, `float128` and other `numbers.Real` types).** Lemma C's wording added 2026-12-03 ("A `numbers.Real` of
another type is converted by its own float() and compared with the result by its own comparison; Lemma C claims
nothing for such types") covers the gap I would otherwise report here: for `np.float128` with a value below −Ω,
`float(x)` yields −∞ rather than raising, `f < x` compares −∞ < x in the wider type and is **true**, so line 212
steps −∞ up to −Ω by `np.nextafter`, giving (−Ω, True) — which happens to be correct. For a type whose `float()` or
comparison is not faithful the result is unconstrained, and the lemma says so. No violation inside the stated types.
Observation.

**S5 (remark, the below-2^-1074 Decimal branch and −0.0).** Line 198 returns `(-0.0, True)` for a negative Decimal
with adjusted exponent < −324. −0.0 = 0 ≥ x for every x < 0, so it is a correct (and least) upper bound. Note it is
−0.0 and not +0.0; `lower_float` normalises its own result with `+ 0.0` (line 229) but `upper_float` does not, so a
caller that formats or compares the sign bit sees −0.0 here. Harmless for every comparison (−0.0 == 0.0) and for
every arithmetic use in Lemma E (where it would be refused by the sign test anyway). Observation.

**S6 (nothing found against the changed statement).** Searching for an x of an accepted type for which
`upper_float(x)` returns an f with f < x, or claims `ok = True` for a refusable input: none. At the edges checked
exactly: x = −2^1024 (S1), x = Decimal("-1E+400") (S1), x = Fraction(−(2^1024 − 2^970) + 1, 1) (the gap between the
overflow boundary and −Ω — returns −Ω by the `f < x` route, correct), x = −Ω itself (float, `f < x` false, returns
(−Ω, True) = (x, True), exact), x = −∞ (returns (−∞, True), and −∞ ≥ −∞), x = Decimal("-1E-400") (returns (−0.0,
True), and −0.0 ≥ x), x = 2^53 + 1 as a Python int (`float` rounds to 2^53, `f < x` true, one step up to 2^53 + 2 ≥ x,
correct). **none.**

### Verdict

Changed part 1 (Lemma C states the branch below −Ω, f = −Ω): AGREES — −Ω is the least binary64 number ≥ x for every
x < −Ω, both routes of the code (the Decimal `adjusted()` test at line 196 and the `OverflowError` handler at line
205) return it with ok = True, and the symmetric choice −∞ would violate f ≥ x (S1); the branch is unreachable from
Lemma E and Lemma V because of their sign test (S3).
Changed part 2a (`fp.U`, `fp._GUARD`): AGREES — exact values, `up` ≥ ·(1 + 6u) on non-negative arguments, pure slack
in Lemma E's account.
Changed part 2b (`fp.UNDERFLOW_THRESHOLD`): AGREES-WITH-REMARKS — exact and used as a refusal, but the scan at
2^-900 does not by itself establish INT-01 for products; Corollary S4's "in part" is what makes the statement correct
(S2).
Changed part 2c (`fp.norm2_upper`): AGREES — (1 + γ_{n+2})·_GUARD covers the relative errors with the γ² term inside
the guard, the additive underflow term covers INT-05, and the range guard fires at 2^26 before anything is computed.
Changed part 2d (`fp.underflow_scan`): AGREES — an empty list means exactly "every nonzero magnitude scanned is at or
above its threshold", which is what Corollary S4 claims of it.
Changed part 2e (`fp.up`): AGREES-WITH-REMARKS — upward for non-negative arguments only; every use here qualifies.
**Verdict: AGREES.**

## Further re-derivation of the merged changes: the label code (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the changed passage of Corollary S4 in section 1 (the replacement of the no-underflow hypothesis
INT-01 by the condition of Lemma F, the restriction of the scan to S, the finiteness test on M̂, and the sentence
that the labels are decided in exact rational arithmetic), and the changed code it maps to, namely
`eigenspace.certify_quantum_numbers`, `eigenspace._exact_real`, `eigenspace._label_decision`,
`eigenspace._record_labels`, `eigenspace._sci` and `fp.umin_term`, read against the cited statement of
`docs/proofs/labels_underflow.md` (Lemmas X, A, I, K, F, Corollaries S4′ and C12′, Assumption C), taken as given.
Lemmas N, G, Q, C, E and V of section 1 are untouched by the diff.

### Proofs

**The hypothesis exchange in Corollary S4.** The old text: "the rounding term covers the formation of M only under
the no-underflow hypothesis INT-01 ... `certify_quantum_numbers` checks the hypothesis in part by
`fp.underflow_scan` of S and of the cluster vectors". The new text: it covers the formation "when every nonzero
entry of S has components 0 or at least 2⁻⁹⁰⁰ in modulus and the computed M̂ is finite, for cluster vectors of any
magnitude (Lemma F and Corollary S4′ ...)", checked by the scan of S and by the finiteness of M̂.

Read against the cited Lemma F, the new text is a correct citation. Lemma F's hypotheses are: S stored Hermitian,
finite after `precision.summed`, every entry with real and imaginary parts 0 or ≥ 2⁻⁹⁰⁰ in modulus; w_S the largest
stored-entry count per row; X an n × g binary64 matrix; η ≥ ‖X^H X − I‖₂ with η < 1; S_r ≥ ‖S‖_∞; w_S ≤ n ≤ 2²⁶;
g < 2²⁴; Assumption C for complex data; M̂ finite. Its conclusion is ‖M̂ − X^H S X‖₂ ≤ γ S_r (1 + η) g with
γ = γ_{w_S+n+4} (real) or 2γ_{w_S+n+8} (complex), and the cited wording states explicitly that this "is the first
part of the rounding term of Lemma E of `s4_quantum-numbers.md`". Lemma E's rounding term is γ S_r(1 + η)g +
10g²u S_r(1 + η) with γ "the exact constant of Lemma G for w + n + 4 (γ_{w+n+4} for real arithmetic, 2γ_{w+n+8} for
complex arithmetic)" — the same constant, with w of Lemma E being Lemma F's w_S. The match is exact, constant for
constant. So the first part of the rounding term of Lemma E covers the formation of M̂ precisely under Lemma F's
hypotheses, and "for cluster vectors of any magnitude" is the cited lemma's own phrase ("with no hypothesis on the
magnitude of the entries of X, of Y or of the products"). The exchange is licensed.

What the exchange *costs*: INT-01 was a hypothesis on the products of the formation; Lemma F's is a hypothesis on
the entries of S plus finiteness of M̂. Neither implies the other, so this is a genuine replacement, not a
weakening or a strengthening of one hypothesis by another. The cited Corollary S4′ makes the replacement; this leg
takes it as given and checks only that the document's text and the code realise it.

**What the code must now enforce, and does.** Corollary S4′ names three checks: the scan of S alone, the
finiteness of M̂, and n ≤ 2²⁶ against `fp.GUARD_RANGE_MAX`. In `certify_quantum_numbers` at 3cd2d34:

- `gr = [] if refused else guard_range_findings(n=n, where="certify_quantum_numbers")`, followed by the branch
  `elif gr: INCONCLUSIVE, reason_code="FP_GUARD_RANGE"`. This is the n ≤ 2²⁶ check, new in this change and named by
  Corollary S4′. It precedes the uf scan and every label branch.
- `uf = underflow_scan([(name, S)]) if underflow_check and not (refused or gr) else []` — S only. The cluster
  vectors are gone from the list, as Corollary S4′ says ("the cluster vectors are no longer scanned"). Corollary
  S4′'s requirement on the scan — "the scan has to flag at least every nonzero S whose components are all below
  2⁻⁹⁰⁰ (it flags more)" — is a property of `fp.underflow_scan`, which is not in the diff; the cited corollary
  asserts it and this leg does not re-derive it. The code's reason text now says "a nonzero real or imaginary part
  of an entry of S lies below 2⁻⁹⁰⁰", which matches Lemma F's hypothesis (on components, not on moduli of entries)
  and is the stronger, safer reading.
- `finite_M = bool(np.all(np.isfinite(M)))` computed after both the product and the symmetrisation, with the branch
  `elif not finite_M: INCONCLUSIVE` placed before the three label branches. Corollary S4′: "and by the finiteness
  of M̂ (INCONCLUSIVE otherwise)". Match.

Three further points of the code that bear on soundness:

- `bound = math.inf if refused or gr or uf else quantum_number_bound(...)`. The bound is +∞ in every refused or
  flagged case, so even if a later branch were reached the comparison with half the spacing could not succeed:
  `_label_decision` with B = +∞ fails `_exact_real` (not finite) and returns ok = False with a reason. Defence in
  depth.
- `est = np.sort(np.linalg.eigvalsh(M)) if finite_M else np.full(len(ec.members), np.nan)` and
  `"estimates": est.tolist() if finite_M else None`. No estimate derived from a non-finite M̂ reaches the record
  or the decision. Note that `np.linalg.eigvalsh` is not called at all when M̂ is not finite, which also avoids an
  unspecified LAPACK result; the cited Lemma F requires M̂ finite before its conclusion applies, so calling the
  eigensolver on a non-finite M̂ would be outside every hypothesis.
- `with np.errstate(over="ignore", invalid="ignore")` around the formation of M. Suppressing the warning changes no
  value; the test is on the values afterwards. Safe.

**Lemma X and the exact decision (the new sentence "and decides the labels in exact rational arithmetic (Lemma X
there)").** The code replaced two binary64 snap-and-compare blocks by one call to `_label_decision`. Checking the
code against the cited Lemma X:

- "the function reads `est` through `np.asarray(est, dtype=float)`, so a wider value is rounded first and is
  outside the lemma": the code has `np.asarray(est, dtype=float).ravel()`. Match, including the consequence that a
  binary128 input is rounded to nearest before the exact arithmetic begins — the lemma says so and excludes it.
- "either L a lattice spacing or V a set of allowed values, each given as a Python int, float, Fraction or Decimal,
  a NumPy integer or floating scalar or a 0-d array and read as the exact real number it is (`_exact_real`)":
  `_exact_real` handles exactly those types. Checking it:
  - 0-d array unwrapped by `x[()]` first. Match.
  - `bool`/`np.bool_` → None (refused). Lemma X: a bool is not read. Match.
  - `np.integer` → `Fraction(int(x))`, exact for any width. Match.
  - `np.floating`: non-finite → None; itemsize ≤ 8 → `Fraction(float(x))`, exact for binary16/32/64 since each is
    exactly representable in binary64; otherwise `Fraction(*x.as_integer_ratio())`, exact for longdouble. Match.
  - `decimal.Decimal` → `Fraction(x)` when finite and (zero or −2000 ≤ adjusted() ≤ 2000), else None. Lemma X: "a
    Decimal whose adjusted exponent lies outside [−2000, 2000] is not read: its Fraction would grow with the
    exponent". Match, including the `is_zero()` exemption (a zero Decimal has adjusted() = exponent − 1, which can
    be far outside the window for e.g. Decimal("0E-5000"); the exemption admits it, and 0 is exact).
  - `float` → `Fraction(x)` when finite, else None. Note the ordering: `isinstance(x, float)` is tested *after*
    `np.floating`, and `np.float64` is a subclass of `float`, so a `np.float64` takes the `np.floating` branch —
    same result either way. Match.
  - `numbers.Rational` → `Fraction(x.numerator, x.denominator)`. This covers Python `Fraction` and `int` (an `int`
    is a `numbers.Rational` with numerator = itself, denominator = 1). Exact. Match.
  - everything else → None. Match ("any other object").
  One remark on the ordering: `bool` is a subclass of `int` and hence of `numbers.Rational`, so the explicit
  `isinstance(x, (bool, np.bool_))` test must precede the Rational branch — it does (second test in the function).
  Had it not, True would read as 1. The code is correct here.
- "return ok = False with a reason when B, an e_i, L or an element of V is not a finite real number ..., when B < 0,
  when L ≤ 0 and when V is empty": the code returns on `B is None or any(v is None for v in e)`, on `B < 0`, on
  `not av or any(v is None for v in av)` (V empty or an unreadable element), and on `L is None or L <= 0`. Match,
  each with a reason string.
- "ℓ_i = k_i L with k_i the integer nearest to e_i/L (ties to even)": the code is `round(x / L) * L` with x and L
  Fractions. Python's `round` on a `Fraction` returns the nearest integer with ties to even (Fraction implements
  `__round__` with banker's rounding). The quotient x/L is an exact Fraction, so the rounding is on the exact
  value, not on a binary64 approximation. Match. This is the substance of the change: the old `np.round(est /
  lattice) * lattice` rounded the quotient in binary64 and then multiplied in binary64, so for a lattice such as
  Fraction(1, 10) the product 3·(1/10) was fl(3·fl(0.1)) ≠ 3/10 and the comparison |snapped − est| ≤ bound was
  made on perturbed quantities. The new code never leaves ℚ until the final `float(v)`.
- "or ℓ_i an element of V nearest to e_i": `min(av, key=lambda a, x=x: abs(a - x))`. Exact Fraction arithmetic. Ties
  go to the first element of the *sorted* list `av` (Python's `min` keeps the first minimiser), i.e. to the smaller
  value. Lemma X says "an element of V nearest to e_i" without fixing the tie, so any choice is within the lemma;
  the code's choice is deterministic. Remark only.
- "h = L/2, or h = min_j (v_{j+1} − v_j)/2 over V sorted (no condition B < h when V has one element)": the code
  sets `half = L / 2` or `half = min(b - a for a, b in zip(av, av[1:])) / 2 if len(av) > 1 else None`, and tests
  `if half is not None and not B < half`. With one value `half` is None and the condition is skipped. Match. "V is
  read as a list, so a repeated element gives h = 0 and ok = False": `av` is a list, `av.sort()` keeps duplicates,
  a repeated element gives a zero difference, h = 0, and `not B < 0` holds for every B ≥ 0, so a failure is
  recorded. Match. (With B = 0 and h = 0, `not 0 < 0` is True, so it fails — the lemma's "ok = False".)
- "ok ⇔ B < h and |ℓ_i − e_i| ≤ B for every i, every quantity and comparison in exact rational arithmetic": the
  code's `failed` list collects the two conditions and returns ok = True only when both hold. Comparisons are
  between Fractions throughout. Match.
- "When the condition holds but some ℓ_i lies beyond the binary64 range (its nearest binary64 number would be
  infinite), ok = False with a reason": the code wraps `out.update(ok=True, values=[float(v) for v in labels])` in
  `try/except OverflowError` and on overflow sets ok = False with "a label lies beyond the binary64 range". Match.
  `float()` of a Fraction raises OverflowError when the value exceeds the binary64 range; for a value within the
  range but rounding to ±∞ (above Ω but below the rounding boundary 2¹⁰²⁴ − 2⁹⁷⁰) Python's Fraction-to-float
  conversion also raises OverflowError, so the lemma's phrasing "its nearest binary64 number would be infinite" is
  matched. This is a property of CPython's `Fraction.__float__`, which this leg records as a dependency.
- "an empty list e gives ok = (B < h) with no labels": with `est` empty, `e = []`, `labels = []`, `far = []`, and
  the only possible failure is `not B < half`. The code then sets ok = True with `values = []`. Match.
- "The labels are recorded as `certified_values`, each the binary64 number nearest to ℓ_i, and as
  `certified_values_exact` (the strings of the Fractions ℓ_i) when some ℓ_i is not a binary64 number":
  `_record_labels` sets `rec["certified_values"] = decision["values"]` and, when `any(Fraction(v) != x for v, x in
  zip(decision["values"], decision["exact"]))`, sets `certified_values_exact = [str(x) for x in decision["exact"]]`.
  The test `Fraction(v) != x` compares the recorded binary64 value, read back exactly as a Fraction, against the
  exact label — true exactly when the label is not a binary64 number. Match.
- "The callers decide with the values when `allowed_values` is given (also when a lattice is given too) and with
  the lattice when `lattice` is a true value (a lattice 0 means no lattice, as in 3.3.1)": `_label_decision` tests
  `if allowed_values is not None:` first, so values win; the caller guards with
  `elif commutation_certified and (allowed_values is not None or lattice):`, so a lattice of 0 (falsy) with no
  allowed values takes the `else` branch and the record is CERTIFIED-INTERVALS. Match. Note `lattice` falsy also
  for `None`, `0.0`, `Fraction(0)` and an empty container — all meaning "no lattice", consistent.

**The composition that makes the record sound.** The chain is: Lemma E gives B ≥ E; Corollary S4 (unchanged apart
from the hypothesis exchange) gives E ≥ the Proposition 7 right-hand side at the exact quantities plus rnd, under
s ≥ ‖Q̂Q̂^H − P‖₂, η ≥ ‖X^H X − I‖₂, S ≥ ‖S‖₂, S_r ≥ ‖S‖_∞, S Hermitian, the eigensolver allowance, and now Lemma F's
condition in place of INT-01; the conclusion is that every computed eigenvalue of M̂ is within B of an eigenvalue
q_j of S on the cluster. Lemma X's Consequence then closes it: "if ok and, for every i, some q_i in ℤL (or in V)
satisfies |q_i − e_i| ≤ B, then q_i = ℓ_i for every i". The hypothesis of that Consequence — that the q_i lie on
the declared lattice or in the declared values — is exactly the hypothesis Corollary S4′ names and that the code
cannot test. So the CERTIFIED record states the labels under that hypothesis, which is what the new sentence says.
The re-derivation of the Consequence itself is Lemma X's, not re-done here; the step from "within B of some lattice
point" to "that lattice point is ℓ_i" needs B < h, which is the condition the code tests exactly.

**`fp.umin_term` (Lemma A).** Lemma A: for a non-negative real c of one of Lemma C's types, `umin_term(c)` is +∞ or
at least c·u_min; +∞ when c is negative, not a real number, or above Ω. Assumed: `math.ldexp` rounds faithfully.
The code:

```
c, ok = upper_float(count, nonnegative=True)
if not ok or not math.isfinite(c): return math.inf
return math.ldexp(c, -1075) + ULP_MIN
```

By Lemma C, `upper_float(count, nonnegative=True)` returns (f, True) with f the least binary64 number ≥ count, and
(+∞, False) for a negative value, a nan, a bool, a string, a complex value, or any other refused object; for a
count above the binary64 range it returns (+∞, True), caught by `not math.isfinite(c)`. So the +∞ cases match Lemma
A's list exactly. Otherwise c ≥ count, finite. The exact value c·2⁻¹⁰⁷⁵ is bounded by `ldexp(c, -1075)` as follows.
If c·2⁻¹⁰⁷⁵ is a normal binary64 number (c ≥ 2⁻¹⁰⁷⁵·2¹⁰²² ⁻¹… i.e. c ≥ 2⁵³ roughly, precisely when the scaled value
is ≥ 2⁻¹⁰²²), scaling by a power of two is exact and `ldexp` returns it exactly, so the result is ≥ c·u_min with
equality. If the scaled value is subnormal or underflows, faithful rounding gives a result within one spacing of
the exact value; in the subnormal range the spacing is ULP_MIN = 2⁻¹⁰⁷⁴ = 2u_min, so `ldexp(c, -1075)` ≥ c·u_min −
ULP_MIN. Adding ULP_MIN restores the bound: `ldexp(c, -1075) + ULP_MIN` ≥ c·u_min. The addition is exact in the
subnormal range (both operands are integer multiples of u_min = 2⁻¹⁰⁷⁵? — no: subnormals are multiples of 2⁻¹⁰⁷⁴ =
ULP_MIN, and ULP_MIN is itself the smallest positive binary64, so the sum of a subnormal and ULP_MIN is a multiple
of ULP_MIN and hence exact unless it crosses into the normal range, where the rounding is to nearest and the
spacing is again 2⁻¹⁰⁷⁴, so the sum is exact there too). In the normal range the addition of ULP_MIN rounds to
nearest and may return the first operand unchanged — but there the first operand already equals c·u_min exactly, so
the bound holds. Hence in every case the return value is ≥ c·u_min ≥ count·u_min. Lemma A is established, with the
stated assumption on `ldexp`.

Two remarks. First, the assumption named in Lemma A — that `math.ldexp` rounds faithfully — is necessary and is not
checked by the code; it rests on the C library's `ldexp` and on IEEE 754's scaleB being correctly rounded (correct
rounding implies faithful rounding). Second, the result can overflow: for c near Ω the scaled value is near
Ω·2⁻¹⁰⁷⁵, far from overflow, so no overflow is possible here — `ldexp(Ω, -1075)` ≈ 2⁻⁵² is finite, and adding
ULP_MIN keeps it finite. So the function never returns +∞ through overflow of the final addition, only through the
guard. Consistent with Lemma A's "is +∞ or at least c·u_min".

In `commutator_bound` the argument is `2 * wH * wS * (8 if cplx else 3)`, a Python `int`. `upper_float` on an `int`
is Lemma C's integer case; for wH = wS = 2²⁶ and complex the value is 2·2⁵²·8 = 2⁵⁶, exactly representable, so no
rounding occurs at the realistic extreme. Above 2⁵³ an integer would be rounded up by `upper_float`, which is the
safe direction. Match with Lemma K's `umin_term(2 w_H w_S (κ + 2))`.

**`_sci`.** Formats a Fraction as `f"{float(x):.3e}"`, with `except OverflowError: return "beyond the binary64
range"`. It appears only inside reason strings. No numeric consequence. The only remark is that the formatted value
is a rounded display of an exact quantity, which a reader of a reason text should not take as the decision's
input — the decision used the Fraction.

### Findings

**F1 — the changed Corollary S4 text names Lemma F's condition on "every nonzero entry of S" having "components 0
or at least 2⁻⁹⁰⁰ in modulus", while the code's reason text and `underflow_scan` work on components.** These agree,
but the document's phrase "a nonzero entry below 2⁻⁹⁰⁰" in the parenthetical is looser than the code's "a nonzero
real or imaginary part of an entry of S lies below 2⁻⁹⁰⁰". The code is the stricter test, so the document
understates what is checked. Exact instance: S = [[2⁻⁹⁵⁰ + 2⁻⁸⁰⁰i, 0], [0, 2⁻⁹⁵⁰ − 2⁻⁸⁰⁰i]] — wait, this S is
Hermitian only if the diagonal is real, so take instead S = [[0, 2⁻⁹⁵⁰ + 2⁻⁸⁰⁰i], [2⁻⁹⁵⁰ − 2⁻⁸⁰⁰i, 0]]. The entry
2⁻⁹⁵⁰ + 2⁻⁸⁰⁰i has modulus ≈ 2⁻⁸⁰⁰ > 2⁻⁹⁰⁰, so "a nonzero entry below 2⁻⁹⁰⁰" does not describe it, but its real
part 2⁻⁹⁵⁰ is below 2⁻⁹⁰⁰, so Lemma F's hypothesis fails and the component scan flags it: INCONCLUSIVE with
UNDERFLOW_RISK. The code is right and the document's parenthetical is the loose one. No bound is affected.

**F2 — no test of g < 2²⁴.** Lemma F lists g < 2²⁴ among its hypotheses and then says "g < 2²⁴ is not used". Lemma E
lists g < 2²⁴ and does use it (through the γ constants and the 10g²u term). `certify_quantum_numbers` tests n
against 2²⁶ but never tests g = len(ec.members) against 2²⁴. Since g ≤ n ≤ 2²⁶ after the guard-range check, g can
be as large as 2²⁶ > 2²⁴ while the code proceeds. Exact instance (inside the code's enforced hypotheses, outside
Lemma E's): a cluster with g = 2²⁵ members in a space of n = 2²⁵ (such a matrix is not constructible in practice at
this size, which is why this is recorded as a gap in the enforcement rather than as a realised counterexample —
the smallest exhibit needs g > 2²⁴ = 16777216 columns of X). Within reachable sizes no violation can be exhibited;
the finding is that the hypothesis g < 2²⁴ of Lemma E is not enforced and is not listed among the recorded
hypotheses. Counterexample at reachable size: none.

**F3 — the guard-range branch precedes the underflow scan, so a flagged S at n > 2²⁶ is reported as
FP_GUARD_RANGE, not UNDERFLOW_RISK.** Both are INCONCLUSIVE, so no label is produced either way; only the reason
code differs. Exact instance: n = 2²⁶ + 1 with S containing a nonzero entry of 2⁻¹⁰⁰⁰. The record carries
reason_code FP_GUARD_RANGE and `guard_range`, and no `underflow` field, although both hypotheses fail.
Counterexample to a bound: none.

**F4 — ties in the nearest-allowed-value search resolve to the smaller value.** Lemma X leaves the tie free, so
this is inside the statement. Exact instance: V = [0, 1] (as Fractions), est = [0.5]. Then |0 − 1/2| = |1 − 1/2| =
1/2, `min` returns 0 (the first in the sorted list), h = 1/2, and ok requires B < 1/2 and |0 − 1/2| ≤ B, i.e.
1/2 ≤ B < 1/2 — impossible, so ok = False with both conditions reported. The tie never produces a certified label
in this configuration, because a tied est is at distance h from both, and B < h. Counterexample: none.

**F5 — a lattice given as a float declares the float's lattice, not the decimal one.** Lemma X and Corollary S4′
both say so explicitly ("the float 0.1 declares the lattice ℤ·fl(0.1), whose element 3·fl(0.1) is not 3/10; a
lattice 1/10 is passed as Fraction(1, 10)"). The code realises this through `_exact_real(0.1) = Fraction(0.1) =
3602879701896397/36028797018963968`. Exact instance: lattice = 0.1, est = [0.30000000000000004] (which is
fl(3·fl(0.1))), B = 0. Then L = Fraction(0.1), x/L = 3 exactly? — x = Fraction(0.30000000000000004) =
5404319552844597/18014398509481984 and 3L = 10808639105689191/36028797018963968 = 5404319552844595.5/
18014398509481984, which is not equal to x; the quotient x/L is 3.0000000000000004…, round to 3, label = 3L,
|3L − x| = 1/36028797018963968·… > 0 = B, so ok = False. With B = 0 and lattice = Fraction(1, 10) and est = [0.3],
L = 1/10, x = Fraction(0.3) = 5404319552844595/18014398509481984, x/L = 10·x = 54043195528445950/
18014398509481984 ≈ 3.0000000000000004, round to 3, label = 3/10, |3/10 − x| = |3/10 −
5404319552844595/18014398509481984| = 1/180143985094819840 > 0 = B, so ok = False again — correctly, since the
computed eigenvalue is not exactly 3/10 and B = 0 admits no error. These instances show the exact arithmetic
behaving as the lemma describes; they are not violations. Counterexample: none.

**F6 — `certified_values_exact` is emitted only when a label is not a binary64 number, and the comparison uses the
recorded value.** `any(Fraction(v) != x ...)` with v the already-rounded float. If the rounding of some label to
binary64 happens to be exact while another is not, the exact list is emitted for all (the test is `any`), which is
the safe, informative direction. Exact instance: lattice = Fraction(1, 3), est = [1.0, 2.0] with a B large enough
to admit labels 1 and 2 — here 1/3·round(3·1) = 1 exactly? round(1/(1/3)) = round(3) = 3, label = 3·(1/3) = 1,
exactly a binary64 number; for est = [0.5] the label is round(3/2)·(1/3) = 2/3, not a binary64 number, so
`certified_values_exact = ['2/3']` is written. Both behaviours match the lemma. Counterexample: none.

**F7 — the bound is forced to +∞ in the refused, guard-range and underflow cases, and `_label_decision` would in
any case refuse B = +∞.** This is redundancy, not a defect. Exact instance: `underflow_check=True` with S having a
2⁻¹⁰⁰⁰ entry gives uf non-empty, bound = +∞, status INCONCLUSIVE at the `elif uf` branch; the decision is never
reached. If the branch order were changed, `_exact_real(math.inf)` returns None and the decision reports "the bound
or a computed eigenvalue is not a finite real number". Counterexample: none.

**F8 — a Decimal zero with a huge exponent is admitted.** `_exact_real(Decimal("0E-100000"))` returns Fraction(0)
through the `x.is_zero()` exemption, bypassing the adjusted-exponent window. Lemma X's reason for the window is the
size of the Fraction, and a zero's Fraction is 0/1, so the exemption is sound. Exact instance:
`_exact_real(Decimal("0E-100000"))` = Fraction(0, 1), as against `_exact_real(Decimal("1E-100000"))` = None.
Counterexample: none.

**F9 — `float(Fraction)` raising OverflowError is a CPython property the lemma relies on.** Lemma X requires ok =
False when a label's nearest binary64 number would be infinite. The code detects this only through OverflowError
from `float(v)`. For a label v with Ω < v < 2¹⁰²⁴ − 2⁹⁷⁰ (whose nearest binary64 number is Ω, finite),
CPython's `Fraction.__float__` computes the true quotient and raises OverflowError for any v above the binary64
maximum representable magnitude — so some labels whose *nearest* binary64 number is Ω are also refused. That is the
conservative direction (ok = False where the lemma would allow a record). Exact instance: lattice = 2¹⁰²³, est =
[1.5e308] with B large; the label is round(1.5e308/2¹⁰²³)·2¹⁰²³ = 1·2¹⁰²³ ≈ 8.99e307, representable, no overflow.
To exhibit the refusal, take lattice = 2¹⁰²³ and est = [1.7e308] (finite, below Ω ≈ 1.7976931348623157e308): the
quotient is ≈ 1.889, round to 2, label = 2¹⁰²⁴ ≈ 1.798e308 > Ω, `float()` raises OverflowError, ok = False with "a
label lies beyond the binary64 range". Match with the lemma. Counterexample: none.

**F10 — the old binary64 decision could certify a label the exact decision refuses, and conversely.** This is the
point of the change. Exact instance in the first direction: lattice = 0.1 (float), est = [0.1 + 0.2] =
[0.30000000000000004], B = 0.0. Old code: `np.round(est/0.1)*0.1` = `np.round(3.0000000000000004)*0.1` = `3.0*0.1`
= 0.30000000000000004 (since fl(3·fl(0.1)) = 0.30000000000000004), so |snapped − est| = 0.0 ≤ 0.0 = B and
B = 0 < 0.05 = lattice/2, giving CERTIFIED with label 0.30000000000000004. New code: L = Fraction(0.1) exactly,
3L = 10808639105689191/36028797018963968, est = Fraction(0.30000000000000004) = 5404319552844597/
18014398509481984 = 10808639105689194/36028797018963968, so |3L − est| = 3/36028797018963968 ≈ 8.3e-17 > 0 = B, and
ok = False: INCONCLUSIVE with "computed value 0 lies farther than the bound 0.000e+00 from its label". The new
behaviour is the correct one — the exact lattice point 3·fl(0.1) is *not* the binary64 number
0.30000000000000004 — and the old behaviour certified a label that is not the lattice point. This is the error the
change repairs; it is a finding against the *previous* code, recorded here because the changed passage claims the
repair. Counterexample against the new code: none.

### Verdict

- The hypothesis exchange in Corollary S4 (INT-01 → Lemma F's condition on S, plus the finiteness of M̂, for
  cluster vectors of any magnitude): **AGREES** — the constants of Lemma F (γ_{w_S+n+4} real, 2γ_{w_S+n+8} complex)
  match Lemma E's γ for w + n + 4 exactly, and the cited Corollary S4′ makes the replacement.
- "checks the condition by `fp.underflow_scan` of S ... and by the finiteness of M̂ (INCONCLUSIVE otherwise)" and
  the corresponding code: **AGREES** — the scan list is S alone, the finiteness test is on M̂ after symmetrisation
  and precedes every label branch, `est` and `estimates` are suppressed when M̂ is not finite, and the new
  guard-range branch realises Corollary S4′'s n ≤ 2²⁶.
- "and decides the labels in exact rational arithmetic (Lemma X there)" → `_label_decision`, `_exact_real`,
  `_record_labels`, `_sci`: **AGREES** — every clause of Lemma X is realised (the binary64 reading of `est`, the
  types of `_exact_real` with the Decimal window and the bool exclusion, ties to even through `round` on a
  Fraction, the nearest allowed value, h and the one-element exemption, the duplicate giving h = 0, the two exact
  conditions, the OverflowError refusal, the empty-list case, and the two record fields).
- `fp.umin_term` (Lemma A): **AGREES-WITH-REMARKS** — the bound c·u_min is established in the normal, subnormal and
  underflowing cases by the faithful-rounding assumption on `ldexp` plus the ULP_MIN addition, and the +∞ cases
  match Lemma A's list; the remark is that the faithful rounding of `ldexp` is assumed and unchecked, as Lemma A
  states.

Hypotheses of this document's statements that the code does not enforce, or enforces only in part (the candidates
for open conditions):

1. That the eigenvalues q_j of S on the cluster lie on the declared lattice or in the declared values — the
   hypothesis under which a CERTIFIED label record is stated; untestable in the code (Lemma X's Consequence).
2. The eigensolver allowance 10g²u‖M‖ for LAPACK — assumed, never tested.
3. Assumption C of `labels_underflow.md` for complex data — an assumption on the BLAS, never tested.
4. g < 2²⁴ (Lemma E, and listed by Lemma F) — not tested at all; n ≤ 2²⁶ is tested (F2).
5. A norm S given by the caller bounds ‖S‖₂ — only `_entry_bound_below` is checked, a lower test; recorded as
   `S_norm_bound`, `S_norm_given`.
6. (w + n + 8)u < 1/2 of Lemma E — implied by n ≤ 2²⁶ and w ≤ n once the guard-range check has passed, so
   enforced indirectly rather than named.
7. That `fp.underflow_scan` flags at least every nonzero S all of whose components are below 2⁻⁹⁰⁰ (Corollary
   S4′'s requirement on the scan) — a property of a function outside this diff.
8. η < 1 — `quantum_number_bound` returns +∞ for η outside [0, 1) (Lemma E), so enforced.
9. S Hermitian — enforced exactly by `_is_hermitian`.
10. That `math.ldexp` rounds faithfully (Lemma A) — assumed.
11. That `float(Fraction)` raises OverflowError exactly beyond the binary64 range (F9) — a CPython property relied
    on by the overflow clause of Lemma X.

Statements this document takes from others: Lemmas X, A, I, K, F, Corollaries S4′ and C12′ and Assumption C of
`docs/proofs/labels_underflow.md`; Theorem 1-fl of `docs/proofs/thm1_fp-accounting.md`; Lemma 5 of
`docs/proofs/E-05_variational.md`; Lemma 5 (b) and Proposition 7's rounding account of
`docs/proofs/E-07_davis_kahan.md`; Proposition 7 and Theorem 6 of `docs/theory.md`; Lemma M of
`docs/proofs/fp_modulus-up.md` (through `inf_norm_upper` and `abs_up`); the LAPACK eigensolver allowance.

**Verdict: AGREES-WITH-REMARKS — the hypothesis exchange cites Lemma F and Corollary S4′ with matching constants,
the three checks Corollary S4′ names (scan of S, finiteness of M̂, n ≤ 2²⁶) are all realised and all precede every
label branch, `_label_decision` realises every clause of Lemma X in exact rational arithmetic, and `umin_term`
establishes Lemma A under its stated assumption on `ldexp`; the remarks are the untested g < 2²⁴ (F2) and the
looser parenthetical wording of the scan condition in the document against the component test in the code (F1).**

## Further re-derivation of the changes of review round 17c (content and mapped functions at 05b3795)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, from section 1 and section 3 of `s4_quantum-numbers.md` as quoted, the diff of
`certify_ed/variational.py` since 3cd2d34, and the present text of `certify_variational`, whether any statement or
step of that document is affected by the one-line change of review round 17c. The authors' proofs (section 2) were
not given and are not reconstructed. The document itself is unchanged; what changed is a mapped function, so the
question is one of code mapping only: does the changed function still compute what section 1 says it computes, in
the places section 3 maps to it?

### Scope of the change

The diff touches three places:

1. `gap_from_certificate` gains a fourth parameter `operator` (default `None`) and, inside, a block of identity
   checks on the certificate's operator, plus a model-shift subtraction `rho = float(sub_down(rho, shift))` and an
   `operator_identity` field.
2. `_temple` gains a trailing parameter `operator: Optional[Dict[str, Any]] = None` and forwards it:
   `g = gap_from_certificate(gap_certificate, spec, n, operator)`.
3. `certify_variational` passes `op_rec` as the last argument of its single call to `_temple`
   (line ending `assume, refers_to, op_rec))` in the `else:` branch after the V2 statement).

That is the whole of it. No other line of `certify_variational` is changed by the diff, and the present text of
`certify_variational` agrees with that: between the `if e_up > 0:` test and `dth = float(up(float(div_up(num,
den))))` every line is as before, and the argument list of `_contraction_error_upper` is unchanged.

## Proofs

**Lemma V (the Lemma 5 term) — unaffected.** Section 3 maps Lemma V to two code regions: `_contraction_error_upper`
(for e, by Lemma C) and, inside `certify_variational`, "the block after `if e_up > 0`", delimited explicitly as
`d = float(sub_down(xl, e))` to `dth = float(up(float(div_up(num, den))))`. Write out the quantities that block
reads and the ones the change touches, and check that the two sets are disjoint.

The block reads exactly: `e` (= `e_up`, from `_contraction_error_upper(st.contraction_error)`), `x` (through
`xn = float(norm2_upper(x))` and `xl = float(norm2_lower(x))`), `r_stored`, `Hn = adapter.norm_upper() or
float("inf")`, and `th_lo`, `th_hi` (through `max(abs(th_lo), abs(th_hi))`). It writes `d`, `den`, `num`, `dth`
and then the two record fields `rec["state"]["theta_source_vs_contracted"]` and `rec["state"]["note"]`.

Each of those six read quantities is fixed before the `if e_up > 0:` test and is not written anywhere in the diff:

- `e_up`, `e_valid` come from `e_up, e_valid = _contraction_error_upper(st.contraction_error)` in the state block,
  well above the gap machinery; `_contraction_error_upper` is untouched by the diff.
- `x` is `st.vector`, fixed in the state block.
- `r_stored = float(up(r_hat + max(th_hi - th, th - th_lo)))` and `th_lo, th_hi, th, r_hat = ri` come from
  `rayleigh_interval(adapter, x)`; `adapter` is built in the operator block.
- `Hn` is `adapter.norm_upper()`, the same call whose value was already stored as `op_rec["norm_upper_bound"]`;
  `op_rec` is a dict that records that value, and passing the dict to `_temple` neither recomputes nor mutates it.
- `th_lo`, `th_hi` as above.

Conversely, the change writes only inside `gap_from_certificate` (the local `out`, `shift`, `rho`, `src`) and the
`ev["gap_certificate"]` entry of the V3 statement built by `_temple`. `_temple` is called **after** the Lemma V
block, at the end of the same `else:` branch, and its return value is appended to `statements`; it does not return
into any name the Lemma V block reads. In particular `op_rec` is passed by reference but `gap_from_certificate`
only calls `.get(...)` on it (`operator.get("kind")`, `operator.get("matrix_sha256")`), never `__setitem__`, so
`op_rec["norm_upper_bound"]` — the only field of `op_rec` that the Lemma V arithmetic depends on, through the
separate call `adapter.norm_upper()` — is in any case unchanged. Hence every input of the Lemma V evaluation has
the same value as before the change, and the evaluation is the same sequence of operations on the same values:

    d = pred(fl(xl − e)),  den = pred(fl(d · d)) when d > 0,
    N = succ(fl(succ(fl(succ(fl(2·r_stored · xn)) · e)) + succ(fl(succ(fl(succ(fl(Hn + M)) · e)) · e)))),
    θ_d = up(succ(fl(N / den)))  when den > 0, +∞ otherwise,

with M = max(|th_lo|, |th_hi|). This is literally the evaluation Lemma V states, term for term, and the direction
of each step is as the statement requires (`sub_down`, `mul_down` downward for the denominator; `mul_up`,
`add_up`, `div_up`, `up` upward for the numerator and the quotient). The statement of Lemma V, its hypotheses
(r, x̄, H̄, M ≥ 0, e > 0, finiteness), and its constants are therefore established exactly as before, with no
step of its derivation using anything the change touches. Verdict for Lemma V: unaffected.

One point deserves naming because the change makes the two neighbours in the source closer in appearance than in
dependence. `2.0 * r_stored` uses the **stored** residual radius, not `r = add_up(r_stored, sigma)`; the model
shift σ enters `r` and `upper` but not the Lemma V numerator. The change does not touch this choice (it is outside
the diff), and Lemma V as stated takes "r the stored residual radius", so the mapping is consistent with the
statement. Whether the Lemma 5 term *ought* to use the shifted radius when the operator comes from a spec is a
question for E-05, not for s4; this leg records it as an observation below and does not treat it as a defect of
s4, since s4's Lemma V names the stored radius explicitly.

**The Lemma 5 term (the use of Lemma V in the surrounding account) — unaffected.** The clause of Lemma V that
converts the floating-point bound into a statement about the source state reads: with r the stored residual
radius, x̄ ≥ ‖ψ̂‖ ≥ x̲, e ≥ ‖ψ − ψ̂‖, H̄ ≥ ‖H‖ and M ≥ |θ(ψ̂)|, the right-hand side is at least the Lemma 5 bound
of E-05 and θ_d bounds |θ(ψ) − θ(ψ̂)|. The five hypotheses of that clause are supplied by code that the diff does
not touch:

- x̄ = `norm2_upper(x)` ≥ ‖ψ̂‖ ≥ `norm2_lower(x)` = x̲ by the specification of those helpers;
- e ≥ ε by Lemma C applied in `_contraction_error_upper` (unchanged function, unchanged call site);
- H̄ = `adapter.norm_upper()` ≥ ‖H‖ by the adapter's specification (unchanged; and, as argued above, the passing
  of `op_rec` to `_temple` does not disturb the value);
- M = max(|th_lo|, |th_hi|) ≥ |θ(ψ̂)| because `rayleigh_interval` returns th_lo ≤ θ(ψ̂) ≤ th_hi, so |θ(ψ̂)| is at
  most the larger modulus of the two ends (unchanged call);
- r = r_stored ≥ r(ψ̂) from the Theorem 1 radius with the θ-displacement added, as before.

None of these is a gap-certificate quantity. The gap certificate enters only V3 (Temple), through ρ, and ρ appears
nowhere in the Lemma 5 term. The recorded field `rec["state"]["theta_source_vs_contracted"]` is written before
`_temple` is called and is not overwritten afterwards. Verdict: unaffected.

**The conversions of Lemma C — unaffected, with one remark.** Section 3 maps Lemma C to `fp.upper_float` and to
`variational._contraction_error_upper`. Neither appears in the diff. `_contraction_error_upper` is still called
once, with `st.contraction_error`, in the state block, and its two outputs `e_up`, `e_valid` are used exactly as
before (`state_rec["contraction_error"] = e_up`; the `if e_up > 0` guard; the `if not e_valid` note). The change
introduces no new call of `upper_float` and no new conversion of a caller-supplied real number: every new read is
a dict lookup (`s2ev.get("model_shift")`, `operator.get("matrix_sha256")`, `subj.get("sector")`) or a hash
comparison.

The one new numeric conversion in the diff is `shift = float(s2ev.get("model_shift") or 0.0)`, guarded by
`if not math.isfinite(shift) or shift < 0: … return out`. This is **not** a Lemma C conversion in the sense of
section 1: the value comes from a certificate record (a JSON number already in binary64 range, or `None` which the
`or 0.0` maps to 0.0), not from the caller's arbitrary Python object, and section 3 does not map it to Lemma C.
It is therefore outside the scope of s4. Two remarks on it, recorded as observations and not as defects of s4:
`float(...)` raises `TypeError` on a string or a list, which `math.isfinite` would never see; and the Python truth
test `or 0.0` maps a stored `0.0`, `False` or `""` alike to 0.0, which is harmless here since 0.0 is the
no-shift case and a `shift` of 0 leaves ρ untouched (`if shift > 0:`).

The subtraction itself, `rho = float(sub_down(rho, shift))`, is rounded in the safe direction for a *lower* bound
on λ₂: by Lemma N, `sub_down(a, b)` = pred(fl(a − b)) ≤ a − b exactly, so the recorded ρ is at most the true
shifted value, which is what a lower bound on λ₂ requires. This is consistent with Lemma N as stated, though
Lemma N's role here belongs to E-05's V3 account, not to any statement of s4. Verdict: unaffected.

**Statements of s4 not mapped to `certify_variational`.** Lemma N, Lemma G, Lemma Q, Lemma E and Corollary S4 are
mapped by section 3 to `fp.add_up`/`add_down`/`sub_up`/`sub_down`/`mul_up`/`mul_down`/`div_up`,
`fp.gamma_dot_up`, `eigenspace.quantum_number_bound` and `eigenspace.certify_quantum_numbers`. The diff touches
none of these modules. Lemma N is used *by* the new line `sub_down(rho, shift)`, but as a consumer: a new call
site of an unchanged function cannot alter the lemma. Verdict: unaffected.

## Findings

**F1. The Lemma V block is causally independent of the change.** The six quantities the block reads (`e_up`, `x`,
`r_stored`, `Hn`, `th_lo`, `th_hi`) are all assigned before the `if e_up > 0:` test, and the diff assigns to none
of them. `op_rec` is read-only inside `gap_from_certificate` (only `.get`), and `_temple` is called after the
block. Counterexample: none.

**F2. Order of evaluation.** Could the new argument change the *order* in which the Lemma V quantities are
computed, e.g. by making `_temple` run earlier? No: the call `statements.append(_temple(..., op_rec))` is the last
statement of the `else:` branch, after `if e_up > 0:` has completed; passing an extra already-built argument does
not reorder evaluation. Exact instance to repeat: with any dense Hermitian `A`, an MPS `psi` with a positive
contraction error and `gap_certificate=None`, the record's `state.theta_source_vs_contracted` is bit-identical
before and after the change, because with `gap_certificate=None` `_temple` never calls `gap_from_certificate` at
all (`if gap_certificate is not None:`), so the two versions execute the same instructions. Counterexample: none.

**F3. `op_rec` is not mutated by the new code path.** `gap_from_certificate` performs `operator.get("kind")`,
`operator.get("matrix_sha256")` and nothing else on the passed dict; it writes only to its local `out`. Hence
`op_rec["norm_upper_bound"]`, the recorded copy of `adapter.norm_upper()`, is untouched, and in any case the
Lemma V block calls `adapter.norm_upper()` directly rather than reading `op_rec`. Counterexample: none.

**F4. The change is strictly restrictive on V3, hence cannot weaken any s4 bound.** Before the change,
`gap_from_certificate` returned `ok=True` on a certificate whose operator was never compared with the record's.
After it, `ok=True` requires in addition: an `operator` argument, no `sector` in the subject, a matching
`matrix_sha256` (kind "matrix") or spec identity with `n == spec.dim` and declared-model radii (kind "spec"), a
finite non-negative `model_shift`, and the shift subtracted downward. Every new branch ends in `return out` with
`ok` left False. So the set of certificates accepted shrinks and each accepted ρ is replaced by a value ≤ the old
one. No statement of s4 constrains ρ, so this is neutral for s4 and a tightening for E-05. Counterexample: none.

**F5. Observation (outside s4): `2.0 * r_stored` versus the shifted radius.** In the spec branch (σ > 0) the
Lemma V numerator uses `r_stored`, the radius before the model shift is added, while V1 and V2 use the shifted
`r`. Lemma V of s4 states "r the stored residual radius" and so is satisfied as written; whether the Lemma 5
clause "r ≥ r(ψ̂), the residual radius of E-05" is the stored or the shifted radius when the operator is built
from a spec is a question of E-05's definitions and is not decided here. Exact instance to repeat: build a spec
operator whose `_builder_shift` is σ > 0 and a trial state with a positive contraction error; then
`rec["theta"]["residual_radius_stored"] < rec["theta"]["residual_radius"]` while the Lemma V numerator uses the
former. This is unchanged by review round 17c and is reported as an observation only. Counterexample: none.

**F6. Observation (outside s4): `float(s2ev.get("model_shift") or 0.0)` may raise.** For a certificate record
whose `S2.eigenpairs` evidence carries `model_shift` as a string or a list, `float(...)` raises `TypeError` or
`ValueError` inside `gap_from_certificate`, which `certify_variational` does not catch, so the call fails instead
of returning a NOT-CERTIFIED V3. Exact instance: a certificate body with
`statements["S2.eigenpairs"]["evidence"] = {"radius_refers_to": "declared model (spec)", "model_shift": "0.5"}`,
a `subject.operator.matrix_sha256` equal to the record's, `claim.kind == "lowest"`, S2 and S3 CERTIFIED, passed as
`gap_certificate` with a stored matrix operator: `float("0.5")` succeeds, but `"abc"` or `[0.5]` raises. This is a
robustness remark about E-05's gap path; no statement or step of s4 depends on it. Counterexample: none (no s4
bound is violated).

## Verdict

- Lemma V (the Lemma 5 term), the evaluation: **AGREES** — the block `d = float(sub_down(xl, e))` …
  `dth = float(up(float(div_up(num, den))))` is unchanged, reads only quantities fixed before the change, and
  realises the stated sequence of outward-rounded steps with the stated constants.
- The Lemma 5 term, the conversion to a bound on |θ(ψ) − θ(ψ̂)|: **AGREES** — its five hypotheses are supplied by
  `norm2_upper`, `norm2_lower`, `_contraction_error_upper`, `adapter.norm_upper` and `rayleigh_interval`, none of
  which the change touches.
- The conversions of Lemma C (`_contraction_error_upper` and its call site): **AGREES-WITH-REMARKS** — unchanged
  and correctly used; the new `float(s2ev.get("model_shift") or 0.0)` is not a Lemma C conversion and lies outside
  section 3's mapping, but its fragility (F6) and its truth-test (`or 0.0`) are recorded.
- `gap_from_certificate` / `_temple` / the new argument of the `_temple` call, as they bear on s4:
  **AGREES-WITH-REMARKS** — read-only use of `op_rec`, strictly restrictive on V3, with `sub_down` rounded in the
  direction a lower bound on λ₂ requires (Lemma N); the remarks are F5 and F6, both outside s4's statements.
- Lemma N, Lemma G, Lemma Q, Lemma E, Corollary S4: **AGREES** — not mapped to `certify_variational`; untouched.

**Verdict: AGREES-WITH-REMARKS — the change of review round 17c adds an operator-identity check on the gap
certificate used by V3 and leaves every quantity of Lemma V and of the Lemma C conversions bit-for-bit as before,
so no statement or step of s4_quantum-numbers.md is affected; the remarks (the fragile `float(... or 0.0)` and the
stored-versus-shifted radius in the Lemma 5 numerator) concern E-05, not s4.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived: N (faithful rounding), G, Q ((1 + kappa)^2 - 1 = eta/(1 - eta)), C, E by monotonicity, V from (psi)^H(H - theta)(psi) expanded in d. Same as section 2. Code of `quantum_number_bound` and of the Lemma V block read step by step. Test 20 000 argument sets of Lemma E in exact rationals, scales 2^-1040 to 2^500, eta up to 1 - 2^-53: 0 below. No first-round report covers this document; its diff is empty. No finding.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |
