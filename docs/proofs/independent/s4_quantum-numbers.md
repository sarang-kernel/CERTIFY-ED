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
