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
