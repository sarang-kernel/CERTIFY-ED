# Independent re-derivation: c12_labels (Lemma L, Lemma D and Corollary C12)

Written on 2026-12-02 (not a human check); the third leg of rule D-12 (a derivation, a machine check, an independent
re-derivation written before the original proof was read; format of D-59). Written from the header, 'Context' and
section 1 ('Statement') of `docs/proofs/c12_labels.md` as they stood at commit d7f445c of branch `fix/c12-labels`
(statement-only extract with the code excerpts of `certify_ed/fp.py` and `certify_ed/davis_kahan.py`), from sections 1
and 2 of `docs/proofs/s4_quantum-numbers.md` (the model M-RN and Lemmas N, G and C, used as stated there), from
Proposition 2 and Lemma 5 of `docs/proofs/E-07_davis_kahan.md` (inputs), and from the code of that commit (in addition
`eigenspace._is_hermitian`, `eigenspace._entry_bound_below`, `certify._underflow_operands`, the S4 loop of
`certify.certify` that forms J and sep, `enclosure._cluster_bound`, and for one negative control
`davis_kahan.approximate_symmetry_label` at eb4d215~1, the 3.3.0 evaluation). The author's proof (sections 2 to 6
there), `docs/proofs/verify_c12_labels.py`, `docs/proofs/runs/c12_labels.txt` and `tests/test_c12_labels_fp.py` were
not read before sections 0 to 5 of this document and the script of section 5 were complete and the script had been
run; section 6 compares afterwards. The script is `docs/proofs/independent/adversarial_c12_labels.py`, its output
`docs/proofs/runs/adversarial_c12_labels.txt`.
**UNVERIFIED (D-12):** this document is the independent leg only. It is not checked by Sarang, and nothing below says
it is.

Notation: as in the statement, u = 2⁻⁵³, F the binary64 numbers with ±∞, succ and pred the neighbours towards +∞ and
−∞ (`numpy.nextafter`), Ω the largest finite binary64 number, T := 2⁻¹⁰⁷⁴ the smallest positive one. fl(t) is the
binary64 result of round to nearest, ties to even, with gradual underflow and the IEEE overflow rule (fl(t) = ±∞
exactly when |t| ≥ 2¹⁰²⁴ − 2⁹⁷⁰). For a real x, ⌊x⌋_F is the greatest and ⌈x⌉_F the least element of F with
⌊x⌋_F ≤ x ≤ ⌈x⌉_F. γ_m = mu/(1 − mu). All inequalities between a binary64 number and a real number are between the
exact values; +∞ is at least every real number. "Upper value of a ≥ 0": an element of [0, +∞] that is ≥ a.

## 0 Statement as read

* (M-RN), Lemma N (one outward step bounds +, −, ×, / of finite operands, subnormal, zero and overflowing results
  included), Lemma G (`gamma_dot_up(m, c)` ≥ γ_m, or 2γ_{m+4} for complex arithmetic, when the index times u is below
  1/2) and Lemma C (`upper_float(x)` = (⌈x⌉_F, True) for a real x of the listed types, (+∞, False) for nan and the
  refused types, and with `nonnegative=True` also for an exact x < 0): inputs, as stated in `s4_quantum-numbers.md`.
* Lemma L: for a real x given as a Python int, float, Fraction or Decimal, a NumPy integer or floating scalar, or a
  0-d array, `lower_float(x)` = (⌊x⌋_F, True) (x itself for a binary64 x, −∞ for x < −Ω, Ω for a finite x > Ω);
  (−∞, False) for nan, a bool, a NumPy duration or date, a string, a complex value or any other object.
* Lemma D: for real s, η, S, S_r, c, sep, real J_L ≤ J_U, integers g, n, w_S ≥ 1 with g < 2²⁴ and
  (w_S + n + 8)u < 1/2, and a flag k, with w = J_U − J_L, γ₀ = sep + w/2 and γ the exact constant of Lemma G for
  w_S + n + 4: `symmetry_label_bound` returns valid = False and bound = +∞ when a conversion fails, when s, η, S, S_r or
  c is negative (exactly), when η ∉ [0, 1), or when ⌊J_L⌋_F > ⌈J_U⌉_F; otherwise valid = True, width ≥ w,
  gamma_0 ≤ γ₀, and bound = +∞ (gamma_0 ≤ 0, or a computed sum not finite) or bound ≥
  D := (2s + 2s² + η)S + γS_r(1 + η)g(1 + 4u) + 10g²uS_r(1 + η) + (c + Sw/2)/γ₀.
* Corollary C12: if moreover S (the matrix) is Hermitian, ‖[A, S]‖₂ ≤ c, S ≥ ‖S‖₂, S_r ≥ ‖S‖_∞, J contains the g
  cluster eigenvalues, every other eigenvalue of A is at distance ≥ γ₀ from the midpoint of J, s ≥ ‖Q̂Q̂^H − P‖₂,
  η ≥ ‖X^H X − I‖₂ and the eigensolver allowance of Lemma 5 (b) holds, then every sorted eigenvalue of the computed
  Hermitian part of fl(X^H S X) has an eigenvalue of S within the bound. The description of
  `approximate_symmetry_label`: the exact test S = S^H (NOT-CERTIFIED otherwise, reason naming
  `construct.hermitian_part`), k from the vectors and S, S_r = `inf_norm_upper(S)`, S = S_r or a given norm, refused
  (NOT-CERTIFIED) when it fails Lemma C, is negative or lies below the largest component of an entry of S; a
  commutator bound c refused (NOT-CERTIFIED) when it fails Lemma C or is negative; an invalid argument or
  gamma_0 ≤ 0 recorded as INCONCLUSIVE with its reason; the record holds `S_norm_bound`, `S_norm_given`,
  `S_inf_norm_bound`, `S_hermitian`, the commutator bound used, the converted level enclosure and gamma_0.
* Inputs from E-07: Proposition 2 (a) (an eigenvalue of S within (c + ‖S‖₂w/2)/γ₀ of each eigenvalue m_i of Q^H S Q,
  γ₀ a lower bound on the distance from the midpoint λ₀ of J to every other eigenvalue of A), (b) (|m̂_i − m_i| ≤
  (2s + 2s² + η)‖S‖₂ for the sorted eigenvalues m̂_i of X^H S X), and Lemma 5 (b) (‖fl(X^H S X) − X^H S X‖₂ ≤
  γ̇_{w_S+n} g(1 + η)‖S‖_∞, the Hermitian part inside the index shift +4, eigvalsh's backward error assumed
  ≤ 10g²u‖M‖).

## 1 Result

**Verdicts.** AGREES = I reach the same statement by my own proof and the exact check finds no violation.
AGREES-WITH-REMARKS = the same, with a remark that does not change the claim (a sentence of the statement that is
imprecise, a hypothesis that is stronger than needed, an input whose use needs one more sentence). GAP = true in
substance, but the statement needs a hypothesis or a restriction it does not state, or the code accepts inputs
outside it. ERROR = false. No claim is filed as ERROR. The verdicts were fixed before the comparison of section 6.

| Claim | Verdict | Where |
|---|---|---|
| Lemma L (the downward conversion) | AGREES-WITH-REMARKS | 2.2, 4, 5 |
| Lemma D (the bound) | AGREES-WITH-REMARKS | 2.3, 3, 5 |
| Corollary C12 (the labels, the record and the refusals) | GAP | 2.4, 3, 4, 5 |
| Context: the 3.3.0 γ₀, formed from the upper bound of w, can exceed sep + w/2 | AGREES | 5 |

Evidence, claim by claim (counts from the run of section 5):

1. Lemma L. 0 violations in 139,075 exact checks of `lower_float` (and of `upper_float` on the same inputs) against an
   independently computed ⌊x⌋_F (⌈x⌉_F): random bit patterns, integers near 2⁵³, Ω and the overflow tie
   2¹⁰²⁴ − 2⁹⁷⁰, Fractions at exact midpoints and a quarter, a third and 2⁻¹²⁰⁰ of an ulp from binary64 numbers
   (subnormal grid and Ω included), Decimals with adjusted exponents −327 to 310, ±10^(±999999999) and the extreme
   exponents of the decimal module, every NumPy integer type at its extremes, float16/32/64 and longdouble, 0-d
   arrays, refused types; the 30,281 Decimals give identical results under a context that traps every signal
   (precision 1, Emax 1, Emin −1). Remarks: (a) ±∞ are returned as themselves with ok = True (the extended ⌊x⌋_F);
   the statement covers real x only. (b) The type gate is `numbers.Real` or Decimal, so any registered real type is
   accepted, not refused as "any other object": `mpmath.mpf` is accepted, with the correct value in all 9 finite
   cases tried, because its float() is faithful and its comparison with a float exact; the statement should say so or
   the gate should test the listed types.
2. Lemma D. 0 violations in 33,000 calls (20,182 finite bounds compared exactly with D; width ≥ w and gamma_0 ≤ γ₀
   in all 23,343 valid cases; bound = +∞ whenever gamma_0 ≤ 0; never nan) over 13 sets: typical values with random
   argument types, the subnormal range, overflow (∞ · 0 included), η near 1, J of width 0 (binary64, Fraction and
   Decimal ends), J far from 0 off the binary64 grid, sep near 0 and negative (γ₀ tiny positive, zero, negative),
   negative arguments (−0.0, −2⁻¹⁰⁷⁴, −10⁻⁴⁰⁰ as a Fraction and as a Decimal), NumPy integer extremes, Decimal
   arguments with exponents ±999999999 (under a trapping context), the integer parameters at their limits (g = 2²⁴ − 1,
   w_S + n + 8 = 2⁵² − 1, both flags), refused types and infinite arguments. The code equals a replica written from
   reading it, bit for bit, in 11,000 cases. Remark (finding R-D1): a real η with pred(1) < η < 1 that is not a binary64
   number (a Fraction or a Decimal) is converted to 1 and refused (valid = False, bound = +∞), while the statement
   says valid; 552 cases. Harmless (+∞ is a valid bound); the statement should test "the upward conversion of η"
   or say "η ≤ pred(1)".
3. Corollary C12. In the normal range: 0 violations in 379 exact label checks on 180 constructed cases (S diagonal,
   Sylvester-Hadamard and complex Fourier conjugates of integer diagonals, so that the eigenvalues of S are exact
   integers; A = W R diag(a) R^H W^H with rotations R that mix the sectors of S; X the rounded cluster vectors,
   perturbed and rescaled; J and sep as binary64, Fractions or Decimals), 89 CERTIFIED, none wrong, and in 120
   tight cases (A = diag(0, γ), S = c′σ_x or c′σ_y, X = e₀, where Proposition 2 (a) holds with equality) the bound
   exceeds the exact deviation c′ by 22.9u to 42u relative. At the call site (certify() on 6-site rings): 0 violations
   in 120 records. **Gap (finding R-C1):** for an S whose entries lie in or near the subnormal range the conclusion is
   false: S = 5000 · 2⁻¹⁰⁷⁴ I (n = 256), X the uniform unit vector (entries 1/16), A = (1/256)·(all ones), c = 0,
   s = η = 0, J = [1, 1], sep = 1 satisfies every hypothesis exactly; the computed label is 5120 · 2⁻¹⁰⁷⁴ and the
   bound 13 · 2⁻¹⁰⁷⁴ (CERTIFIED-INTERVALS); 61 of 196 such cases violate the conclusion (the largest λ with a
   violation is about 2^-1058.2), and with declared values {λ, the computed label} the record is CERTIFIED with the
   wrong value. Lemma 5 (b) is a standard-model bound and has no underflow term; neither the corollary, nor
   `approximate_symmetry_label`, nor the INT-01 scan of certify() (claim and operator only) excludes such an S.
   Remarks: (R-C2) the eigensolver allowance is evaluated as 10g²u(1 + η)S_r, while Lemma 5 (b) states it for the
   norm of the computed M, which can exceed (1 + η)‖S‖₂ by the rounding term; the slack of the index shift and of the
   factor 1 + 4u covers the difference when 10g²γ̇_{w_S+n} ≤ 1 (2.4), not for every g < 2²⁴ and (w_S + n + 8)u < 1/2;
   (R-C3) the INCONCLUSIVE records (invalid argument, gamma_0 ≤ 0) hold neither the commutator bound, nor the
   converted level enclosure, nor gamma_0, and a CERTIFIED-INTERVALS record can carry an infinite bound; (R-C4) at the
   call site γ₀ = sep + w/2 is a lower bound on the midpoint distance only because J equals [a − ε, b + ε] (sep is
   measured from those ends); the code forms J as the hull with the members' Theorem 1 intervals, which equalled
   [a − ε, b + ε] in all 30 clusters of the run; (R-C5) Proposition 2 (b) is proved with s < 1 (Lemma 3), and the
   corollary also needs it for s ≥ 1, where it holds trivially.
4. Context. The 3.3.0 evaluation (git eb4d215~1), as a function of the same arguments, gives gamma_0 > sep + w/2 in
   4,799 of 23,895 valid cases and a bound below D in 4,417; the context's "can exceed the exact sep + w/2" agrees
   (the size of the excess was not measured).

**What the statement should change.** (1) Corollary C12: add the hypothesis that fl(X^H S X) is formed without
underflow (for example every nonzero |S_ij| ≥ 2⁻⁹⁰⁰, INT-01), and let the code check it (an underflow scan of S as in
`moments.py` and `spectral_bounds.py`, INCONCLUSIVE on a finding) or add an absolute term to the rounding term. (2)
Corollary C12: state the eigensolver hypothesis for the value used (10g²u(1 + η)S_r) or add 10g²γ̇_{w_S+n} ≤ 1. (3)
Lemma D: "η outside [0, 1)" should read "the upward conversion of η outside [0, 1)" (or η ≤ pred(1) in the
hypotheses). (4) Lemma L: say that ±∞ are returned as themselves and that other registered real types are accepted
(or refuse them). (5) Corollary C12: say which records hold the commutator bound, the level enclosure and gamma_0.

## 2 Derivation

**2.1 Facts used.** (F1) fl is monotone and leaves elements of F unchanged. (F2) Lemma N (input): for finite a, b
(b ≠ 0 for /) with exact result z, pred(fl(z)) ≤ z ≤ succ(fl(z)); the step is strict when fl(z) is finite, so an
upward step of a non-negative result is ≥ T. (F3) With an infinite operand: ∞ + x = ∞ (x ≠ −∞), ∞ · x = ∞ (x > 0),
∞ · 0 = nan, ∞ − ∞ = nan; succ(+∞) = +∞, pred(+∞) = Ω, pred(−∞) = −∞, succ(−∞) = −Ω; nextafter of nan is nan; every
comparison with nan is false; Python's `max(a, b)` returns a unless b > a, so `max(nan, 0.0)` is nan and
`max(-inf, 0.0)` is 0.0. (F4) Composition rule (from F2, F3 and monotonicity on [0, +∞]): if â, b̂ are upper values
of a, b ≥ 0, then `add_up(â, b̂)` is an upper value of a + b, and `mul_up(â, b̂)` is an upper value of ab unless
{â, b̂} = {0, +∞}, where it is nan. (F5) Multiplication by 2 or by 1/2 is exact unless the result overflows (2x > Ω
gives +∞) or, for 1/2, lies in the subnormal range (then it is rounded). (F6) Integers below 2⁵³ are binary64 numbers
and products of such integers below 2⁵³ are exact; 1 + 4u = 1 + 2⁻⁵¹ is a binary64 number.

**2.2 Lemma L.** Let x be of one of the listed types and real. The code replaces a 0-d array by its element x[()]
(a NumPy scalar or the stored object; a 0-d array of a refused type yields a refused scalar). It returns (−∞, False) for
a bool, `np.bool_`, `np.timedelta64`, `np.datetime64` and for everything that is neither a `numbers.Real` nor a
Decimal: complex numbers, strings, None, arrays of positive dimension and other objects fail this test; int, float,
Fraction, NumPy integer and floating scalars (registered as `numbers.Integral` and `numbers.Real`) and Decimal pass
it. A NumPy integer becomes the Python integer of the same value (exact; the negation of the least `np.int64` would
wrap around in NumPy). Then y := −x is formed exactly: negation of an int, a Fraction, a float or a NumPy float is
exact (a sign change), and `Decimal.copy_negate` changes the sign without the context (unary minus on a Decimal
rounds to the context precision and may signal; negative control NC-L2 shows that it would give wrong results). The
code returns (−g, ok) with (g, ok) = `upper_float(y)`.

y is real and of a listed type, so Lemma C gives ok = True and g = ⌈y⌉_F. Negation maps F onto F and reverses the
order, so {f ∈ F : f ≥ −x} = −{f ∈ F : f ≤ x}, and the least element of the first set is minus the greatest element
of the second: −⌈−x⌉_F = ⌊x⌋_F. The special cases of the statement follow: for a binary64 x, ⌈−x⌉_F = −x and f = x;
for x < −Ω, −x > Ω and ⌈−x⌉_F = +∞, so f = −∞ (no finite binary64 number is ≤ x); for a finite x > Ω, −x < −Ω and
⌈−x⌉_F = −Ω, so f = Ω. For a nan (float, NumPy float, Decimal NaN, −NaN or sNaN), −x is a nan of the same type,
Lemma C refuses it, and the result is (−(+∞), False) = (−∞, False). A zero is returned with the other sign of zero
as an intermediate (x = +0 gives −(−0) = +0); the value is ⌊x⌋_F in both cases. ∎

*Outside the statement.* x = +∞ (a float, a NumPy float or Decimal('Infinity')) gives y = −∞, `upper_float(−∞)` =
(−∞, True), and the result (+∞, True); x = −∞ gives (−∞, True). Both are ⌊x⌋_F of the extended reals, and Lemma D
relies on them (2.3, (i) and (iv)); the statement should name them. A third-party type registered as `numbers.Real`
(mpmath's mpf, SymPy numbers, gmpy2's mpfr) passes the gate; the result is still ⌊x⌋_F if its float() returns one of
the two elements of F next to y (faithful, Ω or ±∞ at overflow) and its comparison with a float is exact, the two
properties the proof of Lemma C uses. mpmath satisfies both on the cases tried; the statement says such objects are
refused, which the code does not do.

**2.3 Lemma D.** Write ŝ = ⌈s⌉_F, η̂ = ⌈η⌉_F, Ŝ = ⌈S⌉_F, Ŝ_r = ⌈S_r⌉_F (Ŝ_r = Ŝ when S_r is not given), ĉ = ⌈c⌉_F,
L⁻ = ⌊J_L⌋_F, L⁺ = ⌈J_L⌉_F, U⁻ = ⌊J_U⌋_F, U⁺ = ⌈J_U⌉_F and σ⁻ = ⌊sep⌋_F (Lemmas C and L). For real arguments these
are the values returned, and every ok flag is True; a conversion fails exactly for nan and the refused types, and the
sign test of Lemma C refuses exactly the arguments with an exact value < 0 (−0.0 passes and behaves as +0). The ok
flags of `upper_float(J_L)` and `lower_float(J_U)` are not tested; the two conversions of one argument refuse the
same inputs (both decide on the type and on nan), so nothing is lost.

*Refusals.* The code returns valid = False and bound = +∞ unless every tested conversion succeeded, 0 ≤ η̂ < 1 and
L⁻ ≤ U⁺. η < 0 is refused by the sign test; η ≥ 1 gives η̂ ≥ 1. So every case the statement lists is refused. The
converse fails in one case: a real η with pred(1) < η < 1 that is not a binary64 number has η̂ = 1 and is refused
(R-D1). Under the hypothesis J_L ≤ J_U, L⁻ ≤ J_L ≤ J_U ≤ U⁺, so the last test never fires inside the hypotheses.

*The valid branch.* Let all arguments be real with 0 ≤ s, η, S, S_r, c, η̂ < 1 and J_L ≤ J_U.

(i) Width. U⁺ ∈ [−Ω, Ω] ∪ {+∞} (⌈y⌉_F ≥ −Ω for real y) and L⁻ ∈ {−∞} ∪ [−Ω, Ω]. If one of them is infinite the
difference U⁺ − L⁻ is +∞ (it cannot be ∞ − ∞), and w_hi = succ(+∞) = +∞ ≥ w. Otherwise Lemma N gives
w_hi = succ(fl(U⁺ − L⁻)) ≥ U⁺ − L⁻ ≥ J_U − J_L = w. So width ≥ w; also w_hi ≥ T > 0 (strict step from a result ≥ 0).

(ii) Lower width. U⁻ ∈ {−∞} ∪ [−Ω, Ω] and L⁺ ∈ [−Ω, Ω] ∪ {+∞}, so U⁻ − L⁺ is −∞ or finite operands; pred(fl(U⁻ − L⁺))
≤ U⁻ − L⁺ ≤ J_U − J_L = w (Lemma N; −∞ for an infinite operand), and w_lo = max(·, 0) ≤ w because w ≥ 0. w_lo is
finite and ≥ 0 (no nan: by F3, U⁻ − L⁺ is nan only for U⁻ = L⁺ = ±∞, which real arguments exclude).

(iii) h = `mul_down(w_lo, 0.5)` = pred(fl(w_lo/2)) ≤ w_lo/2 ≤ w/2 (Lemma N; h = −T for w_lo = 0).

(iv) γ̂₀ = `add_down(σ⁻, h)` = pred(fl(σ⁻ + h)). σ⁻ ∈ {−∞} ∪ [−Ω, Ω] (⌊y⌋_F ≤ Ω for real y) and h is finite, so the
sum is −∞ or the sum of finite operands; Lemma N (with pred(−∞) = −∞) gives γ̂₀ ≤ σ⁻ + h ≤ sep + w/2 = γ₀. γ̂₀ is
never +∞ (pred of an overflowed sum is Ω) and never nan. So gamma_0 ≤ γ₀.

(v) If γ̂₀ ≤ 0 the code returns with bound = +∞. Otherwise 0 < γ̂₀ ≤ γ₀, γ̂₀ finite, and D is defined.

(vi) ē = `add_up(1, η̂)` is finite and ≥ 1 + η.

(vii) Geometric term. 2ŝ is exact or +∞ (F5) and an upper value of 2s; it is +∞ only when ŝ > 0. p = `mul_up(2ŝ, ŝ)`
is therefore never nan and is an upper value of 2s², p ≥ T. q = `add_up(add_up(2ŝ, p), η̂)` is an upper value of
2s + 2s² + η with q ≥ T > 0. geom = `mul_up(q, Ŝ)` is an upper value of (2s + 2s² + η)S, or nan when q = +∞ and
Ŝ = 0 (s beyond about 2^511 with S = 0).

(viii) Rounding term. Γ = `gamma_dot_up(w_S + n + 4, k)`: the argument is ≥ 6, the index used is w_S + n + 4 (real)
or w_S + n + 8 (complex), and (w_S + n + 8)u < 1/2 makes Lemma G applicable for both flags (no ValueError). So Γ is
finite, positive and ≥ γ. `float(g)` = g exactly (F6). In r₁ = `mul_up(mul_up(mul_up(mul_up(Γ, Ŝ_r), ē), g), 1 + 4u)`
every left factor is positive and finite and the right factors are positive and finite or Ŝ_r ∈ [0, +∞]; no product
is ∞ · 0 (Ŝ_r = +∞ meets Γ > 0, a running value ≥ T meets g, ē, 1 + 4u). By F4, r₁ is an upper value of
γS_r(1 + η)g(1 + 4u). `10.0 * g * g * U` is evaluated left to right: 10g < 2²⁸ and 10g² < 10 · 2⁴⁸ < 2⁵² are exact
(F6, g < 2²⁴), and the product with U = 2⁻⁵³ is exact (a power of two; the result ≥ 10 · 2⁻⁵³ is normal). So
r₂ = `mul_up(mul_up(10g²u, Ŝ_r), ē)` is an upper value of 10g²uS_r(1 + η), and rnd = `add_up(r₁, r₂)` one of the
rounding term of D.

(ix) Symmetry term. h₂ = `mul_up(w_hi, 0.5)` is an upper value of w/2 with h₂ ≥ T (w_hi ≥ T by (i)). m = `mul_up(Ŝ, h₂)`
is an upper value of Sw/2, or nan for Ŝ = 0 and w_hi = +∞ (J given beyond the binary64 range). N = `add_up(ĉ, m)` is
an upper value of c + Sw/2 (or nan). sym = `div_up(N, γ̂₀)`: for N = +∞, +∞; for finite N ≥ 0 and finite γ̂₀ > 0,
Lemma N gives sym ≥ N/γ̂₀ ≥ (c + Sw/2)/γ₀, because N ≥ c + Sw/2 ≥ 0 and 0 < γ̂₀ ≤ γ₀; a quotient that overflows
gives +∞.

(x) bound = `add_up(add_up(geom, rnd), sym)` is an upper value of D or nan; the code replaces every non-finite
value (nan included, `math.isfinite`) by +∞. Hence bound = +∞ or bound ≥ D. Each term was bounded directly at the
exact arguments, so no monotonicity argument for the conversions is needed beyond F4. ∎

*What the proof uses.* Lemmas N, G, C and L; F5 for the doublings and halvings; g < 2²⁴ only for the exactness of g
and 10g²u (10g² < 2⁵³, g ≤ 3.0 · 10⁷, would do); (w_S + n + 8)u < 1/2 only for Lemma G; w_S ≥ 1 and n ≥ 1 are not
used (an empty sparse S gives w_S = 0 in the code and the same inequality). The downward steps in (ii) to (iv) are
needed together: the run shows that rounding γ₀ to nearest (NC-D2) or forming it from w_hi (NC-D1, the 3.3.0
choice) gives gamma_0 > γ₀, and converting sep upward with everything else unchanged gives gamma_0 > γ₀ in 20 of
23,895 cases. Under `numpy.errstate(under="raise")` the function raises FloatingPointError for s = 0 (the step from
0); (M-RN) states NumPy's default handling, so this is inside the model.

*Sharpness, not claimed.* For D ≥ 2⁻¹⁰⁰⁰ the run gives (bound/D − 1)/u ≥ 2.46 with median 12.4. The ratio is
unbounded when J is given off the binary64 grid far from 0: then w_hi is at least an ulp of J, while w can be 0.

**2.4 Corollary C12.** Let s* = ‖Q̂Q̂^H − P‖₂ ≤ s, η* = ‖X^H X − I‖₂ ≤ η, N₂ = ‖S‖₂ ≤ S, ‖S‖_∞ ≤ S_r, ‖[A, S]‖₂ ≤ c,
and let every eigenvalue of A outside the cluster lie at distance ≥ γ₀ from λ₀, the midpoint of J ⊇ the cluster
eigenvalues. If t is not valid or gamma_0 ≤ 0 the record is INCONCLUSIVE and claims nothing. Otherwise η̂ < 1, so
η < 1 and the polar decomposition of E-07 exists. Write M_ex = X^H S X (Hermitian), M₁ = fl(X^H(SX)), M̂ = fl((M₁ +
M₁^H)/2) and est_1 ≤ … ≤ est_g the computed eigenvalues of M̂; m̂_i, m_i as in Proposition 2.

Step 1 (Proposition 2 (a)). For each i some eigenvalue q of S has |q − m_i| ≤ (c + N₂w/2)/γ₀: the proof in E-07 uses
of γ₀ only that (A − λ₀) restricted to range(I − P) has eigenvalues of modulus ≥ γ₀, which a lower bound on the
distance gives; and ‖(A − λ₀)φ‖ ≤ w/2 for φ ∈ range P because the cluster eigenvalues lie in J.

Step 2 (Proposition 2 (b)). |m̂_i − m_i| ≤ (2s* + 2s*² + η*)N₂ ≤ (2s + 2s² + η)S for the sorted values. E-07 proves
it with Lemma 3, which needs s* < 1 (C = Q^H Q̂ nonsingular). Lemma D accepts s ≥ 1; then (2s + 2s²)N₂ ≥ 4N₂, while
both spectra lie in [−N₂, N₂] (‖Q̂‖ = ‖QU‖ = 1), so |λ_i(Q̂^H S Q̂) − m_i| ≤ 2N₂ holds trivially, and the Ostrowski
step for M = (X^H X)^{1/2} does not use s (R-C5).

Step 3 (rounding and eigensolver). Let m = w_S + n, Γ_m = γ̇_m (γ_m real, 2γ_{m+4} complex), Γ_{m+4} the code's γ,
and S′ = (1 + η)S_r ≥ (1 + η)N₂ (S Hermitian: ‖S‖₂ ≤ ‖S‖_∞). Lemma 5 (b) (input): ‖M₁ − M_ex‖₂ ≤ Γ_m g S′ (with
‖X‖_F² = tr X^H X ≤ g(1 + η)). For H := (M₁ + M₁^H)/2, H − M_ex = ((M₁ − M_ex) + (M₁ − M_ex)^H)/2, so
‖H − M_ex‖₂ ≤ Γ_m g S′ and ‖H‖₂ ≤ S′(1 + Γ_m g). M̂ is H with one addition per entry (componentwise for complex
entries) and an exact halving, so ‖M̂ − H‖_F ≤ u‖H‖_F ≤ u√g‖H‖₂ (no underflow), and M̂ is exactly Hermitian (the
two sums of a symmetric pair are conjugate, floating-point addition being commutative). Hence e₁ := ‖M̂ − M_ex‖₂ ≤
S′(Γ_m g + u√g(1 + Γ_m g)). Weyl: |λ_i(M̂) − m̂_i| ≤ e₁. The eigensolver hypothesis: |est_i − λ_i(M̂)| ≤ 10g²u‖M̂‖₂ ≤
10g²u(S′ + e₁). The rounding term of D is r = Γ_{m+4} g S′(1 + 4u) + 10g²uS′ ≥ (Γ_m + 4u) g S′ + 10g²uS′
(Γ_{m+4} − Γ_m ≥ 4u in both cases). It covers e₁ + 10g²u(S′ + e₁) if e₁(1 + 10g²u) ≤ (Γ_m + 4u)gS′, which follows from
10Γ_m g² + (1 + Γ_m g)(1 + 10g²u)/√g ≤ 4. Under 10g²Γ_m ≤ 1: 10Γ_m g² ≤ 1, Γ_m g ≤ 0.1 and 10g²u ≤ 10g²Γ_m/2 ≤ 0.5
(Γ_m ≥ mu ≥ 2u), so the left side is at most 1 + 1.1 · 1.5 < 4. Without such a condition the composition is not
covered: the excess 10g²u e₁ is of order 10g³Γ_m uS′ and the available slack of order 4ugS′ (R-C2). For g = 1 the
Hermitian part and eigvalsh of a 1 × 1 matrix are exact and the condition is Γ_m ≤ 0.1. In every case the code can
reach (g = len(members), n the dimension) the condition holds by many orders of magnitude, but the statement's
hypotheses (g < 2²⁴, (w_S + n + 8)u < 1/2) do not imply it.

Step 4 (sum). |est_i − q| ≤ (2s + 2s² + η)S + r + (c + Sw/2)/γ₀ = D ≤ bound (Lemma D). ∎ — under the no-underflow
hypothesis of Step 3 and with the condition of R-C2.

*The underflow gap (R-C1).* Lemma 5 (b) is the standard-model bound of Higham's Lemma 3.1 / eq. (3.5): it needs every
rounding to be relative, which fails for results below 2⁻¹⁰²² (the absolute error is up to 2⁻¹⁰⁷⁵ per operation).
The corollary inherits the bound without the no-underflow hypothesis, and the code does not check it:
`approximate_symmetry_label` scans nothing, and `certify._underflow_operands` scans the claimed eigenvalues and
vectors and the operator, not the symmetry operators of `Options.approximate_symmetries`. The counterexample of
section 1, step by step: x_j = 1/16 exactly, λ = 5000T; fl(λx_j) = fl(312.5T) = 312T (tie to even), fl(x_j · 312T) =
fl(19.5T) = 20T (tie to even), and the sum of 256 subnormal terms is exact: M̂ = 5120T, while X^H S X = λ = 5000T is
the only eigenvalue of S. The code gives geom = T, rnd = 7T and sym = 3T (each upward step from 0 contributes T),
bound = 13T. All hypotheses hold exactly (x is a unit vector and an eigenvector of A = (1/256)·(all ones) with
eigenvalue 1, the other eigenvalue 0 lies at distance 1 from J = [1, 1], S = λI commutes with A, eigvalsh of a 1 × 1
matrix is exact). The deviation 120T exceeds the bound 13T. With allowed values {5000T, 5120T} (they contain the
eigenvalue of S, half the spacing 60T > 13T) the record is CERTIFIED with the value 5120T. Since the absolute
underflow contributions to each entry of M̂ are at most about (w_S + n + 2) · 2⁻¹⁰⁷⁵, an S with every nonzero entry of
modulus ≥ 2⁻⁹⁰⁰ (so S_r ≥ 2⁻⁹⁰⁰ unless S = 0, when M̂ = 0 is exact) keeps them below g(w_S + n + 2) · 2⁻¹⁰⁷⁴, far
below the slack 4ugS′ ≥ g · 2⁻⁹⁵¹ of the index shift for any w_S + n below 2¹²⁰; that is the natural fix (an
underflow scan of S, INCONCLUSIVE on a finding, as `moments.py` and `spectral_bounds.py` do for O). The same rounding
term is used by `eigenspace.certify_quantum_numbers` (S4); outside this document.

*The record and the refusals.* `approximate_symmetry_label` converts the vectors and S (`binary64`, `summed`), forms
M̂ and est, S_r = `inf_norm_upper(S)` (Theorem 1-fl, not re-derived), S_2 = `upper_float(S_norm, nonnegative=True)`
or S_r, c_up = `upper_float(c, nonnegative=True)`, and tests in this order: S ≠ S^H (dense: `numpy.array_equal`,
sparse: `count_nonzero` of S − S^H; both exact, a nan or an inf − inf entry counts as a difference) → NOT-CERTIFIED
with the reason naming `construct.hermitian_part`; a given norm with a failed conversion, a negative value, or
S_2 < max |Re S_ij|, |Im S_ij| (exact; |S_ij| ≤ ‖S‖₂) → NOT-CERTIFIED; a failed c → NOT-CERTIFIED. Then
t = `symmetry_label_bound(ec.sin_theta, ec.eta, S_2, c_up, J[0], J[1], ec.separation, g, n, w_S, k, S_round=S_r)`;
not valid or gamma_0 ≤ 0 → INCONCLUSIVE with one of two reasons. Otherwise the record holds D = t['bound'], the
hypothesis with c_up, the terms, `level_enclosure` = [⌊J_L⌋_F, ⌈J_U⌉_F] and gamma_0. This is the description of the
corollary, with three remarks (R-C3): the INCONCLUSIVE records hold the four base fields but not the commutator bound,
the level enclosure or gamma_0, which the last sentence of the statement seems to promise for every record; a
refused record holds the commutator bound (None when c itself is refused) but not the level enclosure or gamma_0; and
D = +∞ (a given S_norm = +∞, c = +∞, an overflowing sum) gives CERTIFIED-INTERVALS with an infinite bound, which is
true but uninformative (INCONCLUSIVE would be more accurate). Without a given norm the code passes S = S_r, as the
statement says ("S = S_r or a norm given by the caller").

*The call site (R-C4).* certify() passes J = (JL, JU) with JL = min(a − ε, min_i (μ_i − r_i)), JU = max(b + ε,
max_i (μ_i + r_i)) (a, b the smallest and largest claimed value of the cluster, ε the cluster radius, r_i the
members' Theorem 1 radii with the model shift) and sep = dist − ε, where dist bounds from below the distance from
[a, b] to the other enclosures and the window edges. With J = [a − ε, b + ε], γ₀ = sep + w/2 = dist + (b − a)/2 is
exactly the bound on the distance from the midpoint (a + b)/2. If a member's interval reached past a − ε by δ_L (or
past b + ε by δ_U), J would widen while sep stays, and γ₀ would exceed the guaranteed distance by max(δ_L, δ_U). In
the run J equalled [a − ε, b + ε] in all 30 clusters (with and without a model shift); I have not proved that a
member's radius never exceeds the cluster radius. Passing sep measured from J (min(JL − U_below, L_above − JU),
rounded down) or J = [a − ε, b + ε] would make the hypothesis hold by construction.

## 3 The hypotheses: where each is used, what is stronger than needed, what is missing

**(M-RN) and Lemma N.** Used for every step of 2.3 and for the strictness facts (w_hi ≥ T, p ≥ T, q ≥ T) that rule out
∞ · 0 in most products. Gradual underflow is needed (subnormal arguments; the run reaches them in the set
'subnormal'). NumPy's default error handling is needed (2.3, last paragraph).

**Lemma C and Lemma L.** Lemma D uses L only through ⌊J_L⌋_F, ⌊J_U⌋_F and ⌊sep⌋_F, and needs the extended values
(±∞ in, ±∞ out) only outside its hypotheses. Lemma L's type gate is wider than the statement (2.2).

**Lemma D: g < 2²⁴, (w_S + n + 8)u < 1/2, w_S ≥ 1, J_L ≤ J_U.** The first two are used as in 2.3 (viii); w_S ≥ 1 is not
needed; J_L ≤ J_U is needed for width ≥ w and gamma_0 ≤ γ₀ (with J_L > J_U the code may return a finite bound, 80
cases in the run, outside the statement). The integer parameters are not validated: n ≤ 0 is treated as 1 by
`gamma_dot_up`, and NumPy integers whose sum w_S + n + 4 overflows would wrap; both lie outside the hypotheses, and
`approximate_symmetry_label` passes Python integers for g and n and a row count for w_S.

**Lemma D: η.** The refusal test is on η̂; for the statement's "η outside [0, 1)" to be exact the hypothesis needs
η ≤ pred(1) or a binary64 η (R-D1).

**Corollary C12.** Missing: no underflow in the formation of fl(X^H S X) (R-C1) and, for the composition with the
eigensolver hypothesis as Lemma 5 (b) states it, 10g²γ̇_{w_S+n} ≤ 1 (R-C2). The hypothesis on γ₀ is used in exactly
the form stated (a lower bound on the distance from the midpoint); "sep is the separation of J from the rest" is
true at the call site because J = [a − ε, b + ε] there (R-C4). S Hermitian is checked by the code; S ≥ ‖S‖₂ for a
given norm, c ≥ ‖[A, S]‖₂ (from `commutator_bound`, Lemma 5 (a)), J and sep remain hypotheses, as the statement says.

## 4 The code against the statement

Read line by line at d7f445c; the run confirms that `symmetry_label_bound` equals the replica of 2.3 bit for bit in
11,000 cases. Points where the code does something the statement does not describe, or the extract differs:

1. The extract shows `lower_float` twice; `certify_ed/fp.py` defines it once. Cosmetic.
2. `lower_float` and `upper_float` accept every `numbers.Real` (2.2) and return ±∞ for ±∞ inputs.
3. `symmetry_label_bound`: a non-binary64 η just below 1 is refused (R-D1). `max(·, 0.0)` for w_lo relies on the
   argument order of Python's `max` for a nan, which only infinite J ends can produce (then gamma_0 is nan and the
   bound +∞). The ok flags of `upper_float(J_L)` and `lower_float(J_U)` are not tested (harmless, 2.3).
4. `approximate_symmetry_label`: no underflow check of S (R-C1); the INCONCLUSIVE and refused records lack the level
   enclosure and gamma_0, the INCONCLUSIVE ones also the commutator bound (R-C3); CERTIFIED-INTERVALS with D = +∞
   (R-C3); the record's sentence `statement` prints c and D with four significant digits rounded to nearest, so the
   printed D can be below the bound (the number in `bound` is exact; cosmetic).
5. The snapping to a lattice or to declared values is not part of the statement. It compares rounded quantities
   (`np.round(est / lattice) * lattice`, `np.abs(snapped - est) <= D`, half the spacing from `np.diff(av) / 2`); with
   the labels within D of the eigenvalues of S and D below half the spacing it decides correctly except when D or a
   label lies within a few ulps of half the spacing. A sentence in the statement, or comparisons rounded outward, would
   close it.
6. `width_S` is 0 for a sparse S without stored entries (Lemma D asks w_S ≥ 1; harmless, 2.3).
7. The call site forms J as a hull and sep from [a − ε, b + ε] (R-C4).

## 5 Machine check

Script `docs/proofs/independent/adversarial_c12_labels.py`, run on 2026-12-02 against `certify_ed` 3.3.1.dev0 of this
branch (d7f445c), Python 3.11.17, NumPy 2.4.4, SciPy 1.17.1, mpmath 1.4.1, Windows, seed 20261202, scale 1, 179 s;
output `docs/proofs/runs/adversarial_c12_labels.txt`. Spot check on the floor stacks with `--scale 0.1 --quick` (without
the call-site section): Python 3.9.23, NumPy 1.22.4, SciPy 1.8.1, mpmath 1.3.0, and Python 3.10.22, NumPy 1.24.4, SciPy
1.10.1, mpmath 1.4.1: on both, 0 violations of Lemmas L and D and of the corollary in the normal range (15,336
conversion checks, 3,300 calls of the bound, 40 label checks, 12 tight cases), every negative control detected, and the
subnormal counterexample reproduced (12 of 88 cases). Every pass/fail decision on Lemmas L and D, and on the conclusion
of Corollary C12 in sections 4 and 5 of the script, compares rational numbers (`fractions.Fraction`); the hypotheses of
the constructed corollary cases that involve A (s, η, c) come from mpmath at 60 digits with a relative margin of 10⁻¹²,
and the call-site check uses mpmath at 40 digits with comparisons closer than 10⁻³⁰ counted as undecided (none
occurred).

**Lemma L** (section 1 of the script): 139,075 exact checks of `lower_float` and `upper_float` against ⌊x⌋_F and ⌈x⌉_F
computed by integer arithmetic (the grid point m · 2^k below or above x, k = max(e − 52, −1074)): 19,987 random bit
patterns of finite binary64 numbers, 16 special values, 3 non-finite floats, 20,036 integers, 37,813 Fractions, 30,281
Decimals, 359 NumPy integers, 275 NumPy floats, 7 0-d arrays and 17 refused objects, and the 30,281 Decimals again under
the trapping context. 0 violations, no exception; 30,281 Decimals identical under the trapping context; 65 ±∞ inputs
returned as themselves; mpmath values accepted (10) and correct (9 of 9 finite). Negative controls: NC-L1, float(x) to
nearest as the downward conversion, exceeds x in 19,130 cases; NC-L2, the Decimal negated by unary minus (28-digit
context), gives a value other than ⌊x⌋_F in 1,237 cases.

**Lemma D** (section 2): 33,000 calls in 13 sets (9,000 typical, 3,000 each subnormal, overflow, J far from 0 off the
grid, sep near 0 and negative, 1,500 each for the other eight sets); 23,343 valid cases with exact checks of width ≥ w
and gamma_0 ≤ γ₀, 20,182 finite bounds compared with the exact D, 1,518 with gamma_0 ≤ 0 (all +∞), 1,643 with
bound +∞ from a non-finite term; 3,934 refused as the statement says (1,474 failed conversions, 1,796 negative,
664 η outside [0, 1)); 552 η in (pred(1), 1) refused (R-D1); 5,171 outside the hypotheses (infinite or huge
arguments, J_L > J_U); 0 violations, bound never nan; replica bit-identical in 11,000 of 11,000. Negative controls on
the 23,895 valid cases: NC-D1 (gamma_0 from the upper width) gamma_0 > γ₀ in 6,186; NC-D2 (gamma_0 rounded to
nearest) in 1,003; NC-D3 (no outward steps, float() conversions) bound < D in 10,811; NC-D4 (the 3.3.0
evaluation) gamma_0 > γ₀ in 4,799 and bound < D in 4,417. Observation: sep converted upward alone, gamma_0 > γ₀
in 20 cases.

**Corollary C12, constructed cases** (section 4): 180 cases (60 each with S diagonal, S = H diag(l) H^T/n with a
Sylvester-Hadamard H, n ∈ {4, 8, 16}, and the complex S = F diag(l) F^H/n with F the Fourier matrix of order 4 or its
Kronecker square; integer labels in [−2, 2]); A = W R diag(a) R^H W^H with 1 to 2n rotations, angles 2⁻²² to 1/2
between sectors and arbitrary within a sector; a cluster of g ≤ 3 values split by 0 or 2⁻⁴⁰ to 2⁻¹²; the rest at
distance 0.2 to 4; X the rounded cluster vectors perturbed by 10⁻³⁰ to 10⁻³ and rescaled; J as binary64 numbers,
Fractions or with sep as an exact Decimal; dense or sparse S; lattice 1, declared values −3..3, or none; S_norm none,
exact or 2.5; c as a float, a Fraction or a Decimal. 379 exact label checks, 0 violations; 89 CERTIFIED (none
wrong), 61 CERTIFIED-INTERVALS, 30 INCONCLUSIVE. Tight cases: 120 (binary64, Fraction and complex
variants), 0 violations, the bound above c′ by 22.9u to 42u relative. Negative controls: NC-C1 (c halved) and NC-C3
(sep doubled, γ₀ overstated) put the bound below the exact deviation in 120 of 120 tight cases each; NC-C2 (symmetry
term removed) leaves a label farther than geometric + rounding from every eigenvalue of S in 120 of 180 cases.

**Corollary C12, subnormal S** (section 5): 196 cases (S = λI, n ∈ {16, 64, 256, 1024}, λ = k · 2⁻¹⁰⁷⁴ with k
log-uniform in [1, 2¹⁶], and λ = odd · 2⁻ᵉ for e = 1000..1074), every hypothesis exact: 61 violate the
conclusion (largest deviation/bound 38.1, largest λ with a violation 2^-1058.2); one example with declared
values gives a wrong CERTIFIED value.

**Records** (section 6): 31 calls with a refused or edge argument; every status as described by the corollary; 4 of 4
non-Hermitian reasons name `construct.hermitian_part`; 7 INCONCLUSIVE records without gamma_0, level enclosure or
commutator bound; 2 CERTIFIED-INTERVALS records with D = +∞.

**Call site** (section 7): certify() on the 6-site Heisenberg ring and the ring with J₂ = 0.3 (exact spectra from the
S^z blocks in mpmath), the lowest k claims (k not cutting a multiplet), exact, rescaled by 10⁻⁹ or perturbed by 10⁻¹⁰
vectors, with and without the spec (model shift), approximate symmetries S^z (lattice 1), S^z + 10⁻³S^x₀ (lattice 1),
S^z + 0.05S^x₀ (no lattice) and S^z with declared values: 12 runs, 30 clusters, 120 records; J contained the cluster
eigenvalues, gamma_0 ≤ the exact midpoint distance and c ≥ ‖[H, S]‖_∞ ≥ ‖[H, S]‖₂ (exact rationals) in every record;
216 label checks, 0 violations; 90 CERTIFIED, 30 CERTIFIED-INTERVALS; J equalled [a − ε, b + ε] in 30 of 30.

**Totals.** 163,133 exact checks inside the hypotheses as stated (Lemma L 139,075, Lemma D 23,343, Corollary C12 379
label checks, 120 tight cases and 216 call-site label checks), 0 violations in the normal range; 61 of 196 cases of
Corollary C12 with subnormal S violate its conclusion (R-C1); every negative control detected (9 of 9); expectations
not met: 0.

**Limits of this check.** One host for the full run (binary64 long double, so a NumPy longdouble wider than binary64
is reasoning only); the operator-side hypotheses of the constructed corollary cases use mpmath with a margin, not
rationals; Proposition 2, Lemma 5 (a) and (b), Theorem 1-fl (`inf_norm_upper`) and the eigensolver allowance are
taken as given and only their outputs are checked; matrices are small (n ≤ 16 constructed, 64 at the call site); the
condition of R-C2 is derived, not exercised (no case reaches it).

## 6 Comparison with the original proof (read after sections 0 to 5 and the run were complete)

Sections 0 to 5 above were written and the script run before sections 2 to 6 of `docs/proofs/c12_labels.md`, its
verify script, its run record and its tests were opened; they were not changed afterwards (SHA-256 of sections 0 to 5
as then saved: f7e09422d70f47dffb8ac4cafc6f7cde71c9b06a2f1a16f865769ede947fd088). Step by step:

1. Lemma L. The same argument: F is symmetric under negation, −x is formed exactly (a NumPy integer through the
   Python integer, a Decimal by `copy_negate`), and Lemma C gives the least element of F above −x. The author adds
   that a bool is refused before the negation (−True would be the integer −1); section 2.2 has the gate before the
   negation without naming that reason. Neither proof treats ±∞ inputs or third-party types registered as
   `numbers.Real`; the two remarks of section 1 stand. Agree.
2. Lemma D. The same order and the same inequalities: the conversions on their sides, Lemma N for the upper width,
   the lower width, the half width and γ̂₀, then an induction over non-negative operands for the three terms, with
   2ŝ, g, 1 + 4u and 10g²u exact and every non-finite sum mapped to +∞. Two differences, neither an error: (i) the
   author applies Lemma N to Ĵ_U⁺ − Ĵ_L⁻ without the case of an infinite conversion (J beyond ±Ω), which section 2.3
   (i) treats (then ŵ = +∞); one sentence is missing. (ii) The author shows that every refusal of the statement is a
   test of the code ("η̂ < 1 implies η < 1"), not the converse; the case R-D1 (a non-binary64 η in (pred(1), 1),
   refused although the statement says valid) lies outside the author's proof and is a remark on the wording of the
   statement. Agree.
3. Corollary C12. The author's proof is two sentences: Proposition 2 and Lemma 5 (b) give an eigenvalue of S within
   (2s + 2s² + η)‖S‖₂ + (c + ‖S‖₂w/2)/γ_true + γS_r(1 + η)g(1 + 4u) + 10g²uS_r(1 + η), which is monotone in ‖S‖₂ and
   γ_true, hence at most D ≤ bound. Section 2.4 follows the same chain with the composition written out. (i) The
   author takes the eigensolver allowance as 10g²uS_r(1 + η), that is ‖M̂‖₂ ≤ (1 + η)S_r for the computed matrix; this
   holds only up to the second-order part of 2.4, Step 3 (R-C2 stands as a remark). (ii) Underflow: the author's "What
   is not claimed" names the subnormal range for the commutator bound c, and control (e) of the author's section 4
   finds the 3.3.0 evaluation of D below the exact D for S ≤ 5.0 · 10⁻²⁹⁴ because products in the bound underflowed;
   neither treats underflow in the formation of fl(X^H S X), whose rounding Lemma 5 (b) bounds in the standard model
   only. The counterexample of R-C1 is outside the author's proof and inside the statement's hypotheses; the gap
   stands. (iii) s ≥ 1 (R-C5) is not treated by the author. (iv) "The checks listed in the statement are the tests of
   the code (section 3)": agrees with section 2.4 except for the fields of the INCONCLUSIVE and refused records
   (R-C3). (v) Snapping: the author's "What is not claimed" says that the comparisons with half the spacing and with
   |snapped − est| use binary64 differences and np.round, exact for the lattices 1/2 and 1 and the values the library
   passes; this is item 5 of section 4 here, and adds no remark. (vi) The call site (R-C4) is not discussed; the
   statement leaves J and sep as hypotheses, so it remains a remark on the caller, not a gap of the corollary.
4. Section 4 of the original against section 5 here: consistent wherever they overlap (0 violations of Lemmas L and
   D). The author's controls (a) 3.3.0 γ₀, (b) to nearest without steps and (c) float() of a Fraction have
   counterparts here (NC-D1 and NC-D4, NC-D3, NC-L1); (d) and (e), on the 3.3.0 rounding term, are inside the 4,417
   cases of NC-D4 here, not separated. This run adds negative and tiny negative arguments, NumPy integer extremes,
   Decimal exponents of ±999999999 under a context that traps every signal, J off the grid far from 0, the integer
   parameters at their limits, refused and infinite arguments, and the corollary end to end (constructed cases with
   exact eigenvalues of S, tight cases, subnormal S, the call site in certify()), which the original's verify script
   does not run (its tests use the 8-site chain).
5. Section 5 of the original: "the 3.3.0 γ₀ exceeds the exact sep + w/2 ... by less than one ulp of γ₀" is consistent
   with the context and with NC-D1 and NC-D4 here (the size was not measured here). The first bullet (D for an exact
   symmetry with w = 0) agrees with the tight cases of section 5 here.
6. Section 6 of the original gives the independent re-derivation as pending; this document is that leg, with the
   verdicts below.

**Original verify run (reduced).** `python docs/proofs/verify_c12_labels.py --cases 20000 --seed 7` on this host
(2026-12-02, commit d7f445c, Python 3.11.17, NumPy 2.4.4, 7 s): Lemma L 3,813 values (f ≤ x, the greatest element of
F ≤ x, f = x for binary64 values) and 11 refused objects; Lemma D 5,000 argument sets (+∞ in 1,048), γ₀ and width in
5,000, replica bit-identical in 4,000; 0 violations; controls detected 61 / 1,464 / 242 / 832 / 10 (control (e):
largest S 4.75 · 10⁻²⁹⁴); "OK".

## 7 Verdict and suggested edits

Lemma L AGREES-WITH-REMARKS; Lemma D AGREES-WITH-REMARKS; Corollary C12 GAP; the context sentence on the 3.3.0 γ₀
AGREES. No ERROR. No violation of Lemma L or Lemma D, and none of the corollary in the normal range (163,133 exact
checks inside the hypotheses as stated); the corollary's conclusion fails for S in or near the subnormal range (61 of
196 cases, a wrong CERTIFIED value with declared values), which its hypotheses do not exclude. The proofs of the
author and of this document agree step by step; the findings concern a hypothesis the corollary does not state, the
composition with the eigensolver allowance at second order, and sentences of the statement.

Suggested edits (for the author; none changes the inequalities of Lemmas L and D):

1. Code and statement, R-C1: in `approximate_symmetry_label`, scan the stored S with `fp.underflow_scan` (threshold
   `UNDERFLOW_THRESHOLD`) and record INCONCLUSIVE with reason code UNDERFLOW_RISK on a finding (unless the caller has
   switched the scan off, as for `moments.py` and `spectral_bounds.py`), or add an absolute term (for example
   g(w_S + n + 2) · 2⁻¹⁰⁷⁴, upward) to the rounding term; add the hypothesis "no underflow in fl(X^H S X)" (or the
   threshold on S) to Corollary C12; include the operators of `Options.approximate_symmetries` in the INT-01 scan of
   certify(). Tests: S = 5000 · 2⁻¹⁰⁷⁴ I with the uniform vector of length 256, without and with the declared values
   {5000, 5120} · 2⁻¹⁰⁷⁴. The same term is used by `certify_quantum_numbers` (S4), outside this document.
2. Statement, R-C2: state the eigensolver hypothesis for the value used (the backward error of eigvalsh at most
   10g²u(1 + η)S_r), or add 10g²γ̇_{w_S+n} ≤ 1 to the hypotheses, or multiply the allowance by 1 + γg.
3. Statement, Lemma D (R-D1): "when the upward conversion of η is outside [0, 1)", or η ≤ pred(1) in the hypotheses.
4. Statement, Lemma L: ±∞ are returned as themselves with ok = True; other registered `numbers.Real` types are
   accepted (or let the gate test the listed types).
5. Statement or code, R-C3: say which records hold the commutator bound, the level enclosure and gamma_0 (or add them
   to the INCONCLUSIVE records); consider INCONCLUSIVE instead of CERTIFIED-INTERVALS when the bound is +∞.
6. Proof: one sentence for s ≥ 1 in the corollary (R-C5) and one for an infinite conversion of J in the width step of
   Lemma D.
7. Call site, R-C4: pass a separation measured from J (min(JL − U_below, L_above − JU), rounded down) or
   J = [a − ε, b + ε], so that γ₀ = sep + w/2 bounds the distance from the midpoint by construction.

## Re-derivation of the resolution (2026-12-08)

Not a human check. Written from the current section 1 and the code of branch docs/d62-proofs only; the author's proof
of the resolution not read; the comparison follows below once written.

### Proofs

**Corollary C12.** Hypotheses now stated: S Hermitian, ‖[A,S]‖₂ ≤ c, S ≥ ‖S‖₂, S_r ≥ ‖S‖_∞, J ⊇ the g cluster
eigenvalues with sep the distance from J to the rest of the spectrum, s ≥ ‖Q̂Q̂^H − P‖₂, η ≥ ‖X^H X − I‖₂, the
eigensolver allowance 10g²u(1 + η)S_r **for the value the bound uses**, and INT-01 (no product of the formation of
M̂ lands in the subnormal range). Given these, Proposition 2 of E-07 gives that every eigenvalue of the exact
X^H S X is within (2s + 2s² + η)S + (c + S w/2)/γ₀ of an eigenvalue of S, with γ₀ ≥ sep + w/2 the distance from the
midpoint of J to the other eigenvalues of A (the midpoint lies in J, and sep is measured from J, so every other
eigenvalue is at distance ≥ sep from J and ≥ sep + w/2 from the midpoint: correct, this is where "sep measured from
J" is needed, and the code's call site now supplies exactly that). Lemma 5 (b) adds γ̇‖X‖_F²‖S‖_∞ with
‖X‖_F² ≤ g(1 + η) and 10g²u‖M̂‖; the bound uses γ S_r(1 + η)g(1 + 4u) + 10g²u S_r(1 + η). The factor (1 + 4u) is
the one place where I must check the Frobenius bound: ‖X‖_F² ≤ g(1+η) is exact, and the code multiplies by (1+4u)
to absorb the step from ‖M̂‖ to S_r(1+η) — this is the author's allowance for the computed-vs-exact mismatch; it
is an assumption, stated as such. Under INT-01 the standard-model estimate of Lemma 5 (b) holds for fl(X^H S X).
Hence every computed eigenvalue of M̂ is within D of an eigenvalue of S, and by Lemma D t['bound'] ≥ D. The
sentence "no hypothesis s < 1 is needed" is re-derived: for s ≥ 1 the alignment term 2s + 2s² ≥ 3 ≥ 2‖Q̂Q̂^H − P‖₂
… and ‖X^H S X‖₂ ≤ (1+η)‖S‖₂, so every eigenvalue of M̂ is within (1+η)S ≤ (2s+2s²+η)S of 0, which is an
eigenvalue bound only if 0 ∈ spec(S). The claimed norm-bound argument of section 2 is not reproduced here (section 2
not given); I take the sentence on the author's word and mark it a dependency, not a gap of the corollary's
statement. **The earlier gap (underflow in fl(X^H S X))** is now a named hypothesis (INT-01) and is checked in part
by the scan at `davis_kahan.py:196`; the earlier counterexample S = 5000·2⁻¹⁰⁷⁴ I has every nonzero entry below
2⁻⁹⁰⁰, so `underflow_scan` fires and the record becomes INCONCLUSIVE/UNDERFLOW_RISK (203-206) instead of
CERTIFIED. Re-derived exactly: 5000·2⁻¹⁰⁷⁴ ≈ 2.47·10⁻³²⁰ < 2⁻⁹⁰⁰ ≈ 1.2·10⁻²⁷¹. Resolved for that case.
But the threshold is not sufficient in general (see Findings 1), which the statement concedes ("the part of the
no-underflow hypothesis that the scan does not see … remains a hypothesis").

**γ₀ and the call site.** Lemma D forms w_hi = sub_up(JU_up, JL_dn) ≥ w (128), w_lo = max(sub_down(JU_dn, JL_up), 0)
≤ w (129) and γ₀ = add_down(sep_dn, mul_down(w_lo, 0.5)) ≤ sep + w/2 (130) with sep converted **downward**
(121, Lemma L). Each step is outward by Lemma N, so γ₀ ≤ the exact sep + w/2 and w_hi ≥ the exact w; since γ₀
appears in a denominator and w in a numerator, both directions are safe. The guard γ₀ > 0 (132-133) prevents a
division by zero or a negative denominator. `certify` now passes J_c with **exact ends** (Fractions),
`certify.py:1640`, and measures sep from those ends: `1644-1645` form the hull JL/JU for the clash test only,
while `1663-1664` compute dist from U_below/L_above and sep = sub_down(dist, eps), i.e. from a − eps and b + eps,
the ends of J_c. The earlier finding ("γ₀ = sep + w/2 relies on J = [a − ε, b + ε]; sep is measured from those
ends while J is formed as a hull") is therefore **resolved**: J_c and the sep are now derived from the same pair of
ends, and the hull (JL, JU) of 1644-1645 is no longer passed to the label (1712 passes J_c). Remark: J_c is
(−∞, +∞) when eps is not finite (1641); then lower_float/upper_float give ∓∞, JL_dn ≤ JU_up holds, w_hi = ∞,
γ₀ = add_down(sep, ∞·0.5) = ∞ — wait, mul_down(w_lo, 0.5) with w_lo = max(sub_down(−∞ − … )) — JU_dn = −∞? No:
JU_dn = lower_float(+∞) = +∞ and JL_up = upper_float(−∞) = −∞, so sub_down(+∞, −∞) = +∞, w_lo = +∞, γ₀ = +∞ and
the symmetry term is (c + S·∞)/∞ = nan or 0. The bound is then non-finite or nan → `math.isfinite` at 141 maps it
to ∞ and 212-213 records INCONCLUSIVE. Safe, but the arithmetic passes through nan; worth a sentence.

**Lemma L, where it changed.** The statement now names ±∞ ((±∞, True)) and other `numbers.Real` types, covering
them "only where float() returns one of the two binary64 neighbours of x and that comparison is exact". Code
215-229: the 0-d unwrap (221-222), the refusals (223-225), the NumPy-integer exactification before negation (226-227,
avoiding the overflow of −(least int64)), the Decimal `copy_negate` (228, context-free) and the `-f + 0.0` that
turns −0.0 into +0.0 (229). Correct: lower_float(x) = −upper_float(−x) and −x is formed exactly, so f is the
greatest binary64 ≤ x. The earlier remark (mpmath.mpf accepted though said refused) is met by the new wording.

**Lemma D, where it changed.** η is now tested **after** its upward conversion (113, then 124: `0.0 <= eta < 1.0`),
so a non-binary64 η in (pred(1), 1) converts to 1.0 and is refused. That is the earlier remark's case: it is now
*stated* behaviour, not a contradiction with the statement. The (1 + 4u) factor at 136 is stated in the bound D.

### Code

- `symmetry_label_bound`: conversions `davis_kahan.py:112-121`; validity `124-126`; w_hi `128`, w_lo `129`, γ₀ `130`,
  record `131`, the γ₀ > 0 guard `132-133`; `one_eta` `134`; geometric `135`; rounding `136-137` (the (1+4u) factor
  at `136`); symmetry `138`; sum and the non-finite → ∞ map `139-141`.
- `approximate_symmetry_label`: binary64/summed `166-167`, cplx `170`, M and its Hermitian part `171-172`, S_inf
  `174`, S_2 `176`, c_up `177`, Hermitian `178`, the bound call `180-181`, the recorded enclosure `182`,
  the record with the commutator bound, the level enclosure and γ₀ `183-188`, the refusals `190-195`, the scan
  `196`, UNDERFLOW_RISK `203-206`, invalid/γ₀ ≤ 0 `207-211`, non-finite bound → INCONCLUSIVE `212-213`.
- Call site: `certify.py:1640` J_c with Fraction ends, `1642-1643` the recorded enclosure, `1663-1664` dist and sep
  from those ends, `1712` the pass of J_c to `labels_hook`; `davis_kahan.py:348` the pass to
  `approximate_symmetry_label`.
- Every record now holds `S_norm_bound`, `S_norm_given`, `S_inf_norm_bound`, `S_hermitian`, the commutator bound
  (None when refused, `186`), `level_enclosure` (`188`) and `gamma_0` (`188`) — including the refused and
  INCONCLUSIVE paths, since the record is built at `183-188` before the branches.

### Comparison with section 2 (read after the above)

**Corollary C12.** The author's assembly is mine: Proposition 2 of E-07 and Lemma 5 (b) give, per sorted eigenvalue
of the computed matrix, an eigenvalue of S within (2s + 2s² + η)‖S‖₂ + (c + ‖S‖₂w/2)/γ_true + γS_r(1 + η)g(1 + 4u) +
10g²uS_r(1 + η); the no-underflow hypothesis is what lets the relative estimate of Lemma 5 (b) cover the formation of
M̂; the eigensolver term is an assumption; the expression is non-decreasing in ‖S‖₂ and decreasing in γ_true, so
substituting S ≥ ‖S‖₂ and γ₀ ≤ γ_true can only increase it, and D ≤ t['bound'] by Lemma D. I reached the same chain
with the same constants, including the (1 + 4u) factor, which the author likewise presents as an allowance rather
than a derived quantity.

The one place where section 2 adds what I could not supply is the **s ≥ 1 case**. I had marked it a dependency on
section 2 and taken it on the author's word; the proof now gives it: Proposition 2 (b) is proved in E-07 for s < 1
(Lemma 3 there), and for s ≥ 1 one uses |m̂_i − m_i| ≤ ‖X^H S X‖₂ + ‖Q^H S Q‖₂ ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂,
the last step because 2s + 2s² ≥ 4 ≥ 2 for s ≥ 1. This is a crude but valid bound and it does not need 0 ∈ spec(S) —
my tentative reconstruction ("(1 + η)S ≤ (2s + 2s² + η)S of 0, an eigenvalue bound only if 0 ∈ spec(S)") was the
wrong route; the author compares m̂_i with m_i, the corresponding eigenvalue of the exact compression, not with 0.
Finding 6 of my earlier list is therefore closed: the sentence is established, not merely asserted.

On **γ₀ and the call site** the author's proof confirms my re-derivation and adds the historical note: sep =
sub_down(dist, ε) ≤ dist − ε is at most the distance from J to the claimed enclosures of the other eigenvalues and the
window edges, so γ_true ≥ sep + w/2 with w the *exact* width of J; and with ends rounded outward (3.3.0, which passed
the hull of the members' intervals) γ₀ = sep + w/2 could exceed what the enclosures support by up to one rounding of
an end. That is exactly the earlier finding, and the author names the fix as the one `certify.py:1640` now makes.
Agreed, and my Finding 3 stays resolved.

The author's proof does not discuss the 2⁻⁹⁰⁰ scan; INT-01 is taken as a hypothesis, consistent with my Finding 1 and
with the "What is not claimed" paragraph. That paragraph also disclaims two things I had not examined and do not
re-derive here: the comparison of the bound with half the declared spacing and with |snapped − est| is exact only for
the lattices 1/2 and 1, and the commutator bound `commutator_bound` keeps its own accounting, with a possible loss of
relative accuracy for a subnormal product |H||S|. Both are honest limitations outside the corollary's scope; I note
that the second is the same phenomenon as Finding 1, appearing in a second place.

### Runs

Scale 1, seed 20261208. Section C: checked 11042, observations 2415, violations 0, exceptions of the code under test
0, script errors 0. The printed observations are all of one kind — a non-finite bound, which the statement allows as
+∞ — and include the γ₀ = +∞ path of Finding 2. No case inside the hypotheses gave a bound below the exact quantity.

Negative controls. NC-C1 (γ₀ rounded upward, making the symmetry term too small) detected 4000 of 4000, NC-C2 (the
width rounded downward in the numerator) 4000 of 4000 and NC-C3 (the rounding term with every step to nearest)
4000 of 4000. These three are the substantive controls and they are saturated: every sampled case distinguishes the
correct direction from the flipped one, so the directed roundings of `davis_kahan.py:128-130, 136-138` are pinned.

Two controls are marked informational and are so for different reasons. **NC-C4** (the (1 + 4u) factor removed)
detected 400 of 400, but the factor is a fixed allowance rather than a rounded quantity, so every case compares a
larger constant with a smaller one and the comparison is a tautology: it confirms the script reads the constant, not
that the analysis needs that value. **NC-C5** (γ₀ from the hull instead of from J = [a − ε, b + ε]) detected 200 of
200, and is informational because the variant is not in the code — `certify` passes J_c with exact ends — so the
control re-enacts the 3.3.0 defect the author describes in section 2 rather than testing the present code. Both are
worth keeping as regression witnesses; neither is evidence about the current bound. No control in this section
detected nothing, so none is vacuous or ill-posed here.

### Findings

1. **The 2⁻⁹⁰⁰ scan is not sufficient for INT-01.** Unchanged, and confirmed by section 2, which assumes INT-01.
   Exact instance: S = diag(2⁻⁶⁰⁰, 2⁻⁶⁰⁰) with cluster components 2⁻⁶⁰⁰ — every scanned magnitude ≥ 2⁻⁹⁰⁰, the scan
   is empty, every product 2⁻¹²⁰⁰ flushes to 0. Observation, not a violation. Sound test: min|S| · min|X| ≥ 2⁻¹⁰²².
   The "What is not claimed" paragraph records the same phenomenon for `commutator_bound`.
2. **γ₀ = +∞ with an infinite J.** Unchanged: with ε not finite, `certify.py:1641` passes J_c = (−∞, +∞), the
   symmetry term at `davis_kahan.py:138` evaluates ∞/∞ = nan and line 141 maps it to +∞, recorded INCONCLUSIVE. No
   wrong bound; the arithmetic passes through nan, which is worth a sentence in the statement. Observation.
3. **J with exact ends:** resolved (`certify.py:1640`, `1663-1664`, `1712`), and section 2 names the pre-3.3.1 hull
   as the defect this change removes. None.
4. **The earlier subnormal counterexample** S = 5000·2⁻¹⁰⁷⁴ I: resolved — `davis_kahan.py:196` fires
   (5000·2⁻¹⁰⁷⁴ ≈ 2.47·10⁻³²⁰ < 2⁻⁹⁰⁰ ≈ 1.2·10⁻²⁷¹) and the record is INCONCLUSIVE/UNDERFLOW_RISK. None.
5. **The eigensolver allowance.** Fixed to the value the bound uses; remains an assumption on LAPACK, as section 2
   states. None.
6. **s ≥ 1.** Closed by section 2: |m̂_i − m_i| ≤ ‖X^H S X‖₂ + ‖Q^H S Q‖₂ ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂. No
   longer a dependency. None.

### Verdict

- **Lemma L (changed parts: ±∞, other real types):** AGREES. Earlier remark **RESOLVED**.
- **Lemma D (changed part: η tested after conversion, the (1 + 4u) factor):** AGREES.
- **Corollary C12:** AGREES-WITH-REMARKS — true under the now-named INT-01; section 2 supplies the s ≥ 1 case I had
  taken on trust, so Finding 6 is closed; the scan remains a partial check, as the statement says (Finding 1).
  Earlier finding **PARTLY RESOLVED**.
- **Call site (J with exact ends, sep from those ends):** AGREES — section 2 names the pre-3.3.1 hull as the defect
  removed. Earlier finding **RESOLVED**.

**Verdict: AGREES-WITH-REMARKS; the earlier C12 gap is PARTLY RESOLVED (named and partly checked).**
UNVERIFIED (D-12).
