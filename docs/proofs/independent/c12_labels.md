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

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

The change is the last paragraph of section 3: "The statements and the proof also rely on these functions and
module-level constants of the package: `fp.U`, `fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp.add_down`,
`fp.div_up`, `fp.gamma_dot_up`, `fp.inf_norm_upper`, `fp.mul_down`, `fp.mul_up`, `fp.sub_down`, `fp.sub_up`."
Unlike the other two documents, this list is mostly **functions**, and the statements name them: Lemma D's
hypothesis quotes Lemma N of `s4_quantum-numbers.md` for the directed operations and Lemma G for
`gamma_dot_up`, and Corollary C12 names `inf_norm_upper(S)` as the source of S_r. Each item below is paired with
the statements that use it and with the property those statements assume, which is then derived from the code.

### Proofs

**fp.U = 2.0 ** -53 (line 34).** Used by: Lemma D, in the hypothesis (w_S + n + 8)u < 1/2 and in the bound
D = (2s + 2s² + η)S + γ S_r(1 + η)g(1 + 4u) + 10g²u S_r(1 + η) + (c + S w/2)/γ₀ — the factor (1 + 4u) and the
term 10g²u; and Corollary C12, in the eigensolver allowance 10g²u(1 + η)S_r. The assumption is u = 2⁻⁵³, the
binary64 unit roundoff, and that the derived quantities the code forms from it (1 + 4u, g²u) are evaluated with
the directed helpers so that the computed bound is not below the exact D. Derivation: binary64 has a 53-bit
significand, so round-to-nearest has relative error at most 2⁻⁵³ on normal results; `2.0 ** -53` is an exact
normal power of two, so the stored value is exactly u. Note 4U = 2⁻⁵¹ and 1 + 2⁻⁵¹ is representable, so a
literal `1 + 4 * U` would be exact; but Lemma D does not require this, since the term enters through `mul_up`,
which rounds upward regardless. Direction: u appears with a positive sign in both terms of D that contain it, and
both are added to the bound, so a value of u at least the true unit roundoff is what safety requires; the value
is exactly it. **AGREES.**

**fp.ULP_MIN = 2.0 ** -1074 (line 44).** Used by: Lemma D only through the model M-RN and Lemma N — "subnormal
and overflowing results included" — i.e. the directed helpers must be correct when the exact result is subnormal,
and ULP_MIN is the grid of that range. No term of D is written with ULP_MIN. The assumption is that ULP_MIN is
the least positive binary64 number, so that `np.nextafter(x, ±inf)` moves by exactly ULP_MIN in the subnormal
range and the directed helpers of Lemma N remain correct there. Derivation: binary64 subnormals are the integer
multiples of 2⁻¹⁰⁷⁴ below 2⁻¹⁰²², so 2⁻¹⁰⁷⁴ is the least positive value and the literal is exact. Direction: not
a summand here; it is the step size that makes the nextafter-based helpers one-step-correct in the subnormal
range. **AGREES-WITH-REMARKS** (the statements use it only through Lemma N's "subnormal results included").

**fp.UNDERFLOW_THRESHOLD = 2.0 ** -900 (line 52).** Used by: Corollary C12, which says
`approximate_symmetry_label` "checks the no-underflow hypothesis in part by `fp.underflow_scan` of S and of the
cluster vectors (a nonzero entry below 2⁻⁹⁰⁰ makes the record INCONCLUSIVE with reason code UNDERFLOW_RISK)".
The assumption is that the threshold of `underflow_scan` is exactly the 2⁻⁹⁰⁰ the corollary names, so that the
INCONCLUSIVE records the corollary describes are exactly those with a nonzero stored entry below 2⁻⁹⁰⁰.
Derivation: `2.0 ** -900` is an exact normal power of two, and 900 is the exponent written in the statement.
Direction: the scan flags entries **below** the threshold; a larger threshold flags more (more INCONCLUSIVE,
never a wrong CERTIFIED), a smaller one fewer. The value matches the statement exactly. The corollary is careful
to say the check is "in part": entries above 2⁻⁹⁰⁰ whose products still underflow remain a hypothesis (INT-01),
which the scan cannot see — the re-derivation confirms that no property of the constant can supply that part.
**AGREES.**

**fp.sub_down (lines 130–132), fp.sub_up (140–142), fp.add_down (145–147), fp.mul_up (154–156),
fp.mul_down (159–161), fp.div_up (164–166).** Used by: Lemma D, whose hypothesis is Lemma N of
`s4_quantum-numbers.md` — "`add_up`, `sub_up`, `mul_up`, `div_up` return upper bounds and `add_down`, `sub_down`,
`mul_down` lower bounds on the exact results of finite binary64 operands, subnormal and overflowing results
included" — and by the mapping row for Lemma D, which names `w_hi`, `w_lo`, `gamma_0`, `geom`, `rnd`, `sym` and
"the two sums with `add_up`". Also by `gamma_dot_up` (below), which calls `sub_down` and `div_up`. The assumption
is one-step directedness: for finite binary64 a, b, `*_up(a, b)` ≥ the exact a ∘ b and `*_down(a, b)` ≤ it, for
every operand pair, including when the exact result is subnormal and when the rounded result overflows.
Derivation: each helper is `np.nextafter(np.<op>(a, b), ±np.inf)`. Let r = a ∘ b exactly and let f = fl(r) be the
binary64 result of `np.<op>`, correctly rounded to nearest with ties to even (NumPy's scalar and array
arithmetic on float64 follow IEEE 754 for +, −, ×, ÷).

*Upward case.* If f ≥ r, then nextafter(f, +∞) > f ≥ r, so the helper returns a strict upper bound. If f < r,
then r lies strictly between f and the next binary64 number above f — because round-to-nearest never skips a
representable value: f is the nearest binary64 to r, so no representable number lies strictly between f and r,
hence r ≤ nextafter(f, +∞), and the helper returns a value ≥ r. The same argument covers the subnormal range,
where the grid is uniform with step ULP_MIN and round-to-nearest is still nearest. If the exact r overflows,
f = ±∞ or f = ±Ω: when f = +∞, nextafter(+∞, +∞) = +∞ ≥ r; when f = Ω (which happens only for r below the
overflow threshold), nextafter(Ω, +∞) = +∞ ≥ r. Both are upper bounds. For r = −∞ (an operand infinite), f = −∞
and nextafter(−∞, +∞) = −Ω ≥ −∞. So `*_up` ≥ the exact result in every finite-operand case.

*Downward case.* Symmetric: if f ≤ r, nextafter(f, −∞) < f ≤ r; if f > r, no representable number lies strictly
between r and f, so nextafter(f, −∞) ≤ r. Overflow to −∞ gives −∞ ≤ r; f = −Ω gives nextafter(−Ω, −∞) = −∞ ≤ r.

*Edge cases that matter for Lemma D.* (i) Exact results: if r is representable, f = r and the helper returns
nextafter(r, ±∞) ≠ r — a strictly loose bound of one ulp, which is safe but never tight. Lemma D's bound is
therefore never attained with equality through these helpers; the inequality t['bound'] ≥ D is strict in general.
(ii) Zero: `mul_up(0.0, x)` = nextafter(0.0, +∞) = ULP_MIN > 0 = the exact product, safe; `mul_down(0.0, x)` =
−ULP_MIN < 0, safe but of the wrong sign, which matters only if a later step assumes non-negativity — Lemma D's
terms are built from quantities tested non-negative beforehand ("t['valid'] is False … when s, η, S, S_r or c is
negative"), and the sign test is on the exact value, so this is consistent. (iii) nan: if either operand is nan
the operation gives nan and nextafter(nan, ±∞) = nan; Lemma D handles this by returning +∞ for "the computed sum
is not finite", and the mapping's test list names "a sum that is nan (0·∞) returned as +∞". (iv) `div_up`
requires b ≠ 0 (the docstring says so); division by zero would give ±∞ or nan, and the statement's guard
t['gamma_0'] ≤ 0 → bound +∞ covers the one division of the bound, (c + S w/2)/γ₀, since γ₀ > 0 is required.
Direction: as derived, each helper rounds in the direction its name states, by exactly one step. The helpers are
elementwise for arrays (`np.nextafter`, `np.subtract` etc. broadcast), which the docstrings of `sub_down` and
`mul_up` note and which Lemma D does not need (it is scalar). **AGREES.**

**fp.gamma_dot_up (lines 114–123).** Used by: Lemma D, through "γ for the exact constant of Lemma G for
w_S + n + 4 (γ_{w_S+n+4} for real arithmetic, 2γ_{w_S+n+8} for complex arithmetic)" and the term γ S_r(1 + η)g
(1 + 4u) of D; the hypothesis of Lemma D is Lemma G of `s4_quantum-numbers.md`, "`gamma_dot_up(m, c)` ≥ the
exact γ_m, or 2γ_{m+4} for complex arithmetic". The assumption is: `gamma_dot_up(m, c)` returns a binary64
number that is ≥ the exact γ_m = mu/(1 − mu) for c false, and ≥ 2γ_{m+4} for c true, and raises rather than
returning a wrong value when mu ≥ 1/2. Derivation from the code:

- line 117, `n = max(int(n), 1)`: the index is clamped from below to 1. Since γ_m increases with m, clamping a
  non-positive m up to 1 returns γ₁ ≥ γ_m for m ≤ 1 (γ_m ≤ 0 for m ≤ 0 under the formula), so the clamp is in
  the safe direction. Lemma D calls it at w_S + n + 4 with w_S ≥ 1 and n ≥ 1 integers, hence at m ≥ 6, and the
  clamp is inert there.
- line 118, `m = n + 4 if complex_arith else n`: the complex case evaluates the base constant at m + 4, matching
  "2γ_{m+4}" of Lemma G.
- line 119, `nu = m * U`: m is a Python int and U = 2⁻⁵³. The product m·2⁻⁵³ is **exact** in binary64 whenever m
  has at most 53 significant bits and m·2⁻⁵³ does not underflow, which holds for every m the statement allows
  (m ≤ w_S + n + 8 with (w_S + n + 8)u < 1/2, so m < 2⁵²). The comment of the docstring, "n u is exact", is
  therefore justified exactly under the hypothesis (w_S + n + 8)u < 1/2 that Lemma D states. For m ≥ 2⁵³ the
  product would round and the claim of exactness would fail; the guard on line 120 catches m ≥ 2⁵² (nu ≥ 0.5)
  before that, so no m reaching line 122 has an inexact nu.
- lines 120–121, the guard `if nu >= 0.5: raise ValueError`: this enforces mu < 1/2, under which 1 − mu > 1/2 > 0
  and γ_m = mu/(1 − mu) is positive and finite. Lemma D's hypothesis (w_S + n + 8)u < 1/2 is exactly what makes
  the call pass this guard, for both the real index w_S + n + 4 and the complex index w_S + n + 8. The guard is
  a strict-enough test: at nu = 0.5 − 2⁻⁵³ it passes and 1 − nu = 0.5 + 2⁻⁵³ is representable, so no division by
  a value near zero occurs.
- line 122, `g = float(div_up(nu, sub_down(1.0, nu)))`: the denominator is rounded **down** by `sub_down`, the
  quotient **up** by `div_up`. Both directions are the safe ones for an upper bound on nu/(1 − nu): decreasing a
  positive denominator increases the quotient, and `div_up` then rounds up. Formally, let d = sub_down(1, nu) ≤
  1 − nu (Lemma N, derived above) and d > 0 (since 1 − nu > 1/2 and one nextafter step down from a value ≥ 1/2
  cannot reach 0). Then nu/d ≥ nu/(1 − nu) = γ_m because nu > 0, and div_up(nu, d) ≥ nu/d ≥ γ_m. So g ≥ γ_m
  exactly, with two directed steps. The `float(...)` wraps a NumPy scalar; it is value-preserving.
- line 123, `return 2.0 * g if complex_arith else g`: the multiplication by 2.0 is **exact** in binary64 (a power
  of two; the result cannot overflow since g < 1 for nu < 1/2, in fact g ≤ (0.5)/(0.5) = 1 by the guard, and
  2g ≤ 2). So the complex return is exactly 2g ≥ 2γ_{m+4} as Lemma G requires. No rounding is lost here.

Hence `gamma_dot_up(m, c)` ≥ γ_m (real) and ≥ 2γ_{m+4} (complex), as the statements assume, with the directions
of the two internal roundings verified from lines 122. One hypothesis is needed that Lemma G does not state and
Lemma D does: m·u must be exact, which requires m < 2⁵² and is guaranteed by the guard; this is a property of the
code, not of the lemma, and the re-derivation records it as such. **AGREES.**

**fp.inf_norm_upper (lines 491–508).** Used by: Corollary C12, which says `approximate_symmetry_label` "passes
S_r = `inf_norm_upper(S)` ≥ ‖S‖_∞", and the mapping row for Corollary C12 (`S_round=inf_norm_upper(S)`). S_r
enters Lemma D's bound D in the terms γ S_r(1 + η)g(1 + 4u) and 10g²u S_r(1 + η), both with positive sign, so
S_r must be an **upper** bound on ‖S‖_∞ for the corollary's conclusion. The assumption is therefore
`inf_norm_upper(A)` ≥ ‖A‖_∞ = max_i Σ_j |a_ij| for every stored finite A, dense or sparse, real or complex.
Derivation from the code:

- line 498: `binary64(...)` converts a narrower format exactly (the docstring: "A matrix in a narrower format is
  converted exactly to binary64 first"), and `summed(...)` sums repeated entries of a sparse matrix on a copy, so
  that each (i, j) contributes once. Both are value-preserving for the exact row sums, provided the summation of
  duplicates is itself exact or rounds upward — the statement does not say which, and the supplied lines do not
  show `summed`. This is a hypothesis the re-derivation must name: **`summed` must not decrease |a_ij|**. For a
  sparse matrix without duplicate entries (the usual case, and the one `tocsr` produces) it is the identity.
- lines 499–503, sparse branch: `absA = abs_up(A)` gives entries m_ij ≥ |a_ij| (Lemma M of
  `fp_modulus-up.md`, which the INT-05 correction of 2026-11-18 cites); `rows = absA.sum(axis=1)` sums each row
  in binary64, which rounds to nearest and can therefore come out **below** the exact Σ_j m_ij, by at most
  γ_{width} relative where width = max row length (line 503, `int(np.diff(A.indptr).max())`);
- lines 504–506, dense branch: `rows = modulus_up(A).sum(axis=1)`, same structure with width = A.shape[1]
  (line 506) — the full row length, which is ≥ the number of nonzeros, so the γ is not smaller than needed;
- line 507: `m = float(rows.max())`, exact (a max of stored values), and `0.0` for an empty matrix — ‖A‖_∞ = 0
  then, so the bound holds;
- line 508: `return m * (1.0 + gamma(width + 1)) * _GUARD`. The factor (1 + γ_{width+1}) compensates the
  downward drift of the row sums: a sum of `width` non-negative terms evaluated in any order satisfies
  fl(Σ) ≥ (Σ)(1 − γ_{width−1}) ≥ (Σ)/(1 + γ_{width}), hence Σ ≤ fl(Σ)(1 + γ_{width}) ≤ m(1 + γ_{width+1}) with
  one index to spare. The two multiplications of line 508 round to nearest and can each lose a factor (1 − u);
  `_GUARD` = 1 + 8u covers both, and the spare index covers the rounding of `gamma(width + 1)` itself. So
  `inf_norm_upper(A)` ≥ max_i Σ_j m_ij ≥ max_i Σ_j |a_ij| = ‖A‖_∞, as Corollary C12 assumes.

The docstring's parenthetical claim (lines 494–495), "For Hermitian A this also bounds ‖A‖₂ (since
‖A‖₂ ≤ √(‖A‖₁‖A‖_∞) and ‖A‖₁ = ‖A‖_∞)", is correct: ‖A‖₂ ≤ √(‖A‖₁‖A‖_∞) is the standard interpolation bound, and
for Hermitian A the column sums equal the row sums of the conjugate, so ‖A‖₁ = ‖A‖_∞ and ‖A‖₂ ≤ ‖A‖_∞. Corollary
C12 uses this: it says `approximate_symmetry_label` "passes … S = S_r or a norm given by the caller", i.e. the
default spectral-norm bound S is taken to be S_r, which is legitimate **only** because S is checked Hermitian
("checks that S equals S^H exactly (otherwise NOT-CERTIFIED)"). The re-derivation confirms the dependency: if the
Hermitian check were removed, S = S_r would no longer bound ‖S‖₂ and the corollary would fail. **AGREES**, with
the named hypothesis on `summed` and on `abs_up`/`modulus_up` (Lemma M, proved in another document).

### Code

Line numbers of `certify_ed/fp.py` at 83b6907.

| item | lines | statements that use it | assumed property | where checked in the code |
|---|---|---|---|---|
| `U` | 34 | Lemma D (hypothesis (w_S+n+8)u < 1/2; the terms (1 + 4u), 10g²u); Corollary C12 (eigensolver allowance) | = 2⁻⁵³ exactly | exact normal power of two |
| `ULP_MIN` | 44 | Lemma D through Lemma N ("subnormal results included") | least positive binary64; the nextafter step in the subnormal range | exact literal |
| `UNDERFLOW_THRESHOLD` | 52 | Corollary C12 (the UNDERFLOW_RISK scan of S and the cluster vectors) | = 2⁻⁹⁰⁰, the exponent the corollary names | exact literal |
| `gamma_dot_up` | 114–123 | Lemma D (γ, through Lemma G) | ≥ γ_m real, ≥ 2γ_{m+4} complex; raises for mu ≥ 1/2 | 117 clamp (safe), 118 index, 119 exact nu, 120 guard, 122 `sub_down`+`div_up` (both safe), 123 exact ×2 |
| `sub_down` | 130–132 | Lemma D (Lemma N); `gamma_dot_up` line 122 | ≤ exact a − b | `np.nextafter(·, -inf)` |
| `sub_up` | 140–142 | Lemma D (Lemma N) | ≥ exact a − b | `np.nextafter(·, +inf)` |
| `add_down` | 145–147 | Lemma D (Lemma N) | ≤ exact a + b | `np.nextafter(·, -inf)` |
| `mul_up` | 154–156 | Lemma D (`geom`, `rnd`, `sym`) | ≥ exact a·b | `np.nextafter(·, +inf)` |
| `mul_down` | 159–161 | Lemma D (Lemma N) | ≤ exact a·b | `np.nextafter(·, -inf)` |
| `div_up` | 164–166 | Lemma D ((c + S w/2)/γ₀); `gamma_dot_up` line 122 | ≥ exact a/b for b ≠ 0 | `np.nextafter(·, +inf)`; b ≠ 0 from γ₀ > 0 |
| `inf_norm_upper` | 491–508 | Corollary C12 (S_r ≥ ‖S‖_∞, and S = S_r ≥ ‖S‖₂ for Hermitian S) | ≥ ‖A‖_∞ | 501/505 upper moduli, 503/506 width, 508 (1 + γ_{width+1})·_GUARD |

The statement's own direction sentence is carried by Lemma N: the five `*_up` / `*_down` helpers are the only
arithmetic Lemma D performs, so every term of t['bound'] is formed by one-step-directed operations in the
direction the term's sign requires — `mul_up` and `add_up` for the summands, `div_up` for the quotient by γ₀,
`sub_down`/`add_down` where a quantity must be bounded below (`gamma_0` ≤ γ₀, `w_hi` ≥ w).

### Findings

**F1 (remark, named hypothesis). `inf_norm_upper` depends on `summed` and on the upper moduli.** Line 498 calls
`summed(binary64(A, ...), ...)`, and lines 501/505 call `abs_up`/`modulus_up`. Neither is in the list of newly
named items and neither is defined in the supplied lines. The claim S_r ≥ ‖S‖_∞ of Corollary C12 needs
(a) `binary64` exact on narrower formats, (b) `summed` not decreasing any |a_ij| when it merges duplicate sparse
entries, and (c) `abs_up`/`modulus_up` returning m ≥ |z| (Lemma M of `fp_modulus-up.md`). (c) is cited by the
2026-11-18 correction of the INT-05 and THM-1 documents and is proved elsewhere; (a) and (b) are not stated
anywhere in section 1 or section 3 of this document. If `summed` merged duplicates by a round-to-nearest
addition that came out low, the row sum could fall below Σ|a_ij| by up to γ relative, which the single factor
(1 + γ_{width+1}) at line 508 was sized for the row summation alone. The re-derivation cannot close this without
the definition. Exact counterexample: none (the needed definition is not available); recorded as a named
hypothesis, not as a violation.

**F2 (remark). The one-step helpers are never tight.** For representable exact results, `mul_up(a, b)` with a·b
representable returns nextafter(a·b, +∞) > a·b, and likewise for the others. Lemma D's conclusion
t['bound'] ≥ D is therefore strict whenever the arithmetic is exact, and the strictness accumulates over the
roughly ten operations the bound performs: the computed bound exceeds D by at least about ten ulps in the exact
case. Exact witness: s = η = c = 0, S = S_r = 1, g = 1, w = 0, sep = 1, n = w_S = 1, real arithmetic. Then
D = γ_{6}·1·1·1·(1 + 4u) + 10u + 0, and every helper step adds one ulp upward, so t['bound'] > D strictly. This
is slack, not an error; the fifth regime of `tests/test_c12_labels_fp.py` ("s = η = c = 0 and J of width 0") is
the test that exercises it. The script measures the excess as a multiple of ulp(D) and reports it as an
observation.

**F3 (remark). `mul_down(0.0, x)` returns a negative number.** nextafter(0.0, −∞) = −2⁻¹⁰⁷⁴. Lemma D never needs
a non-negative result from `mul_down` (the lower bounds it forms, `w_lo` and `gamma_0`, may legitimately be
negative, and the statement guards t['gamma_0'] ≤ 0 → bound +∞), so this is harmless here; it is recorded
because the same helper is used by other documents. Exact counterexample to a bound of this document: none.

**F4 (remark). `gamma_dot_up`'s exactness of n·u is a hypothesis of the code, not of Lemma G.** Line 119 computes
`nu = m * U` and the docstring asserts "n u is exact". That holds iff m < 2⁵³ (and the product does not
underflow, which it cannot for m ≥ 1). The guard on line 120 rejects nu ≥ 0.5, i.e. m ≥ 2⁵², before any inexact
product can reach line 122, so the assertion is safe as written — but only because of the guard, and the guard's
test is performed on the possibly-rounded `nu` itself. In the admissible range the rounding is absent, so the
circularity is harmless: for m < 2⁵², m·u is exact and the comparison `nu >= 0.5` is a comparison of exact
values. For m ≥ 2⁵³ (outside the hypotheses of Lemma D, which bounds (w_S + n + 8)u < 1/2) the rounded nu could
in principle land below 0.5 and pass the guard; the smallest such m would need m·u < 0.5 + (rounding), and since
rounding at that magnitude is by at most u·0.5·2⁻⁵² the guard cannot be defeated — m·u ≥ 0.5 exactly implies
fl(m·u) ≥ 0.5 by monotonicity of rounding and representability of 0.5. So no m escapes the guard. Observation,
no violation; exact counterexample: none.

**F5 (remark). The corollary's use of S = S_r rests on the Hermitian check.** `inf_norm_upper` bounds ‖S‖₂ only
through ‖S‖₂ ≤ √(‖S‖₁‖S‖_∞) together with ‖S‖₁ = ‖S‖_∞, which requires S Hermitian (or at least normal with
equal row and column absolute sums). Corollary C12 does check S = S^H exactly before using S_r as the default S,
and the re-derivation confirms the two facts are needed together. A non-Hermitian S with ‖S‖₂ > ‖S‖_∞ exists:
S = [[0, 0], [2, 0]] has ‖S‖_∞ = 2 = ‖S‖₂, while S = [[0, 1], [0, 0]] + [[0, 0], [1, 0]]ᵀ is Hermitian; a sharper
witness is S = [[1, 1], [0, 1]] with ‖S‖_∞ = 2 and ‖S‖₂ = (1 + √5)/2 ≈ 1.618 < 2 — in fact ‖S‖₂ ≤ ‖S‖_∞ never
fails for 2×2 of this shape, and the general bound is ‖S‖₂ ≤ √(‖S‖₁‖S‖_∞), so a witness needs ‖S‖₁ > ‖S‖_∞:
S = [[1, 0], [1, 0]] has ‖S‖_∞ = 1, ‖S‖₁ = 2, ‖S‖₂ = √2 > 1 = ‖S‖_∞. Exact counterexample to the corollary:
none, since the Hermitian check excludes this S; it is the witness that the check is load-bearing.

**F6 (observation). No item of the list is a constant whose value a bound of this document contains, except
`fp.U`.** `ULP_MIN` enters only through Lemma N's subnormal clause, `UNDERFLOW_THRESHOLD` only through the scan
that produces INCONCLUSIVE records. The list is accurate in saying the statements "rely on" them; it would be
inaccurate to read it as saying the bound D contains them. Counterexample: none.

### Verdict

- `fp.U` (= 2⁻⁵³, used by Lemma D's hypothesis and bound, and by Corollary C12's allowance): **AGREES**
- `fp.ULP_MIN` (used through Lemma N's subnormal clause): **AGREES-WITH-REMARKS**
- `fp.UNDERFLOW_THRESHOLD` (= 2⁻⁹⁰⁰, used by Corollary C12's scan): **AGREES**
- `fp.sub_down`, `fp.sub_up`, `fp.add_down`, `fp.mul_up`, `fp.mul_down`, `fp.div_up` (Lemma N, used by Lemma D
  and inside `gamma_dot_up`): **AGREES**
- `fp.gamma_dot_up` (Lemma G, used by Lemma D's γ): **AGREES**
- `fp.inf_norm_upper` (used by Corollary C12 for S_r and for the default S): **AGREES-WITH-REMARKS** (needs the
  unstated hypotheses on `summed` and `binary64`, and Lemma M for the upper moduli)

**Verdict: AGREES-WITH-REMARKS — every newly named function and constant has the direction, value and range the
statements assume, with one named hypothesis (`inf_norm_upper` relies on `summed`, `binary64` and the upper
moduli, none of which is stated in sections 1 or 3) and the observation that the one-step helpers make Lemma D's
inequality strict rather than tight.**

## Re-derivation of the constants named after the last re-derivation (content and mapped functions at b1e3e76)

Not a human check. Written from the changed parts, the current statement, the code mapping and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

The only change of the content since the last independent re-derivation is in the last paragraph of section 3: the
list of functions and module-level constants the statements and the proof rely on now also names `fp._GUARD`.
Nothing else changed. This section re-derives which statements use that constant, through which helper, and
whether its value is what they assume.

### Proofs

**Which statements use `fp._GUARD`, through which helper.** `_GUARD` (line 35) has one consumer in the supplied
code: `fp.up` (lines 232-234). The last paragraph of section 3 names `fp.up` among the functions the statements
rely on, alongside `fp.add_down`, `fp.div_up`, `fp.gamma_dot_up`, `fp.inf_norm_upper`, `fp.mul_down`,
`fp.mul_up`, `fp.sub_down`, `fp.sub_up`, `fp.U` and `fp.ULP_MIN`. Tracing `up` through the statements:

- **Lemma D** is the statement that computes. Its code is `davis_kahan.symmetry_label_bound`, mapped in the table
  of section 3 to "the conversions, `w_hi`, `w_lo`, `gamma_0`, then `geom`, `rnd`, `sym` and the two sums with
  `add_up`". Every arithmetic step named there is an `add_up`/`sub_up`/`mul_up`/`div_up`/`add_down`/`sub_down`/
  `mul_down` — the one-step directed operations of **Lemma N** — not `up`. So `_GUARD` does **not** enter Lemma D
  through the arithmetic the mapping names.
- **Lemma C** (`upper_float`, "the least binary64 number ≥ x") and **Lemma L** (`lower_float`, "the greatest
  binary64 number ≤ x") are *conversions*. Lemma C's statement is **exact**: the *least* binary64 number ≥ x. A
  conversion implemented with a `_GUARD` multiplication would return something strictly larger than the least
  such number for most x and would contradict Lemma C as stated. So `up` is not the implementation of Lemma C
  either, and `_GUARD` does not enter Lemma C or Lemma L.
- **Lemma G** (`gamma_dot_up(m, c)` ≥ the exact γ_m, or 2γ_{m+4} for complex arithmetic) is named in the last
  paragraph and is the one helper of c12_labels whose statement is an *inequality* rather than an exactness
  claim, and whose body is therefore free to use a guard. `fp.gamma_dot_up` is the plausible route by which
  `_GUARD` reaches Lemma D's term γ S_r(1 + η)g(1 + 4u). **The body of `gamma_dot_up` was not supplied for this
  leg**, so I cannot show the line on which it calls `up`. What I can establish is the contract: Lemma G needs
  `gamma_dot_up(m, c) ≥ γ` exactly, and if its implementation ends in `up(·)`, that step is sound precisely when
  `up(x) ≥ x` for x ≥ 0 — which is the contract I prove below.
- **Corollary C12** uses `_GUARD` only through Lemma D and Lemma G; `inf_norm_upper`, `underflow_scan`,
  `_is_hermitian` and the refusals do not involve it.

So: **`_GUARD` reaches c12_labels through `fp.up`, and `fp.up` reaches the statements through Lemma G
(`gamma_dot_up`) and through any other mapped helper (`inf_norm_upper`) whose specification is an upper bound
rather than an exact value. It does not reach Lemmas C, L or the directed one-step operations of Lemma N.** This
is a narrower route than in C-07b, where `up` appears explicitly in the statement text.

**The contract `_GUARD` must satisfy.** Uniformly, for every route above: **for every binary64 x ≥ 0,
`up(x) ≥ x`**, and, at a site that must absorb k nearest roundings between the exact quantity and the computed x,
**`up(x) ≥ x·(1 + ku)/(1 − ku)**, i.e. the guard must exceed the accumulated relative error of the site.

*Hypotheses needed.* Round to nearest, ties to even; binary64; u = 2⁻⁵³ (`fp.U`); x finite and x ≥ 0 — the
docstring of `up` (line 233) says "non-negative computed quantity", so nonnegativity is a precondition the call
sites must meet and is not checked in the body; no trapping of overflow or of inexact.

*Proof of the contract.* `_GUARD = 1.0 + 8 * U` (line 35). With U = 2⁻⁵³ the exact real value is
1 + 8·2⁻⁵³ = 1 + 2⁻⁵⁰. This is a binary64 number: its significand is 1.000…01 with the one in bit position 50,
needing 51 bits of the 53 available, and the exponent is 0. So `_GUARD` is **exactly** 1 + 2⁻⁵⁰; the literal
`1.0 + 8 * U` involves one addition whose exact result is representable, hence exact by the model's clause
fl(z) = z for z ∈ F. No error in the constant itself.

Let x be a binary64 number with x ≥ 0 and r = fl(x·_GUARD), then `up(x) = r + 0.0 = r` (adding +0.0 to a
nonnegative finite binary64 number is exact and changes nothing; it normalises a −0.0 input to +0.0, and for
x = −0.0 the product is −0.0 and the result +0.0 ≥ −0.0 = x, so the contract holds there too).

Case x = 0: r = 0, `up(0) = 0 ≥ 0`. Contract holds (with zero headroom, which no site can need at x = 0 since the
exact quantity being bounded is then 0 as well — provided the site's exact quantity really is 0 when the computed
one is, which is a per-site matter).

Case x > 0 and the exact product normal: the standard model gives r = x(1 + 2⁻⁵⁰)(1 + δ), |δ| ≤ u = 2⁻⁵³, so

    r ≥ x(1 + 2⁻⁵⁰)(1 − 2⁻⁵³) = x(1 + 2⁻⁵⁰ − 2⁻⁵³ − 2⁻¹⁰³) = x(1 + 7·2⁻⁵³ − 2⁻¹⁰³) > x,

since 7·2⁻⁵³ > 2⁻¹⁰³. **`up(x) > x` strictly, with relative headroom at least 7u − u²/4.** A site that needs to
absorb k nearest roundings is covered whenever k·u/(1 − ku) ≤ 7u − u²/4, i.e. for every k ≤ 6 with room, and for
k = 7 marginally. Lemma G's γ computation (a division and a multiplication, by the shape of
γ_m = mu/(1 − mu), plus the complex factor 2 and the shift m → m + 4) involves a small fixed number of roundings,
well under 6. **The value is what the statements assume** for every such site.

Case x > 0 and the exact product subnormal (x < about 2⁻¹⁰²²): rounding to nearest in the subnormal range is to
the nearest multiple of 2⁻¹⁰⁷⁴. The exact product exceeds x by x·2⁻⁵⁰; this rounds back down to x whenever
x·2⁻⁵⁰ < 2⁻¹⁰⁷⁵, i.e. **whenever x < 2⁻¹⁰²⁵**. For such x, `up(x) = x` exactly: the contract `up(x) ≥ x` still
holds, but with **zero** headroom. This matters for c12_labels because the document's own hypothesis structure is
explicit about underflow: Corollary C12 requires "the no-underflow hypothesis INT-01 (no product of the formation
has a result in the subnormal range, where the relative bound of Lemma 5 (b) does not hold)", and
`fp.underflow_scan` flags nonzero entries below 2⁻⁹⁰⁰ as UNDERFLOW_RISK (INCONCLUSIVE). **The scan's threshold
2⁻⁹⁰⁰ is far above the 2⁻¹⁰²⁵ at which `up` loses all headroom**, so an input that would drive an argument of
`up` into that range would have to produce a *derived* quantity (a γ, a norm) below 2⁻¹⁰²⁵ from entries above
2⁻⁹⁰⁰. γ_m = mu/(1 − mu) with m ≥ 1 is at least about 2⁻⁵³, so Lemma G's route cannot reach the dangerous range.
`inf_norm_upper(S)` of a matrix with a nonzero entry above 2⁻⁹⁰⁰ is at least 2⁻⁹⁰⁰. **So for the routes by which
`_GUARD` reaches c12_labels, the subnormal case is unreachable under the document's own stated hypotheses**, and
the zero-headroom case is not a live gap here. This is a stronger conclusion than the corresponding one for
C-07b, and it rests on the UNDERFLOW_RISK scan being in force (i.e. on `underflow_check` not being disabled); the
statement says `underflow_check=False` "assume[s] the hypothesis", so with the switch off this protection is
assumed rather than checked, which is already the document's stated position.

Case of overflow: x > Ω/(1 + 2⁻⁵⁰) means x = Ω, and `up(Ω) = +∞ ≥ Ω`. Lemma D already provides for a non-finite
result: "t['bound'] is +∞ (when t['gamma_0'] ≤ 0 or the computed sum is not finite)", and the Corollary records a
non-finite bound as INCONCLUSIVE. So the overflow case is handled by the statement, not violated by it.

*What value the statements assume.* No statement of c12_labels names a numeric value for `_GUARD`; it names only
the specifications of Lemmas N, G and C, which are inequalities (G) or exactness claims (N, C). The value
1 + 2⁻⁵⁰ delivers `up(x) ≥ x` for every binary64 x ≥ 0 — including 0, −0.0, subnormals and Ω — and at least
7u − u²/4 relative headroom wherever the guarded product is normal. Both are what the statements use. **The value
is what the statements assume.**

*A remark on the mapping.* `_GUARD` is a private name (leading underscore). Naming it in section 3's list of
relied-upon functions and constants is the point of the D-62 change, and it is the right call: a private constant
that silently changed value would change the headroom of every `up`-based upper bound in Lemma G without any
public signature changing. Recording it makes that dependency reviewable. The same argument applies to its being
named in C-07b. I note that the mapping names `_GUARD` but **not** `fp.up` itself in c12_labels' list — `up` *is*
named — so the chain constant → consumer → statement is fully named in the document.

### Code

- `certify_ed/fp.py` line 35: `_GUARD = 1.0 + 8 * U    # relative guard applied to computed upper bounds` — the
  constant. `U = 2⁻⁵³`, so `8 * U` is exactly 2⁻⁵⁰ (a power-of-two scaling, exact), and `1.0 + 2⁻⁵⁰` is exactly
  representable in binary64 (51 significand bits), so the addition is exact. Value: exactly 1 + 2⁻⁵⁰.
- `certify_ed/fp.py` lines 232-234: `def up(x: float) -> float:` / docstring "Guarded upper bound for a
  non-negative computed quantity." / `return float(x) * _GUARD + 0.0` — the sole consumer. One nearest-rounded
  multiplication by 1 + 2⁻⁵⁰, then `+ 0.0`. Direction: the multiplier exceeds 1 by 2⁻⁵⁰ = 8u, which strictly
  exceeds the maximal relative loss u of the single nearest rounding, so the result cannot fall below x; the
  rounding is in the safe (upward) direction. The `+ 0.0` is exact for nonnegative finite results and maps −0.0
  to +0.0; it never lowers the value.
- `certify_ed/fp.py` lines 135-137 (`add_up`) and 154-156 (`mul_up`): shown for contrast — these are the Lemma-N
  one-step operations that Lemma D's mapping names, implemented with `np.nextafter(·, np.inf)`, i.e. one ulp
  upward, **not** with `_GUARD`. This confirms that the constant does not enter Lemma D's own arithmetic.
- `certify_ed/davis_kahan.py`: `symmetry_label_bound` (Lemma D) and `approximate_symmetry_label` (Corollary C12).
  **The body of this file was not supplied for this leg**, so the lines at which `gamma_dot_up` and
  `inf_norm_upper` are called, and the line (if any) at which either of those calls `up`, could not be shown.
  The changed part — the constant, its value and its sole consumer in `fp.py` — is fully mapped with line
  numbers.
- `certify_ed/fp.py`: `gamma_dot_up` and `inf_norm_upper` bodies were not supplied; the route from `_GUARD` to
  Lemma G is therefore established at the level of the contract (`up(x) ≥ x` suffices for any upper-bound helper
  that ends in `up`), not line by line.

### Findings

1. **No counterexample to `up(x) ≥ x`.** Over the whole binary64 range with x ≥ 0 — x = +0.0, x = −0.0 (result
   +0.0), x = 2⁻¹⁰⁷⁴, every subnormal, x = 2⁻¹⁰²², x = 1, x = 1 + 2⁻⁵², x = Ω (result +∞) — the guarded product
   never rounds below x, because the multiplier exceeds 1 by 2⁻⁵⁰ = 8u while one nearest rounding can lose at
   most a relative u, and in the subnormal range the product can at worst round back to x itself. **none.**
2. **Zero headroom for x < 2⁻¹⁰²⁵.** Exact counterexample to *headroom* (not to the contract): x = 2⁻¹⁰⁷⁴ gives
   exact product 2⁻¹⁰⁷⁴ + 2⁻¹¹²⁴, which rounds to nearest back to 2⁻¹⁰⁷⁴, so `up(2⁻¹⁰⁷⁴) = 2⁻¹⁰⁷⁴` with no
   widening. The same for every binary64 x in (0, 2⁻¹⁰²⁵). For c12_labels this is **unreachable** on the routes
   by which `_GUARD` enters the statements: γ values are ≥ about 2⁻⁵³ and `inf_norm_upper` of a matrix passing
   `underflow_scan` is ≥ 2⁻⁹⁰⁰, both far above 2⁻¹⁰²⁵. **Observation; no live gap under the document's stated
   hypotheses.**
3. **The delivered headroom is 7u − u²/4 in the worst case, not 8u.** Exact example: x = 1 + 2⁻⁵² gives exact
   product 1 + 5·2⁻⁵² + 2⁻¹⁰², which rounds to 1 + 5·2⁻⁵², so the delivered relative widening is
   8u/(1 + 2u) < 8u. The guaranteed floor is 7u − u²/4, which covers any site absorbing up to six nearest
   roundings. No site named in c12_labels' mapping needs more than a handful. **Remark on slack.**
4. **The route from `_GUARD` into the statements could not be shown line by line.** `gamma_dot_up` and
   `inf_norm_upper` bodies were not supplied; whether either ends in `up` is inferred from their specifications
   (upper bounds, hence free to use a guard) rather than read. This leg therefore establishes the constant's
   contract and that the contract is what any such helper needs, but **not** which helper actually consumes it in
   c12_labels. If in fact neither does, `_GUARD` would be named in section 3 without being reached by any
   statement — harmless, but the mapping would be over-broad rather than wrong. **Observation; the document is
   not invalidated either way, since naming a constant that is not reached weakens nothing.**
5. **No direction is got wrong.** `up` rounds upward; `add_up`/`mul_up` round upward by one ulp; `add_down`/
   `sub_down`/`mul_down` round downward; Lemma D's `gamma_0` is a lower bound (t['gamma_0'] ≤ γ₀) and appears in
   a denominator, where a lower bound makes the quotient larger, i.e. the outward direction for an upper bound on
   D. Consistent. **none.**

### Verdict

- `fp._GUARD` (value exactly 1 + 2⁻⁵⁰, line 35; sole consumer `fp.up`, lines 232-234): **AGREES** — the value is
  exactly representable, the definition is rounding-free, and `up(x) ≥ x` holds for every binary64 x ≥ 0
  including +0.0, −0.0, every subnormal and Ω (where the result is +∞), with at least 7u − u²/4 relative headroom
  wherever the guarded product is normal.
- Lemma N (the one-step directed operations), Lemma C, Lemma L: **AGREES** — implemented with `np.nextafter`
  (lines 137, 156) and exact conversions; they do not use `_GUARD`, so the change does not touch them.
- Lemma G (`gamma_dot_up`): **AGREES-WITH-REMARKS** — the contract `up(x) ≥ x` is exactly what a helper ending in
  `up` needs for Lemma G's inequality, and the shipped value supplies it with margin; the leg could not read
  `gamma_dot_up`'s body, so the route is established by contract rather than by line.
- Lemma D, Corollary C12: **AGREES-WITH-REMARKS** — unaffected by the change; Lemma D's own arithmetic uses the
  one-ulp directed operations, not `_GUARD`, and the Corollary reaches the constant only through Lemma G, whose
  contract holds. The subnormal zero-headroom case of `up` is unreachable on these routes under the document's
  own no-underflow hypothesis and the 2⁻⁹⁰⁰ scan.

**Verdict: AGREES — `fp._GUARD` has the value the statements assume (exactly 1 + 2⁻⁵⁰), its sole consumer `fp.up`
rounds in the safe direction for every binary64 argument x ≥ 0, and no statement of c12_labels is weakened; the
remarks concern the worst-case headroom (7u rather than 8u), the unreachable subnormal case, and the fact that
the helper bodies through which the constant reaches Lemma G were not supplied for this leg.**

## Further re-derivation of the merged changes: certify.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, for c12_labels.md, only the twelve changed module-level items of `certify_ed/certify.py`
between 1e0fff0 and 3cd2d34, and every statement or step of the document that uses them. The document's mapping
names `certify.py` (". . . called by `labels_hook` with the commutator bound of `commutator_bound` (plus the
model-shift term when σ > 0), from the S4 loop of `certify.py` with J = [a − ε, b + ε] (`J_c`, exact ends as
Fractions …) and `underflow_check=opts.underflow_check`"), so every function and constant in it counts as
mapped.

### Items the document uses

Lemma L and Lemma D are statements about `fp.lower_float` and `symmetry_label_bound`; neither names a changed
item. Corollary C12 is where `certify.py` enters: "`certify` passes J = [a − ε, b + ε] (the claimed values of
the cluster widened by the bound of Theorem 4, which contains the cluster eigenvalues) with exact ends
(Fractions) and the sep measured from that interval", and "from `labels_hook` it comes from
`commutator_bound`, … plus the term 2σ‖S‖₂ when S1 adds a model shift σ > 0, Corollary C12′ there, since round
15b". Of the twelve changed items, Corollary C12 uses:

* `_certify` — the S4 loop that forms `J_c` and calls `labels_hook`, now with the new arguments `s4_ref` and
  `model_shift=eps_s3`.
* `_builder_shift` — the σ of the model-shift term 2σ‖S‖₂, through `eps_s3`.
* `check_model_fidelity` / `_check_model_fidelity` — which decide whether S1 records a shift and whether it is
  finite.

The remaining items — `Claim.__post_init__`, `_NORMAL_MIN`, `_NOT_HERMITIAN_ACTION`,
`_builder_underflow_terms`, `_declared_drop`, `_declared_model_crosses`, `_pair_record`, `_spec_not_hermitian`
— are used by no statement and no step, with the qualification that `_NORMAL_MIN` and
`_builder_underflow_terms` enter σ's value and that `_declared_model_crosses` sits in the same S4 loop but on
the *exact*-symmetry path, which Corollary C12 does not concern (C-12 is about approximately conserved
operators).

## Proofs

**Lemma D is untouched.** Lemma D's hypotheses are on s, η, S, S_r, c, J_L, J_U, sep, g, n, w_S and the complex
flag; its conclusion is about `symmetry_label_bound`'s returned dict. `symmetry_label_bound` lives in
`davis_kahan.py` and is not among the twelve changed items. The constants of

    D := (2s + 2s²+ η)S + γ S_r(1 + η)g(1 + 4u) + 10g²u S_r(1 + η) + (c + S w/2)/γ₀

are therefore unchanged, as are the refusal conditions (`t['valid']` False and bound +inf for a failed
conversion, a negative s, η, S, S_r or c, an η outside [0, 1), or J_L above J_U). Lemma L is about
`fp.lower_float`, also untouched.

**Corollary C12's argument c, with the new `model_shift=eps_s3`.** Corollary C12's hypothesis is "‖[A, S]‖₂ ≤
c", with A the operator the S4 statements concern, and the mapping says c comes from `commutator_bound` "plus
the term 2σ‖S‖₂ when S1 adds a model shift σ > 0". At 1e0fff0 `certify.py`'s S4 loop called

    labels_hook(ec, X, opts.approximate_symmetries, ref, J_c, underflow_check=opts.underflow_check)

with `ref = Href if Href is not None else (op if is_matrix(op) else None)` and **no** `model_shift` argument.
At 3cd2d34 it calls

    labels_hook(ec, X, opts.approximate_symmetries, s4_ref, J_c, underflow_check=opts.underflow_check,
                model_shift=eps_s3)

So the model-shift term that the document's Corollary C12 names ("since round 15b") is supplied by the caller
at 3cd2d34; at 1e0fff0 the argument was absent, so `labels_hook` would have used its default. The document's
mapping sentence describes the 3cd2d34 behaviour. This leg checks the direction and the constant.

*Why 2σ‖S‖₂ is the right term.* Let A = H_spec (the declared model) and H_ref the matrix on which
`commutator_bound` measures. With E := H_spec − H_ref and ‖E‖₂ ≤ σ,

    ‖[H_spec, S]‖₂ = ‖[H_ref + E, S]‖₂ ≤ ‖[H_ref, S]‖₂ + ‖[E, S]‖₂
                   ≤ ‖[H_ref, S]‖₂ + ‖ES‖₂ + ‖SE‖₂ ≤ ‖[H_ref, S]‖₂ + 2‖E‖₂‖S‖₂
                   ≤ c_measured + 2σ‖S‖₂,

using submultiplicativity of the spectral norm. Hypotheses used: S Hermitian is not needed for this step, only
‖·‖₂ submultiplicative; σ ≥ ‖H_spec − H_ref‖₂; c_measured ≥ ‖[H_ref, S]‖₂ (the content of `commutator_bound`,
cited through `labels_underflow.md`'s Lemma K). The constant 2 is attained in the limit (take E and S with
ES = −SE and ‖ES‖₂ = ‖E‖₂‖S‖₂, e.g. E = σ·X, S = ‖S‖₂·Z the Pauli matrices: [E, S] = σ‖S‖₂[X, Z] =
−2iσ‖S‖₂Y, whose spectral norm is 2σ‖S‖₂), so the term cannot be lowered by this route. Feeding
c = c_measured + 2σ‖S‖₂ into Lemma D widens the summand (c + S w/2)/γ₀ and hence t['bound'], the safe
direction.

*The clusters the statement concerns.* The new comment says "when `declared`, the clusters are those of the
declared model, within eps_s3 of the Hermitian part of s4_ref". Corollary C12 requires "J contains the g
cluster eigenvalues" and "sep is the distance from J itself to the rest of the spectrum", both for the operator
A the statement concerns. `certify` passes J = [a − ε, b + ε] with ε the Theorem 4 bound; when S1 adds a model
shift, the exported radii and the ε used already include it (`eps_shift`/`eps_s3`), so J contains the cluster
eigenvalues of the *declared* model. This leg checks only that the shift entering ε and the shift entering c
are the same quantity, which they are: both are `eps_s3`. Consistent.

*A model shift that is not a non-negative number.* The comment adds "a model shift that is not a non-negative
number is taken there as +inf". Then c = +inf, Lemma D's hypothesis "c is not negative" holds (+inf is not
negative), and the computed sum is not finite, so Lemma D gives t['bound'] = +inf and
`approximate_symmetry_label` records the bound as not finite, hence INCONCLUSIVE ("records an invalid argument,
t['gamma_0'] ≤ 0 or a bound that is not finite as INCONCLUSIVE with its reason"). Conservative. Note that a nan
model shift would, if passed through unchanged, make c nan, and Lemma D tests "c is negative … tested on the
exact value", which a nan fails in the direction of *not* refusing; the comment's "taken there as +inf" closes
that, and `_certify`'s own `if not math.isfinite(eps_shift): eps_shift = math.inf` normalises a nan to +inf
before the S4 loop on the audit path. On the non-audit path `eps_shift = model_shift`, which is +inf (not nan)
after the wrapper's conversion, since the wrapper writes `math.inf` into the evidence and `_certify` reads
`float(...)` of it. So `eps_s3` reaching `labels_hook` is never nan. Recorded.

**The matrix `labels_hook` measures on: `ref` → `s4_ref`.** Corollary C12's A is "the operator the statement
refers to". At 1e0fff0 the argument was `Href if Href is not None else (op if is_matrix(op) else None)`, i.e.
the spec build whenever one existed. At 3cd2d34,

    declared = spec is not None and s1_status == "CERTIFIED" and audit is None
    s4_ref = (Href if Href is not None else (op if is_matrix(op) else None)) if (declared or claim.operator is None) \
             else (op if is_matrix(op) else None)

When `declared`, S1 certified the producer's operator against the spec outside a sector, so the S4 statements
concern the declared model, within `eps_s3` of the build; measuring on `Href` and adding 2·eps_s3·‖S‖₂ is
exactly Corollary C12′'s route. When there is no producer operator, the build is the operator used; `Href` is
again right. Otherwise (a producer operator that S1 did not certify against the spec, or a sector audit) the S4
statements concern the producer's matrix, and `s4_ref = op` measures on it — which the old code did not do
whenever a reference had been built. So the new dispatch brings the matrix of Corollary C12's hypothesis into
agreement with the A of the S4 statements. The direction: measuring on the wrong matrix is not conservative in
either direction (the commutator could be larger or smaller on the other matrix), so this is a correction, not
a widening.

**`J_c` and the sep.** The S4 loop's construction of `J_c` (exact Fraction ends a − ε, b + ε) and of the sep
measured from that interval is unchanged by the diff: the comment above the `labels_hook` call is extended but
the `J_c` computation is not in the diff. Corollary C12's sentence about J and sep therefore stands as written.

**σ from the changed `_builder_shift`.** The σ in 2σ‖S‖₂ is `eps_s3`, which `_certify` derives from
`model_shift` (and the audit's lift bound). The changed `_builder_shift` supplies `model_shift` with:
the exact all-zero return 0.0; the bit-identical first branch plus a nan→+inf map; the upward second branch
(`div_up(nu, 1−nu)` ≥ γ_W, `div_up(g_up, sub_down(1, g_up))` ≥ γ_W/(1−γ_W),
`nextafter(√(add_up(row, X)), inf)` ≥ √(row+X), `mul_up`, `add_up`, nan→+inf); and the guard tested with
`mul_down` slack, which is harder to pass. So σ ≥ ‖H_spec − H_ref‖₂ in every branch, which is what the
inequality above needs.

**Corollary C12's other hypotheses.** "S (the matrix) is Hermitian" is checked by
`approximate_symmetry_label` ("checks that S equals S^H exactly"); "every nonzero entry of S has components 0
or at least 2⁻⁹⁰⁰ in modulus" by `fp.underflow_scan` of S; "M̂ is finite" by the finiteness check. None of these
is among the twelve changed items, and the `underflow_check=opts.underflow_check` argument is passed as before.
The eigensolver allowance 10g²u(1 + η)S_r remains an assumption, as the document says.

**The exact-symmetry path (`_declared_model_crosses`) is not Corollary C12's.** The new `crosses` /
`exact_cache` / `_declared_model_crosses` block sits on the `certify_quantum_numbers` path (exact conserved
quantities), above the `if opts.approximate_symmetries:` block that calls `labels_hook`. Corollary C12 is about
approximately conserved operators and the recorded hypothesis ‖[A, S]‖₂ ≤ c; it does not use the exact path.
So `_declared_model_crosses` and the `commutation_note` field are used by no statement of c12_labels.md.

## Findings

**F1 (the model-shift term is now supplied by the caller).** At 1e0fff0 the S4 loop called `labels_hook`
without a `model_shift` argument; at 3cd2d34 it passes `model_shift=eps_s3`. The document's Corollary C12
describes the term 2σ‖S‖₂ as present "since round 15b", so the mapping sentence matches 3cd2d34 and not
1e0fff0. The term is in the safe direction (it widens c, hence Lemma D's (c + S w/2)/γ₀ and t['bound']) and its
constant 2 is tight for ‖[E, S]‖₂ ≤ 2‖E‖₂‖S‖₂ (attained by E = σX, S = ‖S‖₂Z, giving ‖[E,S]‖₂ = 2σ‖S‖₂).
Counterexample: none.

**F2 (the matrix of the commutator hypothesis now matches the A of the statement).** At 1e0fff0,
`ref = Href if Href is not None else …` measured the commutator on the spec build even when S1 had not
certified the producer's operator against the spec, while the S4 bounds concerned the producer's operator.
Corollary C12's hypothesis "‖[A, S]‖₂ ≤ c" with A the certified operator was then recorded against a different
matrix.
Exact instance of the old behaviour: a two-site spin-1/2 claim whose producer operator `op` differs from the
spec build in a single entry by more than `product_tolerance`, so S1 is FAILED and S2–S4 run on `op`. At
1e0fff0, `ref = Href` and `commutator_bound` measured ‖[Href, S]‖; at 3cd2d34 `declared` is False (S1 not
CERTIFIED) and `claim.operator` is not None, so `s4_ref = op` and the commutator is measured on `op`, the A of
the statement. Taking S = diag(1, 1, −1, −1) (a two-site S^z-like diagonal) and the differing entry off the
S-blocks, ‖[Href, S]‖ and ‖[op, S]‖ differ by the size of that entry, so the recorded hypothesis differed from
the one Corollary C12 needs.

**F3 (a non-finite σ makes t['bound'] = +inf and the record INCONCLUSIVE).** With `eps_s3` = +inf (the wrapper
plus `_certify`'s new branch), `labels_hook` forms c = +inf and Lemma D gives a bound that is not finite, which
`approximate_symmetry_label` records as INCONCLUSIVE. This is exactly Lemma D's stated behaviour for a
non-finite computed sum and is conservative. A nan never reaches `labels_hook` (the wrapper writes +inf into
the evidence and `_certify` normalises a non-finite `eps_shift` to +inf).
Counterexample: none.

**F4 (`_declared_model_crosses` is on the exact path, not C-12's).** The new block affects
`certify_quantum_numbers` (exact conserved quantities) and records a `commutation_note`; Corollary C12 and
Lemma D concern `symmetry_label_bound` and `approximate_symmetry_label`, which it does not touch.
Counterexample: none.

**F5 (Lemma D and Lemma L are untouched).** `symmetry_label_bound` and `fp.lower_float` are not among the
twelve changed items; every constant of Lemma D's D and every refusal condition is unchanged.
Counterexample: none.

**F6 (eight changed items used by no statement and no step).** `Claim.__post_init__`, `_NORMAL_MIN`,
`_NOT_HERMITIAN_ACTION`, `_builder_underflow_terms`, `_declared_drop`, `_declared_model_crosses`,
`_pair_record`, `_spec_not_hermitian` appear in no statement of c12_labels.md and in no step of its proof;
`_NORMAL_MIN` and `_builder_underflow_terms` enter only σ's value.
Counterexample: none.

## Verdict

* `_certify` (the S4 loop: `J_c`, `s4_ref`, `labels_hook(model_shift=eps_s3)`): **AGREES-WITH-REMARKS** — the
  model-shift term 2σ‖S‖₂ that Corollary C12 names is now supplied by the caller (F1) with the tight constant
  2, and the matrix on which the commutator is measured is brought into agreement with the A of the S4
  statements (F2); `J_c` and the sep are unchanged.
* `_builder_shift` (σ of the model-shift term): **AGREES** — upper bound on ‖H_spec − H_ref‖₂ in every branch,
  every rounding upward, guard with downward-rounded slack, exact all-zero return, nan mapped to +inf.
* `check_model_fidelity`, `_check_model_fidelity`: **AGREES** — they only make a non-finite shift INCONCLUSIVE
  and +inf, which Lemma D handles as a non-finite bound (F3).
* `Claim.__post_init__`, `_NORMAL_MIN`, `_NOT_HERMITIAN_ACTION`, `_builder_underflow_terms`, `_declared_drop`,
  `_declared_model_crosses`, `_pair_record`, `_spec_not_hermitian`: **AGREES** — used by no statement and no
  step of c12_labels.md.

**Verdict: AGREES-WITH-REMARKS — Lemma L and Lemma D are untouched and keep every constant; Corollary C12's
commutator hypothesis is now measured on the matrix the S4 statements concern and widened by the tight
2σ‖S‖₂, both in the safe direction.**

## Further re-derivation of the merged changes: the label code (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the changed passages of Corollary C12 in section 1, of the quoted passage of section 2, of the
"What is not claimed" paragraph, of the Corollary C12 row of section 3 and of the test paragraph, together with the
changed code they map to, namely `davis_kahan.approximate_symmetry_label`, `davis_kahan.commutator_bound`,
`davis_kahan.labels_hook`, `davis_kahan._infinite_commutator_reason` and the label-decision helpers of
`eigenspace.py`, read against the cited statement of `docs/proofs/labels_underflow.md` (Lemmas X, A, I, K, F,
Corollaries S4′ and C12′, Assumption C), taken as given. Lemmas L and D of section 1 are untouched by the diff.

### Proofs

**The hypothesis exchange in Corollary C12.** The old text required "the formation of M̂ meets the no-underflow
hypothesis INT-01 (no product of the formation has a result in the subnormal range, where the relative bound of
Lemma 5 (b) does not hold)". The new text requires "every nonzero entry of S has components 0 or at least 2⁻⁹⁰⁰ in
modulus and M̂ is finite (Lemma F and Corollary C12′ of `docs/proofs/labels_underflow.md`, which replace the
no-underflow hypothesis INT-01 of the formation of M̂ stated here until 2026-12-03; Assumption C there for complex
data)".

Checked against the cited Corollary C12′: it says exactly that, in Corollary C12, "the hypothesis on the formation
of M̂ is replaced by that of Lemma F on S, checked by the scan of S alone and the finiteness of M̂ (with Assumption
C for complex data)". The document's new wording is a faithful restatement. What Lemma D needs of the formation is
the term γ S_r(1 + η)g(1 + 4u); Lemma F delivers ‖M̂ − X^H S X‖₂ ≤ γ S_r (1 + η) g with γ = γ_{w_S+n+4} (real) or
2γ_{w_S+n+8} (complex), which is Lemma D's γ for w_S + n + 4 under Lemma G, and the cited Lemma F says it "is at
most that of Lemma D of `c12_labels.md` (which carries a further factor 1 + 4u)". So Lemma D's rounding term
dominates Lemma F's bound with a factor 1 + 4u of slack. The exchange is licensed and the constants match with
slack in the safe direction.

One point the new wording carries over from the cited corollary and that this leg flags: Assumption C is now a
named hypothesis of Corollary C12 for complex data, where before it was unstated. The cited Corollary S4′ makes the
same remark for S4 ("For complex data Assumption C is added, as it is (unstated until now) under Lemma E"). This is
a hypothesis *added* to the corollary, not removed: the corollary as it stood was incomplete for complex data, and
the change repairs that. Nothing in the code tests it; Assumption C's own wording says the library does not check
which evaluation the BLAS uses.

**The dropped sentence "No hypothesis s < 1 is needed".** The old Corollary C12 contained it; the new text does
not. The justification of part (b) of Proposition 2 for s ≥ 1 survives in section 2 (the quoted passage keeps
"Part (b) of Proposition 2 is proved in E-07 for s < 1 (Lemma 3 there); for s ≥ 1 it holds because |m̂_i − m_i| ≤
‖X^H S X‖₂ + ‖Q^H S Q‖₂ ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂"). So the fact is still established; only its
advertisement in the statement is gone. This leg re-derives the step to confirm nothing is lost: for s ≥ 1,
2s + 2s² ≥ 4 > 2, and ‖X^H S X‖₂ ≤ ‖X‖₂²‖S‖₂ ≤ (1 + η)‖S‖₂ while ‖Q^H S Q‖₂ ≤ ‖S‖₂ (Q orthonormal), so
|m̂_i − m_i| ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂ by Weyl's inequality applied to the two Hermitian compressions. The
chain needs ‖X‖₂² ≤ 1 + η, which follows from η ≥ ‖X^H X − I‖₂. Valid; the removal is a wording change only.

**The restriction of the scan to S and the finiteness of M̂, in the code.** In `approximate_symmetry_label` at
3cd2d34:

- `uf = underflow_scan([(name, S)]) if underflow_check and not (refused or gr) else []`. The cluster vectors are
  removed. Corollary C12′ licenses exactly this.
- `with np.errstate(over="ignore", invalid="ignore"): M = Xg.conj().T @ (S @ Xg); M = (M + M.conj().T) / 2`, then
  `finite_M = bool(np.all(np.isfinite(M)))`, and `est = np.sort(np.linalg.eigvalsh(M)) if finite_M else
  np.full(g, np.nan)`, with `"estimates": est.tolist() if finite_M else None`. Lemma F's hypothesis "let M̂ be
  finite" is tested on the symmetrised M̂, which is the matrix the lemma names ("M̂ = fl((Z + Z^H)/2) entrywise").
  The eigensolver is not called on a non-finite M̂. Match.
- The branch `elif not finite_M: rec.update(status="INCONCLUSIVE", reason="the computed X^H S X is not finite (an
  operation overflowed)")` sits after `gr` and `uf` and before every branch that can produce a label. Match with
  "the finiteness of M̂ (INCONCLUSIVE otherwise)".
- New: `gr = [] if refused else guard_range_findings(n=n, where="approximate_symmetry_label")` with the branch
  `elif gr: INCONCLUSIVE, reason_code="FP_GUARD_RANGE"`. Lemma F's n ≤ 2²⁶. The changed Corollary C12 text does not
  mention this check (Corollary S4′ mentions it for the S4 path); the code has it on both paths. An unmentioned
  extra refusal can only move a record from CERTIFIED to INCONCLUSIVE, never the reverse. Remark, not a defect.
- New: `elif not math.isfinite(c_up): rec.update(status="INCONCLUSIVE", reason=_infinite_commutator_reason(
  c_record))`, with `rec["reason_code"] = "FP_GUARD_RANGE"` when the commutator record carries `guard_range`. With
  c = +∞ the symmetry term (c + S w/2)/γ₀ of Lemma D is +∞, so t['bound'] = +∞ and the existing
  "bound is not finite" handling would have given INCONCLUSIVE in any case; the new branch changes the reason
  text and fires earlier. No status can change from INCONCLUSIVE to CERTIFIED. Safe.

**The exact decision replacing the binary64 snap (Lemma X), in the code.** The old block:

```
av = ... np.sort(np.asarray(allowed_values, dtype=float))
idx = np.argmin(np.abs(est[:, None] - av[None, :]), axis=1); snapped = av[idx]
half_gap = np.min(np.diff(av)) / 2 if av.size > 1 else np.inf
ok = D < half_gap and bool(np.all(np.abs(snapped - est) <= D))
elif lattice: snapped = np.round(est / lattice) * lattice; ok = D < lattice / 2 and ...
```

The new block:

```
dec = None if allowed_values is None and not lattice else _label_decision(est, D, lattice=lattice,
                                                                          allowed_values=allowed_values)
if dec is not None and dec["ok"]: _record_labels(rec, dec); rec["status"] = "CERTIFIED"; ...
elif dec is not None: rec["status"] = "INCONCLUSIVE"; rec["statement"] = dec["reason"]
else: rec["status"] = "CERTIFIED-INTERVALS"
```

Checked against Lemma X, which this leg does not re-derive but checks the use of. The conditions Lemma X decides
are "B < h and |ℓ_i − e_i| ≤ B for every i", in exact rational arithmetic, with h = L/2 or half the least gap of
the sorted V; the old code decided `D < half_gap` and `|snapped − est| ≤ D` in binary64, with `av` converted by
`dtype=float` (so a Fraction allowed value was rounded) and with `np.round(est/lattice)*lattice` computed in
binary64. The new call passes `lattice` and `allowed_values` through to `_label_decision` unconverted, so
`_exact_real` reads them as the exact numbers they are. The decision is strictly the one Lemma X specifies. The
guard `None if allowed_values is None and not lattice` reproduces Lemma X's caller rule ("the callers decide with
the values when `allowed_values` is given (also when a lattice is given too) and with the lattice when `lattice` is
a true value (a lattice 0 means no lattice)") — and `_label_decision` itself prefers `allowed_values` when both are
given, so the combined behaviour is as Lemma X states.

The statement string on success is `f"... the eigenvalues of S closest to the computed labels are {dec['values']}
(each computed label within {D:.3e} of an eigenvalue of S, below half the spacing)"`. `dec['values']` are the
binary64 roundings of the exact labels; when a label is not a binary64 number the exact list is in
`certified_values_exact` via `_record_labels`. So the statement text may display a rounded label while the record
carries the exact one. That is a display matter; the decision used the exact value. Remark.

On failure, `rec["statement"] = dec["reason"]`, which names which of the two conditions failed. The old text was
always "deviation bound {D} not below half the spacing of the declared values", which was wrong whenever the
failure was the distance condition rather than the spacing condition. The change repairs a misleading message.

**The soundness chain for a CERTIFIED C-12 record.** Lemma D gives t['bound'] ≥ D (the exact expression);
Corollary C12 (with the exchanged hypothesis) gives that every sorted eigenvalue of M̂ has an eigenvalue of S within
t['bound']; Lemma X's Consequence then gives that, if the decision holds and the nearby eigenvalues of S lie on the
declared lattice or in the declared values, those eigenvalues are the computed labels ℓ_i. The hypothesis "the
eigenvalues of S near the computed labels lie on the declared lattice or in the declared values" is named by
Corollary C12′ among "the remaining hypotheses" and is untestable in the code. The chain closes.

**The commutator bound as a hypothesis (the changed last sentences of Corollary C12).** The old text: "that c bounds
the commutator (it comes from `commutator_bound`, Lemma 5 (a) of E-07, which is not changed here)". The new text:
"that a commutator bound given by the caller bounds the commutator (from `labels_hook` it comes from
`commutator_bound`, which Lemma K of `docs/proofs/labels_underflow.md` bounds in any range since 2026-12-03, plus
the term 2σ‖S‖₂ when S1 adds a model shift σ > 0, Corollary C12′ there, since round 15b)".

Two things changed. First, the hypothesis is now correctly scoped to a bound *given by the caller*: through
`labels_hook` the bound comes from `commutator_bound` and is established by Lemma K, so on that path it is not a
hypothesis at all (given Lemma K and the identity of the matrix). A caller invoking `approximate_symmetry_label`
directly with its own c keeps the hypothesis; the function checks only that c is a non-negative real number (the
`ok_c` refusal). The new wording is the accurate one. Second, the model-shift term is named. Checking the code of
`labels_hook` against Corollary C12′: it computes `s_up = max(float(inf_norm_upper(Sm)),
float(inf_norm_upper(Sm.conj().T.tocsr())))`, `term = 0.0 if s_up == 0 else float(mul_up(2.0 * sigma, s_up))`,
`c = float(add_up(c, term))`, which is Corollary C12′'s c′ = c ⊕↑ (2σ ⊗↑ s̄), s̄ = max(`inf_norm_upper`(S),
`inf_norm_upper`(S^H)). The mathematical step is ‖[H, S]‖₂ ≤ ‖[A, S]‖₂ + ‖[H − A, S]‖₂ ≤ c + 2‖H − A‖₂‖S‖₂ ≤
c + 2σ‖S‖₂, and ‖S‖₂ ≤ √(‖S‖₁‖S‖_∞) ≤ max(‖S‖₁, ‖S‖_∞) ≤ s̄ by Lemma I applied to S and to S^H. Each operation is
one step up (Lemma N for `mul_up`, `add_up`; `2.0 * sigma` exact unless it overflows to +∞, which is upward). σ is
`upper_float(model_shift, nonnegative=True)[0]`, +∞ when the argument is not a non-negative real number, as
Corollary C12′ requires. The guard `term = 0.0 if s_up == 0` avoids nan from ∞·0 and is sound since the exact term
is then 0. With σ = 0 the branch is skipped and c is passed unchanged, as the corollary says.

Also changed in `labels_hook`: `cb = commutator_bound(hermitian_part(H_ref), Sm)` rather than
`commutator_bound(H_ref, Sm)`. Corollary C12′ requires c to bound ‖[A, S]‖₂ for A = `construct.hermitian_part`
(H_ref), and this is now what is computed. Before the change, a non-exactly-Hermitian H_ref gave c = +∞ from
`commutator_bound`'s Hermiticity refusal and hence INCONCLUSIVE; the change makes the finite case reachable, and
its soundness rests on the cited claim that A is the matrix `certify` certifies.

**The changed "What is not claimed" paragraph.** Old: the comparison with half the spacing "uses binary64
differences and np.round ... exact for the lattices 1/2 and 1 and the values the library passes, not for a general
lattice", and "The commutator bound c of `commutator_bound` keeps its accounting ... in the subnormal range a
product |H||S| can lose its relative accuracy, and this document does not change or re-derive it". New: both are
described in the past tense ("Until 2026-12-03 ...") and both are said to be "now in `docs/proofs/
labels_underflow.md` (the exact decision, Lemma X; the commutator bound in any range, Lemma K), which this document
does not re-derive". Checked: the two limitations the old paragraph disclaimed are the two that Lemmas X and K
remove, and the code at 3cd2d34 realises both (the exact decision through `_label_decision`, the any-range
commutator bound through the rewritten `commutator_bound`). The paragraph is accurate at 3cd2d34. The disclaimer
"which this document does not re-derive" correctly keeps the two results as cited, not proved here.

**The changed section 3 row and the changed test paragraph.** The Corollary C12 row now reads "`fp.underflow_scan`
of S (`underflow_check`; the cluster vectors are not scanned since 2026-12-03, Lemma F of `labels_underflow.md`)"
and "called by `labels_hook` with the commutator bound of `commutator_bound` (plus the model-shift term when σ >
0)". Both match the code. The row does not mention the new guard-range branch, the finiteness test on M̂, the
infinite-c branch, or the exact decision through `_label_decision` — four behaviours of
`approximate_symmetry_label` at 3cd2d34 that the mapping row does not name. The changed Corollary C12 text names
the finiteness of M̂; the exact decision is named only in the other two documents and in the code docstring. This is
an incompleteness of the mapping. The test paragraph's change ("since 2026-12-03, a subnormal entry of a cluster
vector in both functions, which the rounding term covers (Lemma F ...: CERTIFIED with no underflow finding)")
records the behavioural change the scan restriction produces, and is consistent with the code: with the vectors no
longer scanned, a subnormal vector entry no longer raises UNDERFLOW_RISK, and Lemma F covers it.

### Findings

**F1 — the changed Corollary C12 does not name the n ≤ 2²⁶ guard that the code now applies on this path.** Lemma F
requires w_S ≤ n ≤ 2²⁶ and the code tests it (`guard_range_findings(n=n, where="approximate_symmetry_label")`),
with reason code FP_GUARD_RANGE. Corollary S4′ names the test for the S4 path; the C12 text does not.
Exact instance: n = 2²⁶ + 1 = 67108865, S the zero sparse matrix of that size, any cluster. The record is
INCONCLUSIVE with reason_code FP_GUARD_RANGE, which the changed Corollary C12 does not describe. The refusal is the
conservative direction, so no bound is affected.

**F2 — the changed section 3 row omits four behaviours of the mapped function.** The row names `_is_hermitian`,
`_entry_bound_below`, the refusals, the scan of S, `S_round`, the complex flag and the record fields, but not the
guard-range branch, the finiteness test on M̂, the infinite-c branch (`_infinite_commutator_reason`) or
`_label_decision`. Exact instance of a behaviour not covered by the row: S = [[Ω, 0], [0, −Ω]] with X a 2 × 1
cluster vector of [1, 1]/√2 scaled so that the product overflows — concretely S = [[1.7976931348623157e308, 0],
[0, −1.7976931348623157e308]], X = [[1.0], [1.0]] (not normalised, η large but the function does not reject it):
S @ X = [Ω, −Ω], X^H (S X) = Ω − Ω = 0, finite. To force a non-finite M̂, take X = [[2.0], [0.0]]: S @ X = [2Ω, 0]
→ +∞, M̂ = [[+∞]], `finite_M` False, record INCONCLUSIVE with "the computed X^H S X is not finite (an operation
overflowed)". That status and reason are produced by a branch the mapping row does not name.

**F3 — the dropped sentence "No hypothesis s < 1 is needed" is still established in section 2 but no longer
advertised in the statement.** A reader of section 1 alone may now wonder whether s ≥ 1 is admissible. It is: the
section-2 passage (quoted in the diff) retains the argument, and this leg re-derived it above. Exact instance:
s = 2, η = 0.5, S = 1, c = 0, J of width 0, sep = 1, g = n = w_S = 1, real. Then D = (2·2 + 2·4 + 0.5)·1 + ... =
12.5 + the rounding and symmetry terms, and part (b)'s |m̂ − m| ≤ (2 + η)‖S‖₂ = 2.5 ≤ 12.5 holds with room. No
violation. Counterexample: none.

**F4 — the "statement" field on a CERTIFIED record displays the binary64 roundings of the labels.** `dec['values']`
is a list of floats; when a label is not a binary64 number the exact value is in `certified_values_exact` but the
statement string shows the rounding. Exact instance: lattice = Fraction(1, 3), est = [0.5], D small enough that
|2/3 − fl(0.5)| = 1/6 ≤ D and D < 1/6 — these conflict (the decision needs both D ≥ 1/6 and D < (1/3)/2 = 1/6,
impossible), so take est = [0.6666666666666666] (= fl(2/3)) and D = 1e-16: round(x/L) = round(3x) = 2, label = 2/3,
|2/3 − fl(2/3)| = |2/3 − 6004799503160661/9007199254740992| = 1/27021597764222976 ≈ 3.70e-17 ≤ 1e-16 = D, and
D = 1e-16 < 1/6, so ok. Then `certified_values = [0.6666666666666666]`, `certified_values_exact = ['2/3']`, and the
statement string names `[0.6666666666666666]`. Both are recorded; only the prose shows the rounding.
Counterexample: none.

**F5 — Assumption C is now a hypothesis of Corollary C12 for complex data, unenforced.** The code sets the complex
flag `k` from X and S and chooses the complex γ constant, but nothing tests which evaluation order the BLAS uses.
Assumption C's own wording gives a case where it fails: "It fails when each component is evaluated as one chain of
2k real products and sums (c_k = √2γ_{2k}, above the 2γ_{k+4} of `gamma_dot` for k ≥ 10)". Exact instance of the
regime where the failure would bite: complex data with an inner product of k = 10 terms, i.e. w_S + n ≥ 10 with a
BLAS that chains. The library cannot detect it; the hypothesis is recorded as assumed. Counterexample inside the
hypotheses: none (a BLAS violating Assumption C is outside them).

**F6 — a caller-supplied commutator bound is checked only for non-negativity and real-ness.** The new wording makes
this explicit ("that a commutator bound given by the caller bounds the commutator"). Exact instance: call
`approximate_symmetry_label(ec, X, S, name, c=0.0, J, lattice=1.0)` with S = [[0, 1], [1, 0]] and A a matrix that
does not commute with S, so ‖[A, S]‖₂ > 0. The function accepts c = 0.0 (non-negative, real) and produces a record
whose bound omits the true commutator contribution; the record states the hypothesis ‖[H, S]‖ ≤ 0.0, which is
false for this A. This is a use outside the hypothesis, reported as an observation: the statement is conditional on
the recorded hypothesis, and the record names it. Counterexample to the statement: none.

**F7 — the infinite-c branch cannot change a status, only a reason.** With c = +∞, Lemma D's symmetry term is
(c + S w/2)/γ₀ = +∞ (for γ₀ > 0 finite), so t['bound'] = +∞ and the record would be INCONCLUSIVE at the existing
"bound is not finite" path. Exact instance: c = math.inf, s = η = 0, S = 1, J = [0, 0], sep = 1, g = n = w_S = 1.
Old code: t['bound'] = +∞, status INCONCLUSIVE, reason naming the non-finite bound. New code: the `elif not
math.isfinite(c_up)` branch fires first with the reason from `_infinite_commutator_reason`. Same status, different
reason. Counterexample: none.

**F8 — `_infinite_commutator_reason`'s model-shift branch.** It reads `c_record["model_shift"]["term"]` and
`c_record["bound"]`. Since `labels_hook` writes `model_shift` into `cb` *and* overwrites nothing else, `cb["bound"]`
is still `commutator_bound`'s value (finite when the commutator bound succeeded), while the c actually passed to
`approximate_symmetry_label` is c′ = `add_up(cb["bound"], term)`. The branch condition
`isinstance(c_record.get("model_shift"), dict) and math.isfinite(c_record.get("bound", math.inf))` is then True
exactly when `commutator_bound` succeeded but c′ is +∞, and it distinguishes "the model-shift term is +∞" from
"the sum overflows". Exact instance of the second: `cb["bound"]` = 1e308, σ = 1e308, s̄ = 1.0, so term =
`mul_up(2e308, 1.0)` — but 2.0*1e308 overflows to +∞ in binary64, so term = +∞ and the first message fires. To get
the second, take `cb["bound"]` = 1.7e308 and term = 1.7e308 (σ = 8.5e307, s̄ = 1.0, 2.0*σ = 1.7e308 exact, term =
`mul_up(1.7e308, 1.0)` = 1.7e308): `add_up(1.7e308, 1.7e308)` = +∞, `cb["bound"]` finite, term finite, so the
message is "the sum of the bound and the model-shift term overflows". Correct. Counterexample: none.

**F9 — the scan restriction changes a previously INCONCLUSIVE case to CERTIFIED.** This is the intended effect and
is what the changed test paragraph records. Exact instance: S = [[1, 0], [0, −1]] (components 1, far above 2⁻⁹⁰⁰),
a cluster vector X with an entry 2⁻¹⁰⁰⁰ (subnormal) and the rest ordinary, c = 0, a lattice of 1. Old code:
`underflow_scan([(name, S), ("eigenvectors", Xg)])` flags the vector entry, record INCONCLUSIVE with
UNDERFLOW_RISK. New code: only S is scanned, S passes, and the record is CERTIFIED (given the other conditions).
Lemma F covers it ("with no hypothesis on the magnitude of the entries of X"). The change is licensed by the cited
lemma. Counterexample: none.

**F10 — the scan is on components, the document's parenthetical on entries.** The changed Corollary C12 text says
"every nonzero entry of S has components 0 or at least 2⁻⁹⁰⁰ in modulus" in the hypothesis (correct, on
components) and then "(a nonzero entry below 2⁻⁹⁰⁰ makes the record INCONCLUSIVE ...)" in the description of the
check (loose, on entries). The code's reason text is the precise one. Exact instance: S = [[0, 2⁻⁹⁵⁰ + 2⁻⁸⁰⁰i],
[2⁻⁹⁵⁰ − 2⁻⁸⁰⁰i, 0]]. Every entry has modulus ≈ 2⁻⁸⁰⁰ > 2⁻⁹⁰⁰, so "a nonzero entry below 2⁻⁹⁰⁰" does not describe
it, yet the real part 2⁻⁹⁵⁰ is below 2⁻⁹⁰⁰, Lemma F's hypothesis fails, and the component scan flags it. The code
is correct and the parenthetical is loose. No bound affected.

### Verdict

- The hypothesis exchange in Corollary C12 (INT-01 → Lemma F's condition on S plus the finiteness of M̂, with
  Assumption C for complex data): **AGREES** — the cited Corollary C12′ makes exactly this replacement, Lemma F's
  bound γ S_r(1 + η)g is at most Lemma D's rounding term γ S_r(1 + η)g(1 + 4u), and the constants match through
  Lemma G at index w_S + n + 4.
- The removal of "No hypothesis s < 1 is needed" from the statement: **AGREES-WITH-REMARKS** — the fact survives in
  section 2 and is re-derived above; only its advertisement in section 1 is lost (F3).
- The rescoping of the commutator-bound hypothesis and the naming of the model-shift term: **AGREES** — on the
  `labels_hook` path the bound is established by Lemma K and the model-shift addition realises Corollary C12′'s
  c′ = c ⊕↑ (2σ ⊗↑ s̄) with s̄ ≥ ‖S‖₂ and every step upward; as a caller-supplied argument it remains a hypothesis,
  which the new wording states correctly (F6).
- The changed "What is not claimed" paragraph: **AGREES** — the two disclaimed limitations are exactly those that
  Lemmas X and K remove, and the code at 3cd2d34 realises both.
- The changed section 3 row and test paragraph: **AGREES-WITH-REMARKS** — the scan restriction and the model-shift
  term are named and match the code; the row omits the guard-range branch, the finiteness test on M̂, the
  infinite-c branch and `_label_decision` (F2), and the Corollary C12 text omits the n ≤ 2²⁶ guard (F1).
- The code of `approximate_symmetry_label`, `commutator_bound`, `labels_hook` and `_infinite_commutator_reason` at
  3cd2d34 against these statements: **AGREES** — every new branch is a refusal placed before the label branches,
  every arithmetic step of the model-shift term is one step outward, and the exact decision realises Lemma X.

Hypotheses of this document's statements that the code does not enforce, or enforces only in part (the candidates
for open conditions):

1. ‖[A, S]‖₂ ≤ c when c is supplied directly to `approximate_symmetry_label` — only non-negativity and
   real-ness are tested (F6); through `labels_hook` it is established by Lemma K.
2. A norm of S given by the caller bounds ‖S‖₂ — only `_entry_bound_below` (a lower test); through `labels_hook` no
   norm is given, so S = S_r = `inf_norm_upper`(S) and the hypothesis does not arise there (Corollary C12′ says so).
3. The eigensolver allowance 10g²u(1 + η)S_r for LAPACK — assumed, never tested.
4. Assumption C of `labels_underflow.md` for complex data — assumed, never tested (F5).
5. That the eigenvalues of S near the computed labels lie on the declared lattice or in the declared values —
   the hypothesis under which a CERTIFIED record is stated (Lemma X's Consequence); untestable in the code.
6. That J contains the g cluster eigenvalues and that sep is the distance from J to the rest of the spectrum —
   supplied by `certify` from Theorem 4 and S3; not re-checked in `approximate_symmetry_label`.
7. That A = `construct.hermitian_part`(H_ref) is the matrix the cluster quantities s, η, sep refer to — a property
   of `certify` asserted by Corollary C12′, not checked here.
8. √(1 + η) + δ < 2.5 for the model-shift path — `certify` does not test it (Corollary C12′, an open item of round
   16 with no derivation document).
9. g < 2²⁴ of Lemma D and of Lemma F — not tested; n ≤ 2²⁶ is tested (new in this change).
10. That `fp.underflow_scan` flags at least every nonzero S all of whose components are below 2⁻⁹⁰⁰ — a property of
    a function outside this diff, asserted by Corollary S4′.
11. (w_S + n + 8)u < 1/2 of Lemma D — implied by n ≤ 2²⁶ and w_S ≤ n once the guard-range check has passed.

Statements this document takes from others: Lemmas X, A, I, K, F, Corollaries S4′ and C12′ and Assumption C of
`docs/proofs/labels_underflow.md`; the model M-RN and Lemmas N, G and C of `docs/proofs/s4_quantum-numbers.md`;
Proposition 2, Lemma 3 and Lemma 5 (a), (b) of `docs/proofs/E-07_davis_kahan.md`; Theorem 4 and the S3 window of
`docs/theory.md`; Lemma M of `docs/proofs/fp_modulus-up.md` (through `abs_up` and `inf_norm_upper`); Lemmas A1′–A3′
and Theorem A4 of `docs/proofs/appA_model-shift.md` (through Corollary C12′'s σ); the LAPACK eigensolver allowance.

**Verdict: AGREES-WITH-REMARKS — the hypothesis exchange, the rescoped commutator-bound hypothesis, the model-shift
term and the rewritten "What is not claimed" paragraph all match the cited Lemmas F, K and X and Corollary C12′
with the constants intact and every new arithmetic step rounded outward; the remarks are that the changed Corollary
C12 omits the n ≤ 2²⁶ guard the code now applies (F1), that the section 3 row omits four new behaviours of the
mapped function (F2), and that the dropped "No hypothesis s < 1 is needed" survives only in section 2 (F3).**

## Further re-derivation of the changes of review round 17b: the adapter width and the S1 string (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

No statement or step of `c12_labels.md` among the passages given uses a changed part of review round 17b.
Lemma D is a statement about `symmetry_label_bound(s, η, S, c, J_L, J_U, sep, g, n, w_S, k, S_round=S_r)`: its
hypotheses are on the real numbers s, η, S, S_r, c, on J_L ≤ J_U, on the integers g < 2²⁴, n, w_S ≥ 1 with
(w_S + n + 8)u < 1/2, and on the complex flag k; its conclusions are the refusals (t['valid'] False, bound +∞)
and the inequalities t['width'] ≥ w, t['gamma_0'] ≤ γ₀ and the bound. The adapter width appears in none of them;
the symbol w_S is the width argument of Lemma G's constant γ (γ_{w_S+n+4} real, 2γ_{w_S+n+8} complex) and is a
caller-supplied integer, not `adapter.width`. Corollary C12 combines Proposition 2 of E-07 with Lemma 5 (b) and
Lemma D, and names Lemma F of `labels_underflow.md` for the formation of M̂; this leg assumes those cited results
and does not re-derive them. The assumption string of `certify._check_model_fidelity` is not read anywhere in
Lemma D, Corollary C12 or the test inventory: `tests/test_c12_labels_fp.py` pins numerical terms bit for bit
against a `numpy.nextafter` replica, checks conversions, refusals, and record fields; none of it inspects an
assumptions list's text. The H-uf hypothesis of D-02 does not enter: Corollary C12's underflow condition is Lemma
F of `labels_underflow.md` (since 2026-12-03 replacing the earlier no-underflow hypothesis), which is a condition
on S and a finite M̂, not on the products of the matrix-free passes.

Effect of the width change, for the record: Corollary C12 states that its expression is non-decreasing in ‖S‖₂
and decreasing in γ_true, and bounds it by D at S ≥ ‖S‖₂ and γ₀ ≤ γ_true. Any upstream enlargement of the
arguments — which is all a larger adapter width can cause, through wider S2 enclosures and hence a wider J and a
smaller sep — enlarges t['width'] and can only decrease t['gamma_0'], so t['bound'] grows. A larger bound can
turn a CERTIFIED label into an INCONCLUSIVE one (the bound no longer below half the lattice spacing), never a
wrong label into a right one or a right one into a wrong one.

### Findings

**F1.** No statement or step of c12 uses the adapter width, H-uf, the step-4 argument N or Remark 3.
Counterexample: none.

**F2.** No statement or step of c12 uses the text of the assumption string of `certify._check_model_fidelity`;
every field that Lemma D and Corollary C12 constrain is numerical or a validity flag. Counterexample: none.

**F3 (notation).** The symbol w of Lemma D is J_U − J_L and w_S is the caller's width argument to Lemma G;
neither is `adapter.width`. Counterexample: none.

### Verdict

- Lemma D, Corollary C12 and the passages of c12 given, under the changes of round 17b: **AGREES** — none uses a
  changed part; a larger upstream width only enlarges t['bound'], which can lose a label but not mislabel one.

**Verdict: AGREES — no statement or step of c12 uses a changed part, and in particular none uses the text of the assumption string.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived: Lemma L by negation, Lemma D by monotonicity with one step per operation, Corollary C12 for s < 1 and s >= 1. Same as section 2. Test 400 cases A = diag(0, gamma), S = c sigma_x, where the deviation is attained: bound and printed text both >= c. B S4 and C C12-1 are resolved.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES-WITH-REMARKS |
| 8ba080c | AGREES |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

`max(1, .)` meets the hypothesis w_S >= 1 of Lemma D and only enlarges gamma; an S without stored entries gives a valid bound, and the adversarial script gives 0 violations (closed).

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES-WITH-REMARKS |
| 33c1719 | AGREES |
| d854f86 | AGREES |
