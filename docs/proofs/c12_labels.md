# The C-12 label bound, evaluated upward, and the checks of the approximate-symmetry labels

Derivation document in the D-59 format (the six sections of `docs/proofs/`; `docs/theory.md`, section 10). Implements
`certify_ed/fp.py` (`lower_float`) and `certify_ed/davis_kahan.py` (`symmetry_label_bound`, used by
`approximate_symmetry_label`).
**UNVERIFIED (D-12):** new mathematics of 2026-12-02; it is not checked by Sarang, and nothing below says it is.

**Context.** C-12 labels the eigenvalues of an operator S that commutes with H only approximately. Proposition 2 of
E-07 (`docs/proofs/E-07_davis_kahan.md`) gives, for a Hermitian S with ‖[A, S]‖₂ ≤ c, an interval J = [J_L, J_U] of
width w that contains the g cluster eigenvalues, γ₀ ≥ sep + w/2 the distance from the midpoint of J to every other
eigenvalue, s ≥ ‖Q̂Q̂^H − P‖₂ and η ≥ ‖X^H X − I‖₂, that every eigenvalue of X^H S X lies within

    (2s + 2s² + η)‖S‖₂ + (c + ‖S‖₂ w/2)/γ₀

of an eigenvalue of S; Lemma 5 (b) there adds the rounding of the computed M = X^H S X and an allowance for the
eigensolver, γ̇_{w_S+n}‖X‖_F²‖S‖_∞ with ‖X‖_F² ≤ g(1 + η), and 10g²u‖M‖ (an assumption on LAPACK, as for S4). This
document does not re-derive Proposition 2 or Lemma 5; it is about the evaluation of the sum in binary64 and about
the arguments.

Until 3.3.1.dev0 `approximate_symmetry_label` formed the three terms with library operations under one guard `up`
each (factor 1 + 8u), converted a given norm and the commutator bound with float(), used a given bound on ‖S‖₂ in the
rounding term, whose derivation needs ‖S‖_∞, did not test that S is Hermitian, and formed γ₀ = sep + w/2 from the
upper bound of w, which can exceed the exact sep + w/2 by a fraction of an ulp. Review round 13 (finding A F25-4,
2 December 2026) recorded these differences from the S4 path as an open item. Since 3.3.1.dev0 the bound is evaluated
with one directed step per operation, the arguments are converted outward, and the label function checks S and its
arguments as `certify_quantum_numbers` does.

References: `docs/proofs/s4_quantum-numbers.md` (the model M-RN and Lemmas N, G and C, used here as stated there),
`docs/proofs/E-07_davis_kahan.md` (Proposition 2, Lemma 5), IEEE Std 754-2019 (sections 4.3 and 5.4), and N. J.
Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM, 2002 (Lemma 3.1 for γ_n).

## 1 Statement

The floating-point model is M-RN of `s4_quantum-numbers.md`, section 1, and Lemmas N (one step: `add_up`, `sub_up`,
`mul_up`, `div_up` return upper bounds and `add_down`, `sub_down`, `mul_down` lower bounds on the exact results of
finite binary64 operands, subnormal and overflowing results included), G (`gamma_dot_up(m, c)` ≥ the exact γ_m, or
2γ_{m+4} for complex arithmetic) and C (`upper_float(x)` is the least binary64 number ≥ x) are used as stated there.
F denotes the binary64 numbers with ±∞, succ and pred the neighbours towards +∞ and −∞, Ω the largest finite binary64
number, and u = 2⁻⁵³.

**Lemma L (the downward conversion).** For a real number x given as a Python int, float, Fraction or Decimal, a NumPy
integer or floating scalar, or a 0-d array, `fp.lower_float(x)` returns (f, True) with f the greatest element of F that
is ≤ x (so f = x when x is a binary64 number, f = −∞ for x < −Ω and f = Ω for a finite x > Ω); for nan, a bool, a NumPy
duration or date, a string, a complex value or any other object it returns (−∞, False). For x = ±∞ it returns (±∞,
True). Another type registered as numbers.Real is converted through its own float() and its own comparison with a float
(as in Lemma C); the lemma covers it only where float() returns one of the two binary64 neighbours of x and that
comparison is exact.

**Lemma D (the bound).** Let s, η, S, S_r, c and sep be real numbers, J_L ≤ J_U real numbers, g, n and w_S ≥ 1
integers with g < 2²⁴ and (w_S + n + 8)u < 1/2, and k a flag for complex arithmetic. Write w = J_U − J_L, γ₀ =
sep + w/2 and γ for the exact constant of Lemma G for w_S + n + 4 (γ_{w_S+n+4} for real arithmetic, 2γ_{w_S+n+8} for
complex arithmetic). Let t = `symmetry_label_bound(s, η, S, c, J_L, J_U, sep, g, n, w_S, k, S_round=S_r)` (S_r = S when
it is not given). Then t['valid'] is False and t['bound'] = +∞ when a conversion of Lemma C or L fails, when s, η, S,
S_r or c is negative (tested on the exact value), when the upward conversion of η is outside [0, 1), or when the
downward conversion of J_L exceeds the upward conversion of J_U. Otherwise t['valid'] is True, t['width'] ≥ w,
t['gamma_0'] ≤ γ₀, and t['bound'] is +∞ (when t['gamma_0'] ≤ 0 or the computed sum is not finite) or

    t['bound'] ≥ D := (2s + 2s² + η)S + γ S_r(1 + η)g(1 + 4u) + 10g²u S_r(1 + η) + (c + S w/2)/γ₀.

**Corollary C12.** If moreover S (the matrix) is Hermitian, ‖[A, S]‖₂ ≤ c, S ≥ ‖S‖₂ and S_r ≥ ‖S‖_∞, J contains the g
cluster eigenvalues and sep is the distance from J itself to the rest of the spectrum (so the distance from the midpoint
of J to every other eigenvalue of A is at least γ₀), s ≥ ‖Q̂Q̂^H − P‖₂ and η ≥ ‖X^H X − I‖₂, the computed eigenvalues of
M̂ (the computed Hermitian part of fl(X^H S X)) lie within 10g²u(1 + η)S_r of its exact eigenvalues (the eigensolver
allowance of Lemma 5 (b) of E-07, an assumption on LAPACK, here stated for the value the bound uses), and every nonzero
entry of S has components 0 or at least 2⁻⁹⁰⁰ in modulus and M̂ is finite (Lemma F and Corollary C12′ of
`docs/proofs/labels_underflow.md`, which replace the no-underflow hypothesis INT-01 of the formation of M̂ stated here
until 2026-12-03; Assumption C there for complex data), then every sorted eigenvalue of M̂ has an eigenvalue of S within
t['bound']. `approximate_symmetry_label` checks that S equals S^H exactly (otherwise NOT-CERTIFIED, with a reason that
names `construct.hermitian_part`), sets k from the vectors and S, passes S_r = `inf_norm_upper(S)` ≥ ‖S‖_∞ and S = S_r
or a norm given by the caller, which it records and refuses (NOT-CERTIFIED) when it fails Lemma C, is negative, or lies
below the largest component of an entry of S (a lower bound on ‖S‖₂), refuses (NOT-CERTIFIED) a commutator bound c that
fails Lemma C or is negative, checks the condition on S by `fp.underflow_scan` of S (a nonzero entry below 2⁻⁹⁰⁰ makes
the record INCONCLUSIVE with reason code UNDERFLOW_RISK; `underflow_check=False`, and `Options(underflow_check=False)`
in `certify`, assume it) and the finiteness of M̂ (INCONCLUSIVE otherwise), and records an invalid argument,
t['gamma_0'] ≤ 0 or a bound that is not finite as INCONCLUSIVE with its reason. `certify` passes J = [a − ε, b + ε] (the
claimed values of the cluster widened by the smaller bound of Theorems 2 and 2′ and Lemma S of thm6_projector.md, which contains the cluster eigenvalues) with exact ends
(Fractions) and the sep measured from that interval. That a given norm bounds ‖S‖₂, that a commutator bound given by the
caller bounds the commutator (from `labels_hook` it comes from `commutator_bound`, which Lemma K of
`docs/proofs/labels_underflow.md` bounds in any range since 2026-12-03, plus the term 2σ‖S‖₂ when S1 adds a model
shift σ > 0, Corollary C12′ there, since round 15b) and the eigensolver allowance remain hypotheses.
Every record holds `S_norm_bound`, `S_norm_given`, `S_inf_norm_bound`, `S_hermitian`, the commutator bound used (None
when it was refused), the converted level enclosure and t['gamma_0'].

## 2 Proof

**Lemma L.** F is symmetric under negation, so for every real y the least element of F that is ≥ −y is the negative of
the greatest element of F that is ≤ y. The code forms y = −x exactly: a 0-d array is replaced by its element, a NumPy
integer by the Python integer of the same value (so that the least np.int64 does not overflow), a Decimal is negated by
`copy_negate`, which changes the sign without the context (no rounding and no trap), and the negation of a Python int, a
Fraction or a NumPy float is exact. By Lemma C, `upper_float(y)` returns the least element f′ of F with f′ ≥ y, and −f′
is the greatest element of F that is ≤ x. The refused types are tested before the negation as in Lemma C (a bool is
refused before −True could become the integer −1), and nan stays nan under negation and is refused by Lemma C. The code
returns −f′ + 0.0, which under rounding to nearest changes no value and turns −0 into +0, so a zero of any type gives
+0.0. ∎

**Lemma D.** By Lemma C (with the sign test) and Lemma L each converted argument lies on its side of the given one:
ŝ ≥ s, η̂ ≥ η, Ŝ ≥ S, Ŝ_r ≥ S_r, ĉ ≥ c, all ≥ 0, and ŝep ≤ sep, Ĵ_L⁻ ≤ J_L ≤ Ĵ_L⁺, Ĵ_U⁻ ≤ J_U ≤ Ĵ_U⁺ (− for the
downward, + for the upward conversion). The refusals of the statement are the tests of the code, in which η is
compared with 0 and 1 after the upward conversion (η̂ < 1 implies η < 1, and η ≥ 0 holds by the sign test).

Width: ŵ = succ(fl(Ĵ_U⁺ − Ĵ_L⁻)) ≥ Ĵ_U⁺ − Ĵ_L⁻ ≥ J_U − J_L = w (Lemma N), and ŵ ≥ 0; if a conversion of J gives ±∞ (an
end beyond the binary64 range), ŵ = +∞ and the bound below is +∞ or nan, which the code returns as +∞. Gap:
w_lo = max(pred(fl(Ĵ_U⁻ − Ĵ_L⁺)), 0) ≤ max(Ĵ_U⁻ − Ĵ_L⁺, 0) ≤ max(w, 0) = w by Lemma N and J_L ≤ J_U; then pred(fl(w_lo ·
0.5)) ≤ w_lo/2 ≤ w/2 and γ̂₀ = pred(fl(ŝep + pred(fl(w_lo · 0.5)))) ≤ ŝep + w/2 ≤ γ₀ (Lemma N twice). If γ̂₀ ≤ 0 the
code returns +∞.

Terms, for γ̂₀ > 0: every operand below is ≥ 0, so each exact operation is non-decreasing in each operand, and one
step up (Lemma N) bounds its result; by induction each computed quantity is at least the exact expression at the
given arguments. 2ŝ is exact (a power of two; an overflow gives +∞, which propagates). Geometric term:
succ(fl(succ(fl(succ(fl(2ŝ + succ(fl(2ŝ · ŝ)))) + η̂)) · Ŝ)) ≥ (2s + 2s² + η)S. Rounding term: γ̂ = `gamma_dot_up` ≥ γ
(Lemma G), 1 + η̂ is bounded above by one step, g and 1 + 4u = 1 + 2⁻⁵¹ are exact binary64 numbers, and 10g²u is exact
(10g² < 2⁵³ for g < 2²⁴, scaled by a power of two); the two products and their sum are taken upward, so the computed
term is ≥ γS_r(1 + η)g(1 + 4u) + 10g²uS_r(1 + η). Symmetry term: the numerator succ(fl(ĉ + succ(fl(Ŝ ·
succ(fl(ŵ · 0.5)))))) ≥ c + S w/2 ≥ 0, and since 0 < γ̂₀ ≤ γ₀, the quotient by γ̂₀ is ≥ (c + S w/2)/γ₀, and the step up
bounds the computed quotient. The two sums are taken upward. If a term overflows to +∞ or an operation gives nan (∞ ·
0), the computed sum is not finite and the code returns +∞. ∎

**Corollary C12.** Under its hypotheses Proposition 2 of E-07 and Lemma 5 (b) give, for each sorted eigenvalue m̂_i
of the computed matrix, an eigenvalue of S within (2s + 2s² + η)‖S‖₂ + (c + ‖S‖₂ w/2)/γ_true + γS_r(1 + η)g(1 + 4u) +
10g²uS_r(1 + η) with γ_true ≥ γ₀ the distance of the midpoint of J to the rest of the spectrum: Lemma F of
`labels_underflow.md` (the condition on S and a finite M̂; until 2026-12-03 the no-underflow hypothesis) is what lets
the relative bound of Lemma 5 (b) cover the formation of M̂, and the eigensolver term is the assumption as stated. Part
(b) of Proposition 2 is proved in E-07 for s < 1 (Lemma 3 there); for s ≥ 1 it holds because |m̂_i − m_i| ≤ ‖X^H S X‖₂ +
‖Q^H S Q‖₂ ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂. The expression is non-decreasing in
‖S‖₂ and decreasing in γ_true, so it is at most D at S ≥ ‖S‖₂ and γ₀ ≤ γ_true, and D ≤ t['bound'] by Lemma D. For the
interval that `certify` passes, J = [a − ε, b + ε] with exact ends contains the cluster eigenvalues by Theorems 2 and 2′ and Lemma S, and
sep = sub_down(dist, ε) ≤ dist − ε is at most the distance from J to the claimed enclosures of the other eigenvalues and
the window edges, so γ_true ≥ sep + w/2 with w the exact width of J. (With ends rounded outward, as before round 14 of
the review and in 3.3.0, which passed the hull of the members' intervals, w would be the rounded width and
γ₀ = sep + w/2 could exceed what the enclosures support by up to one rounding of an end; section 5.) The checks listed
in the statement are the tests of the code (section 3). ∎

**What is not claimed.** Until 2026-12-03 the comparison of the bound with half the spacing of the declared values
and with |snapped − est| used binary64 differences and np.round, exact for the lattices 1/2 and 1 and the values the
library passes but not for a general lattice, and `commutator_bound` covered its roundings by one guard, which does not
cover a product |H||S| in the subnormal range. Both are now in `docs/proofs/labels_underflow.md` (the exact decision,
Lemma X; the commutator bound in any range, Lemma K), which this document does not re-derive.

## 3 Where the code implements it

| Statement | Code |
|---|---|
| Lemma L | `fp.lower_float` |
| Lemma D | `davis_kahan.symmetry_label_bound` (the conversions, `w_hi`, `w_lo`, `gamma_0`, then `geom`, `rnd`, `sym` and the two sums with `add_up`) |
| Corollary C12 | `davis_kahan.approximate_symmetry_label`: `_is_hermitian(S)` and `_entry_bound_below(S)` of `eigenspace.py`, the refusals, `fp.underflow_scan` of S (`underflow_check`; the cluster vectors are not scanned since 2026-12-03, Lemma F of `labels_underflow.md`), `S_round=inf_norm_upper(S)`, the complex flag from X and S, the record fields; called by `labels_hook` with the commutator bound of `commutator_bound` (plus the model-shift term when σ > 0), from the S4 loop of `certify.py` with J = [a − ε, b + ε] (`J_c`, exact ends as Fractions; the cluster record holds ε and J rounded outward as `eigenvalue_bound` and `eigenvalue_enclosure`) and `underflow_check=opts.underflow_check` |

`tests/test_c12_labels_fp.py` checks Lemma D in exact rational arithmetic on 500 seeded argument sets in five regimes
(the fifth with s = η = c = 0 and J of width 0, where the rounding term is most of the bound) and pins every term
(geometric, rounding, symmetry, γ₀, the width and the bound) bit for bit against a replica written with
`numpy.nextafter` (`test_the_bound_is_at_least_the_exact_expression_and_pinned_step_by_step`), checks the conversions
with Fractions and Decimals that float() rounds the wrong way, a sep and a lower end of J just beside a binary64 number
where an upward conversion would show, a sum that is nan (0 · ∞) returned as +∞, and the refusals of every argument
(`test_the_arguments_are_converted_outward`), Lemma L on the types of Lemma C, the least np.int64 and a Decimal under a
trapping context (`test_lower_float_is_the_greatest_binary64_number_below`), +0.0 for a zero of any type, and the record
of `approximate_symmetry_label`: a dense and a sparse non-Hermitian S, a given norm below an imaginary entry, the
rounding term with the infinity norm, the refused commutator bounds, the invalid arguments and a zero gap, the complex
constant for real vectors, a level enclosure that is not binary64, the fields of every kind of record and an infinite
bound (INCONCLUSIVE), the subnormal operator of the independent re-derivation
(`test_a_subnormal_operator_is_inconclusive_under_the_no_underflow_check`: INCONCLUSIVE with UNDERFLOW_RISK, here and in
`certify_quantum_numbers`; with `underflow_check=False` the wrong CERTIFIED label shows what the hypothesis excludes),
and, since 2026-12-03, a subnormal entry of a cluster vector in both functions, which the rounding term covers (Lemma F
of `labels_underflow.md`: CERTIFIED with no underflow finding). `tests/test_davis_kahan.py` checks the labels end to end
on the ring of eight sites (exact and perturbed symmetry), that `certify` passes J with exact ends, records it with ε,
gives γ₀ ≤ sep + w/2 for it and a sep no larger than the distance from it to the other pairs' S2 intervals
(`test_the_labels_receive_the_cluster_eigenvalue_enclosure`, with ε made smaller than the S2 radii so that the hull
differs), and that `Options.underflow_check` reaches the diagonal symmetries, the total spin and the approximate
symmetries (`test_the_underflow_switch_reaches_every_label_function`); a cluster bound that is not finite (+∞ or nan)
gives an INCONCLUSIVE cluster record with ε = +∞ and the enclosure [−∞, +∞]. `tests/test_proofs_props.py` runs
`verify_c12_labels.py` and `verify_s4_quantum-numbers.py` at reduced size.

The statements and the proof also rely on these functions and module-level constants of the package: `fp.U`,
`fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp.add_down`, `fp.div_up`, `fp.gamma_dot_up`, `fp.inf_norm_upper`,
`fp.mul_down`, `fp.mul_up`, `fp.sub_down`, `fp.sub_up`, `fp._GUARD`.

## 4 Computational verification

`docs/proofs/verify_c12_labels.py` checks Lemmas L and D in exact rational arithmetic (`fractions.Fraction`, no rounding
in the checks) and runs six negative controls, each of which must be detected at least once. Run
`python docs/proofs/verify_c12_labels.py --cases 200000 --seed 7` (Windows workstation, Python 3.11, NumPy 2.4.4; output
with its header in `docs/proofs/runs/c12_labels.txt`; the functions it checks are unchanged since):

* Lemma L: 37 690 values (Python integers to 2⁶², and multiples of them by powers of two up to 2⁴⁰ minus a remainder,
  NumPy int64 over its whole range with its least value, uint64, Fractions, Decimals with exponents −340 to 320,
  binary64 values of every exponent and both signs, binary32 values, 0-d arrays, and 14 values near the ends of the
  range with their negatives): f ≤ x, f the greatest element of F that is ≤ x, and f = x for binary64 values, in every
  case; 11 refused objects give (−∞, False).
* Lemma D: 50 000 argument sets in five regimes of 10 000 (ordinary; tiny, with subnormal products; huge, near the top
  of the range; mixed, with s = 0, η = pred(1), c = 0 and J of width 0 or one ulp; Fractions and Decimals for s, η, S,
  S_r, c, J and sep), g ≤ 64, n < 10⁶, w_S ≤ n, real and complex, S_r = S or a separate bound between S and 4S: the
  library ≥ D or +∞ in every case (+∞ in 10 527: 10 450 where a term overflows, in the huge and mixed regimes, and 77
  where γ̂₀ ≤ 0 because sep lies within a few subnormal steps of 0), γ̂₀ ≤ sep + w/2 and ŵ ≥ w in every case; a replica
  of the evaluation equals the library bit for bit in every term (geometric, rounding, symmetry, γ₀, width, bound) in
  the 40 000 binary64 cases.
* Lemma D with the rounding term deciding: 5 000 argument sets with s = η = c = 0, J of width 0, sep in [0.5, 1000], S
  in [0.1, 10] and S_r between S and 4S: the library ≥ D in every case, and the replica equal to the library in every
  term. The geometric and symmetry terms are zero or subnormal there, so the bound is the rounding term (the script's
  count of the rounding term above half the bound, 5 000, holds by construction); the set pins that term and its factors
  (control (f)).
* Negative controls, all detected: (a) the 3.3.0 γ₀, formed from the upper bound of w, exceeds the exact sep + w/2 in
  701 of 40 000 cases; (b) the evaluation rounded to nearest without the steps is below D in 14 904; (c) float() of a
  Fraction exceeds it in 2 482 of 5 000; (d) the 3.3.0 rounding term with a given bound S < S_r on ‖S‖₂ is below D (with
  S_r) in 8 523; (e) the 3.3.0 evaluation with its own norm (S_r = S) is below D in 135 cases, all with S ≤ 5.0·10⁻²⁹⁴,
  where products underflow and the relative guards of 3.3.0 do not cover their absolute errors; (f) in the sets where
  the rounding term decides, the evaluation with the factor (1 + 4u) of that term replaced by 1 gives another bound in
  5 000 of 5 000, so the comparison term by term sees such a change.

The independent re-derivation ran its own exact search (`docs/proofs/independent/adversarial_c12_labels.py`, output in
`docs/proofs/runs/adversarial_c12_labels.txt`, at d7f445c): 163 133 exact checks inside the hypotheses, 0 violations of
Lemmas L and D and of the corollary in the normal range, nine negative controls detected; outside the stated hypotheses
it found the subnormal case of section 5 (61 of 196) and a Fraction or Decimal η in (pred(1), 1) refused by the upward
conversion (552). The independent adversarial script, rerun at 97ded85 with two changes for the new code (an infinite
bound counts as no violation in its subnormal section, and its wrapper of `labels_hook` passes `underflow_check`;
`docs/proofs/runs/adversarial_c12_labels_97ded85.txt`), finds 0 violations of Lemmas L and D and of the corollary in the
normal range, the subnormal case at 0 of 196 (INCONCLUSIVE), and J = [a − ε, b + ε] in 30 of 30 clusters; two records
with an infinite bound are now INCONCLUSIVE, which the script, written for d7f445c, still expected as
CERTIFIED-INTERVALS. Rerun at 086f09e after review round 14, its records section expecting INCONCLUSIVE there and its
call-site section reading J with exact ends (`docs/proofs/runs/adversarial_c12_labels_086f09e.txt`): 0 violations in the
normal range (call site 0 in 120 records), the subnormal case at 0 of 196, J with exact ends equal to [a − ε, b + ε] in
30 of 30 clusters, 31 of 31 records as described, no expectation unmet.

## 5 Analytic cross-check

* For an exact symmetry with a single level (c from rounding only, w = 0) D reduces to (2s + 2s² + η)S + rnd + c/sep,
  the form of Proposition 2 with the geometric term of first order that E-07 compares with Proposition 7.
* The bound moves, against the 3.3.0 evaluation at the same arguments and the library's own norm (S_r = S), by −7 to +5
  ulps on 20 000 ordinary argument sets (median −3 ulps, upward in 1.2 per cent of them): the three guards `up` of 3.3.0
  are gone and every operation takes one step. A given norm smaller than `inf_norm_upper(S)` now enlarges the rounding
  term to its infinity-norm value. A label status can change only where half the spacing or a distance to a label lies
  within that change of the bound; none changed on the records of the test suite. The exact ends of J (review round 14)
  change the arguments, not only the evaluation: in 100 C-12 records of six certify runs (measured by reviewer C, not
  reproduced by a script in the repository) the bound falls by up to 0.13 per cent where the width of J is the main part
  of the symmetry term (by up to 1.1 per cent for levels near 1000 and 10⁶) and rises by up to about ulp(level)/γ₀
  relative elsewhere, γ₀ is lower by a few ulps of the level, and no status or certified value changed.
* The 3.3.0 γ₀ exceeds the exact sep + w/2 in the cases of control (a) of section 4, by less than one ulp of γ₀. The
  3.3.0 bound with its own norm falls below the exact D only for S ≤ 5.0·10⁻²⁹⁴ (control (e); in a separate sample
  of 100 000 argument sets, 319 of 73 718 finite cases, all in the mixed regime, the largest S 1.4·10⁻²⁹²), where the
  products underflow; no 3.3.0 bound for an operator of ordinary size is known to be wrong.
* The independent re-derivation found that the corollary needs the no-underflow hypothesis: for S = 5000·2⁻¹⁰⁷⁴ I on
  256 sites and the uniform unit vector every product x_k S_kk x_k = 19.53·2⁻¹⁰⁷⁴ rounds to 20·2⁻¹⁰⁷⁴, the computed
  label is 5120·2⁻¹⁰⁷⁴ and the bound 13·2⁻¹⁰⁷⁴, and with declared values {5000, 5120}·2⁻¹⁰⁷⁴ the code before the scan
  (d7f445c) certified the wrong value (61 of 196 subnormal cases there). The relative bound of Lemma 5 (b) holds for
  products whose results are normal numbers; the scan makes this case INCONCLUSIVE. The same holds for
  `certify_quantum_numbers` (S4), which now runs the same scan.
* Review round 14 (reviewer C) found that `certify` passed J with its ends rounded outward (`sub_down`, `add_up`) while
  sep was measured from the exact ends, so the width in γ₀ = sep + w/2 was the rounded one and γ₀ could exceed what the
  enclosures of the other pairs support by up to half the two roundings of the ends (in 16 of 16 clusters of five small
  models, by up to 5048 ulps of γ₀; 3.3.0, which passed the hull of the members' intervals, equal to J on the clusters
  observed, has the same feature). The reviewer's argument that the bound stayed valid: with N = c + S w/2 and
  G = sep + w/2 exact and d ≥ 0 the mean rounding of the ends, the computed symmetry term is at least
  (N + S·d)/(G + d) ≥ min(N/G, S), and the geometric and rounding terms plus S bound the distance of a computed label to
  an eigenvalue of S without Proposition 2 (the eigenvalues of X^H S X lie within η‖S‖ of [λ_min(S), λ_max(S)]); this
  reading is not part of the proof above. Since round 14 the ends are exact (Fractions), and Lemma D bounds γ₀ by
  sep + w/2 of the exact interval.

## 6 Status

Status: Verified under D-62 on 2026-12-12; content and mapped functions identical to 24b72fa (machine check:
docs/proofs/runs/verify_c12_labels_24b72fa.txt; independent re-derivation: VERDICTS.md row c12_labels, GAP at e19a1c9;
further re-derivation: docs/proofs/independent/c12_labels.md, GAP at 074da9b; further re-derivation:
docs/proofs/independent/c12_labels.md, AGREES-WITH-REMARKS at 83b6907; further re-derivation:
docs/proofs/independent/c12_labels.md, AGREES at b1e3e76; further re-derivation: docs/proofs/independent/c12_labels.md,
AGREES-WITH-REMARKS at 3cd2d34; further re-derivation: docs/proofs/independent/c12_labels.md, AGREES-WITH-REMARKS at
3cd2d34; further re-derivation: docs/proofs/independent/c12_labels.md, AGREES at 24b72fa; machine-check exceptions:
Corollary C12 is not exercised by the verify script and has no negative control there (its parts are Lemma D, which the
script exercises with controls, and the checks of the code: the Hermitian test, the scan of S and the finiteness of M̂);
review: round 17c; rests on: Lemmas F, K and X, Corollary C12′ and Assumption C of labels_underflow.md at 24b72fa, the
model shift (Theorem A4) of appA_model-shift.md at 24b72fa, Theorem 2′ of thm2prime_eps-star.md at 24b72fa, Theorem 4 of
docs/theory.md (no derivation document) and the growth of the S4 cluster bounds with the model shift (Theorems 2′ and 4
for the operator used, hypothesis √(1 + η) + δ < 2.5), which has no derivation document; remarks: all resolved except
the open conditions; open conditions: the eigensolver allowance; the norm of S given by the caller; a commutator bound
given by the caller, checked for sign and real type only; g < 2²⁴ and (w_S + n + 8)u < 1/2 of Lemma D, which no test
exercises; the parts of (M-RN) that the probes do not test; Assumption C for complex data). Not a human check. None of
these is a re-derivation by an author. The record below keeps the status labels of D-12 that held when each entry was
written.

Derived on 2026-12-02; machine-checked (sampled, exact rational checks: 37 701 + 55 000 cases, 0 violations; six
negative controls detected, section 4); independent re-derivation: done 2026-12-02 (written before the original proof
was read, not a human check; verdict GAP on Corollary C12, AGREES-WITH-REMARKS on Lemmas L and D,
docs/proofs/independent/c12_labels.md, docs/proofs/VERDICTS.md); resolved 2026-12-02 by the no-underflow hypothesis in
the corollary and the scan of S and the cluster vectors (INCONCLUSIVE, UNDERFLOW_RISK; also in
`certify_quantum_numbers`), the eigensolver allowance stated for the value used, J = [a − ε, b + ε] at the call site of
`certify`, an infinite bound reported as INCONCLUSIVE, J passed with exact ends (review round 14), the record fields in
every record, and the corrections of section 1 (η tested after its conversion, ±∞ and other real types in Lemma L) and
of the proofs (s ≥ 1 in Proposition 2 (b), an infinite conversion of J); since 2026-12-03 the no-underflow
hypothesis of the formation of M̂ is replaced by Lemma F and Corollary C12′ of `docs/proofs/labels_underflow.md`, the
decision is exact and the commutator bound holds in any range (Lemmas X and K there; UNVERIFIED, D-12); Sarang's check
(D-12): pending. UNVERIFIED (D-12) until that check. Proposition 2 and Lemma 5 of E-07 and the eigensolver allowance
are outside this document and keep their status.

Re-derivation of the resolution on 2026-12-08 (written before the author's proof of the resolution was read, not a human
check; docs/proofs/independent/c12_labels.md, last section; run docs/proofs/runs/adversarial_resolutions_upward.txt):
Lemmas L and D AGREES, Corollary C12 AGREES-WITH-REMARKS (INT-01 named and checked in part: PARTLY RESOLVED), the call
site AGREES (RESOLVED). UNVERIFIED (D-12).
