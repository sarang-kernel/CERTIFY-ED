# The C-12 label bound, evaluated upward, and the checks of the approximate-symmetry labels

Derivation document in the D-59 format (the six sections of `docs/proofs/`; `docs/theory.md`, section 10). Implements
`certify_ed/fp.py` (`lower_float`) and `certify_ed/davis_kahan.py` (`symmetry_label_bound`, used by
`approximate_symmetry_label`).
First written on 2026-12-02; section 6 states how it was verified.

**Context.** C-12 labels the eigenvalues of an operator S that commutes with H only approximately. Proposition 2 of
E-07 (`docs/proofs/E-07_davis_kahan.md`) gives, for a Hermitian S with ‖[A, S]‖₂ ≤ c, an interval J that contains the g
cluster eigenvalues, sep > 0 a lower bound on the distance from J to every other eigenvalue, s ≥ ‖Q̂Q̂^H − P‖₂ and
η ≥ ‖X^H X − I‖₂, that every eigenvalue of X^H S X lies within

    (2s + 2s² + η)‖S‖₂ + c/sep

of an eigenvalue of S; Lemma 5 (b) there adds the rounding of the computed M = X^H S X and an allowance for the
eigensolver, γ̇_{w_S+n}‖X‖_F²‖S‖_∞ with ‖X‖_F² ≤ g(1 + η), and 10g²u‖M‖ (an assumption on LAPACK, as for S4). This
document does not re-derive Proposition 2 or Lemma 5; it is about the evaluation of the sum in binary64 and about
the arguments.

Until version 3.4.1 the last term was (c + ‖S‖₂ w/2)/(sep + w/2) with w the width of J, which is at least c/sep whenever
it says anything (section 5 of E-07); J then entered the evaluation.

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

**Lemma D (the bound).** Let s, η, S, S_r, c and sep be real numbers, g, n and w_S ≥ 1 integers with g < 2²⁴ and
(w_S + n + 8)u < 1/2, and k a flag for complex arithmetic. Write γ for the exact constant of Lemma G for w_S + n + 4
(γ_{w_S+n+4} for real arithmetic, 2γ_{w_S+n+8} for complex arithmetic). Let
t = `symmetry_label_bound(s, η, S, c, sep, g, n, w_S, k, S_round=S_r)` (S_r = S when it is not given). Then t['valid'] is
False and t['bound'] = +∞ when a conversion of Lemma C or L fails, when s, η, S, S_r or c is negative (tested on the
exact value), or when the upward conversion of η is outside [0, 1). Otherwise t['valid'] is True, t['separation'] ≤ sep,
and t['bound'] is +∞ (when t['separation'] ≤ 0 or the computed sum is not finite) or

    t['bound'] ≥ D := (2s + 2s² + η)S + γ S_r(1 + η)g(1 + 4u) + 10g²u S_r(1 + η) + c/sep.

**Corollary C12.** If moreover S (the matrix) is Hermitian, ‖[A, S]‖₂ ≤ c, S ≥ ‖S‖₂ and S_r ≥ ‖S‖_∞, sep is at most the
distance to every other eigenvalue of A from an interval J that contains the g cluster eigenvalues, s ≥ ‖Q̂Q̂^H − P‖₂ and η ≥ ‖X^H X − I‖₂, the computed eigenvalues of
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
t['separation'] ≤ 0 or a bound that is not finite as INCONCLUSIVE with its reason. `certify` passes
`ec.separation` = `sub_down(dist, eps)`, the distance measured from J = [a − ε, b + ε] (the claimed values of the cluster
widened by the bound ε of Theorem 2 and Lemma S of `thm6_projector.md`, which contains the cluster eigenvalues). That a given norm bounds ‖S‖₂, that a commutator bound given by the
caller bounds the commutator (from `labels_hook` it comes from `commutator_bound`, which Lemma K of
`docs/proofs/labels_underflow.md` bounds in any range since 2026-12-03, plus the term 2σ‖S‖₂ when S1 adds a model
shift σ > 0, Corollary C12′ there, since round 15b) and the eigensolver allowance remain hypotheses.
Every record holds `S_norm_bound`, `S_norm_given`, `S_inf_norm_bound`, `S_hermitian`, the commutator bound used (None
when it was refused), and t['separation'].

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
ŝ ≥ s, η̂ ≥ η, Ŝ ≥ S, Ŝ_r ≥ S_r, ĉ ≥ c, all ≥ 0, and ŝep ≤ sep. The refusals of the statement are the tests of the code, in which η is
compared with 0 and 1 after the upward conversion (η̂ < 1 implies η < 1, and η ≥ 0 holds by the sign test).

If ŝep ≤ 0 the code returns +∞.

Terms, for ŝep > 0: every operand below is ≥ 0, so each exact operation is non-decreasing in each operand, and one
step up (Lemma N) bounds its result; by induction each computed quantity is at least the exact expression at the
given arguments. 2ŝ is exact (a power of two; an overflow gives +∞, which propagates). Geometric term:
succ(fl(succ(fl(succ(fl(2ŝ + succ(fl(2ŝ · ŝ)))) + η̂)) · Ŝ)) ≥ (2s + 2s² + η)S. Rounding term: γ̂ = `gamma_dot_up` ≥ γ
(Lemma G), 1 + η̂ is bounded above by one step, g and 1 + 4u = 1 + 2⁻⁵¹ are exact binary64 numbers, and 10g²u is exact
(10g² < 2⁵³ for g < 2²⁴, scaled by a power of two); the two products and their sum are taken upward, so the computed
term is ≥ γS_r(1 + η)g(1 + 4u) + 10g²uS_r(1 + η). Symmetry term: 0 < ŝep ≤ sep and
ĉ ≥ c ≥ 0 give ĉ/ŝep ≥ c/sep, and the step up bounds the computed quotient. The two sums are taken upward. If a term overflows to +∞ or an operation gives nan (∞ ·
0), the computed sum is not finite and the code returns +∞. ∎

**Corollary C12.** Under its hypotheses Proposition 2 of E-07 and Lemma 5 (b) give, for each sorted eigenvalue m̂_i
of the computed matrix, an eigenvalue of S within (2s + 2s² + η)‖S‖₂ + c/sep + γS_r(1 + η)g(1 + 4u) +
10g²uS_r(1 + η): Lemma F of
`labels_underflow.md` (the condition on S and a finite M̂; until 2026-12-03 the no-underflow hypothesis) is what lets
the relative bound of Lemma 5 (b) cover the formation of M̂, and the eigensolver term is the assumption as stated. Part
(b) of Proposition 2 is proved in E-07 for s < 1 (Lemma 3 there); for s ≥ 1 it holds because |m̂_i − m_i| ≤ ‖X^H S X‖₂ +
‖Q^H S Q‖₂ ≤ (2 + η)‖S‖₂ ≤ (2s + 2s² + η)‖S‖₂. The expression is non-decreasing in
‖S‖₂, so it is at most D at S ≥ ‖S‖₂, and D ≤ t['bound'] by Lemma D. For the separation that `certify` passes: J =
[a − ε, b + ε] contains the cluster eigenvalues by Theorem 2 and Lemma S, and sub_down(dist, ε) ≤ dist − ε is at most the
distance from J to the claimed enclosures of the other eigenvalues and to the window edges. The checks listed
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
| Lemma D | `davis_kahan.symmetry_label_bound` (the conversions, then `geom`, `rnd`, `sym` and the two sums with `add_up`) |
| Corollary C12 | `davis_kahan.approximate_symmetry_label`: `_is_hermitian(S)` and `_entry_bound_below(S)` of `eigenspace.py`, the refusals, `fp.underflow_scan` of S (`underflow_check`; the cluster vectors are not scanned since 2026-12-03, Lemma F of `labels_underflow.md`), `S_round=inf_norm_upper(S)`, the complex flag from X and S, the record fields; called by `labels_hook` with the commutator bound of `commutator_bound` (plus the model-shift term when σ > 0), from the S4 loop of `certify.py` with the separation of the cluster certificate (`sep = sub_down(dist, eps)`; the cluster record holds ε and J rounded outward as `eigenvalue_bound` and `eigenvalue_enclosure`) and `underflow_check=opts.underflow_check` |

`tests/test_c12_labels_fp.py` checks Lemma D in exact rational arithmetic on 500 seeded argument sets in five regimes
(the fifth with s = η = c = 0, where the rounding term is most of the bound) and pins every term
(geometric, rounding, symmetry, the separation and the bound) bit for bit against a replica written with
`numpy.nextafter` (`test_the_bound_is_at_least_the_exact_expression_and_pinned_step_by_step`), checks the conversions
with Fractions that float() rounds the wrong way and the refusals of every argument
(`test_the_arguments_are_converted_outward`), Lemma L on the types of Lemma C, the least np.int64 and a Decimal under a
trapping context (`test_lower_float_is_the_greatest_binary64_number_below`), +0.0 for a zero of any type, and the record
of `approximate_symmetry_label`: a dense and a sparse non-Hermitian S, a given norm below an imaginary entry, the
rounding term with the infinity norm, the refused commutator bounds, the invalid arguments and a zero gap, the complex
constant for real vectors, a separation that is not binary64, the fields of every kind of record and an infinite
bound (INCONCLUSIVE), the subnormal operator of the independent re-derivation
(`test_a_subnormal_operator_is_inconclusive_under_the_no_underflow_check`: INCONCLUSIVE with UNDERFLOW_RISK, here and in
`certify_quantum_numbers`; with `underflow_check=False` the wrong CERTIFIED label shows what the hypothesis excludes),
and, since 2026-12-03, a subnormal entry of a cluster vector in both functions, which the rounding term covers (Lemma F
of `labels_underflow.md`: CERTIFIED with no underflow finding). `tests/test_davis_kahan.py` checks the labels end to end
on the ring of eight sites (exact and perturbed symmetry), that `certify` records J with ε and
uses a sep no larger than the distance from it to the other pairs' S2 intervals
(`test_the_labels_use_the_separation_from_the_cluster_eigenvalue_enclosure`, with ε made smaller than the S2 radii so
that the hull of the members' intervals differs), and that `Options.underflow_check` reaches the diagonal symmetries, the total spin and the approximate
symmetries (`test_the_underflow_switch_reaches_every_label_function`); a cluster bound that is not finite (+∞ or nan)
gives an INCONCLUSIVE cluster record with ε = +∞ and the enclosure [−∞, +∞]. `tests/test_proofs_props.py` runs
`verify_c12_labels.py` and `verify_s4_quantum-numbers.py` at reduced size.

The statements and the proof also rely on these functions and module-level constants of the package: `fp.U`,
`fp.ULP_MIN`, `fp.UNDERFLOW_THRESHOLD`, `fp.add_up`, `fp.div_up`, `fp.gamma_dot_up`, `fp.inf_norm_upper`,
`fp.mul_up`, `fp.sub_down`, `fp._GUARD`.

## 4 Computational verification

`docs/proofs/verify_c12_labels.py` checks Lemmas L and D in exact rational arithmetic (`fractions.Fraction`, no rounding
in the checks) and runs five negative controls, each of which must be detected at least once
(`python docs/proofs/verify_c12_labels.py --cases 200000 --seed 7`):

* Lemma L: Python integers to 2⁶², and multiples of them by powers of two up to 2⁴⁰ minus a remainder, NumPy int64 over
  its whole range with its least value, uint64, Fractions, Decimals with exponents −340 to 320, binary64 values of every
  exponent and both signs, binary32 values, 0-d arrays, and values near the ends of the range with their negatives:
  f ≤ x, f the greatest element of F that is ≤ x, and f = x for binary64 values; refused objects give (−∞, False).
* Lemma D: argument sets in five regimes (ordinary; tiny, with subnormal products; huge, near the top of the range;
  mixed, with s = 0, η = pred(1) and c = 0; Fractions and Decimals for s, η, S, S_r, c and sep), g ≤ 64, n < 10⁶,
  w_S ≤ n, real and complex, S_r = S or a separate bound between S and 4S: the library ≥ D or +∞, the recorded separation
  ≤ sep; a replica of the evaluation equals the library bit for bit in every term for binary64 arguments.
* Lemma D with the rounding term deciding: s = η = c = 0, sep in [0.5, 1000], S in [0.1, 10] and S_r between S and 4S.
  The geometric and symmetry terms are zero or subnormal there, so the bound is the rounding term, and the set pins that
  term and its factors (control (e)).
* Negative controls: (a) c/sep rounded to nearest lies below the quotient; (b) the evaluation rounded to nearest without
  the steps lies below D; (c) float() of a Fraction separation exceeds it; (d) the rounding term with a given bound
  S < S_r on ‖S‖₂ lies below D (with S_r); (e) in the sets where the rounding term decides, the evaluation with the factor
  (1 + 4u) of that term replaced by 1 gives another bound.

## 5 Analytic cross-check

* For an exact symmetry (c from rounding only) D reduces to (2s + 2s² + η)S + rnd + c/sep, the form of Proposition 2 with
  the geometric term of first order that E-07 compares with Proposition 7.
* The corollary needs the condition on small entries of S: for S = 5000·2⁻¹⁰⁷⁴ I on 256 sites and the uniform unit vector
  every product x_k S_kk x_k = 19.53·2⁻¹⁰⁷⁴ rounds to 20·2⁻¹⁰⁷⁴, the computed label is 5120·2⁻¹⁰⁷⁴ and the bound
  13·2⁻¹⁰⁷⁴, so with declared values {5000, 5120}·2⁻¹⁰⁷⁴ the wrong one would snap. The relative bound of Lemma 5 (b)
  holds for products whose results are normal numbers; the scan of S makes this case INCONCLUSIVE, here and in
  `certify_quantum_numbers`.
* Scaling: replacing S by tS and c by tc, t > 0, multiplies every term of D by t; replacing A by tA multiplies c and sep
  by t and leaves D unchanged.

## 6 Status

Status: Verified under D-62 on 2026-12-24; content and mapped functions identical to d854f86 (machine check:
docs/proofs/runs/verify_c12_labels_d854f86.txt; independent re-derivation: VERDICTS.md row c12_labels, GAP at e19a1c9;
further re-derivation: docs/proofs/independent/c12_labels.md, GAP at 074da9b; further re-derivation:
docs/proofs/independent/c12_labels.md, AGREES-WITH-REMARKS at 83b6907; further re-derivation:
docs/proofs/independent/c12_labels.md, AGREES at b1e3e76; further re-derivation: docs/proofs/independent/c12_labels.md,
AGREES-WITH-REMARKS at 3cd2d34; further re-derivation: docs/proofs/independent/c12_labels.md, AGREES-WITH-REMARKS at
3cd2d34; further re-derivation: docs/proofs/independent/c12_labels.md, AGREES at 24b72fa; further re-derivation:
docs/proofs/independent/c12_labels.md, AGREES at ab7d1d7; further re-derivation: docs/proofs/independent/c12_labels.md,
AGREES at d854f86; machine-check exceptions: Corollary C12 is not exercised by the script; its parts are Lemma D, which
is, and the checks of the code; review: round 19; rests on: the statements of the derivation documents that its content
names, each of which has this status; remarks: all resolved except the open conditions; open conditions: the
eigensolver allowance (LAPACK); the norm of S and a commutator bound, when the caller gives them; Assumption C for
complex data (the order of evaluation of the sparse and BLAS kernels, which the library does not check)). Not a human
check.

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
decision is exact and the commutator bound holds in any range (Lemmas X and K there). Proposition 2 and Lemma 5 of E-07 and the eigensolver allowance
are outside this document and keep their status.

Re-derivation of the resolution on 2026-12-08 (written before the author's proof of the resolution was read, not a human
check; docs/proofs/independent/c12_labels.md, last section; run docs/proofs/runs/adversarial_resolutions_upward.txt):
Lemmas L and D AGREES, Corollary C12 AGREES-WITH-REMARKS (INT-01 named and checked in part: PARTLY RESOLVED), the call
site AGREES (RESOLVED).
