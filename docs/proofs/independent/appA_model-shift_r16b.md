# Independent re-derivation, third round: the change 18e18f7..4af383a to appA_model-shift.md

Fresh context, written from the code change of 4af383a (`_builder_shift`: a nan returned as +∞, the shift 0 for a
spec whose couplings are all 0), the amended paragraphs of section 1 of `docs/proofs/appA_model-shift.md` and the
code of every use of the model shift, before section 2 contained the proofs of the correction; not a human check.
UNVERIFIED (D-12). The text below is the re-derivation as written; what was done with each remark is in
`docs/proofs/VERDICTS.md` and in section 1 of `docs/proofs/appA_model-shift.md`.

## Independent re-derivation of the 2026-12-08 correction to Appendix A: changed part at 4af383a

Scope. This re-derivation covers only the changed part:

- (i) the two code changes in `certify._builder_shift`:
  - a nan result is returned as +inf, in both evaluation branches;
  - the shift is 0 when every coupling is 0.
- (ii) the amended paragraphs of the correction:
  - the arithmetic model;
  - the amplitude hypotheses;
  - the basis convention of the exact Hermiticity test;
  - the list of open conditions of Hypothesis H;
  - branches (c) and (d) of Lemma A3';
  - the overflow remark;
  - the sentence on positive Delta below 2^-900.
- every consumer of the model shift shown, for Delta = +inf, Delta = 0 and 0 < Delta < 2^-900.

Lemmas A1', A2' and branches (a) and (b) are used as stated. Lines of code that are not shown are named as such. They
are not assumed to behave well.

-------------------------------------------------------------------------------
1 Statements and hypotheses under review
-------------------------------------------------------------------------------

S-a (arithmetic). The model is fl(x o y) = (x o y)(1 + delta) + eta, with |delta| <= u and |eta| <= u_min = 2^-1075.
eta = 0 for addition and subtraction. Gradual underflow and round to nearest are probed at run time. A failed probe
makes every CERTIFIED statement except S6 INCONCLUSIVE.

S-b (amplitudes). The stored local amplitudes are real or purely imaginary, so each component of each build product is
one real product rounded once. NumPy adds an exact +-0. F is an upper bound on the modulus of the stored amplitudes.
The additive bound per monomial is e_hat = sqrt2 u_min sum_{k<L_max} (F(1+u))^k.

S-c (exact Hermiticity test). For n <= `exact_max_dim`, `is_hermitian_exact` compares the rational K, where H_spec =
D^-1 (W K) D^-1 and d_k^2 = `exact_weights()`, with K^H.

S-d (open conditions of H). Hypothesis H is untested in these places:
- above `exact_max_dim`, for departures at most 2 Delta_builder;
- on the paths without a stored reference;
- on the sector path with a caller-supplied `H_full_ref`;
- in `compose`, `variational` and `sweep`.

S-e (A3'(c)). If fl(r_hat c_hat) is +inf or nan, the value is the 3.3.1 expression, +inf, and nan is returned as +inf.

S-f (A3'(d)). If all couplings are 0, Delta_builder = 0, because H_ref = H_spec = 0.

S-g (overflow). X and E are +inf when (F(1+u))^{L_max-1} exceeds the binary64 range, and then Delta_builder = +inf.

S-h (tiny Delta). A positive Delta below 2^-900 makes S2, and every statement that depends on it, INCONCLUSIVE through
the INT-01 scan. With `underflow_check=False` this is assumed instead. So a subnormal Delta never reaches a
round-to-nearest step.

Code claims checked:
- C-1: a nan result is mapped to +inf in branch (a)/(c) and in branch (b).
- C-2: the early return 0.0 when `all(c == 0 ...)`.
- C-3: no value changes outside these two cases.

-------------------------------------------------------------------------------
2 Own proofs
-------------------------------------------------------------------------------

2.1 Arithmetic model (S-a)

Binary64 subnormals are spaced 2^-1074. Round to nearest therefore has an absolute error of at most 2^-1075 when the
result is subnormal. It has a relative error of at most u = 2^-53 otherwise. So the mixed model holds with u_min =
2^-1075, which is half the smallest positive number, as stated. In fact one of delta and eta is zero.

Addition and subtraction: if the exact sum lies below 2^-1022, it is a multiple of 2^-1074 of modulus below 2^-1022.
It is therefore representable and eta = 0. Otherwise only delta acts.

Square roots never underflow (sqrt(2^-1074) = 2^-537), so they are purely relative.

The model needs a finite result. Overflow lies outside it, and the changed code routes overflow to (c) or to the
overflow remark. The text could say "for finite results" (R-1).

2.2 Complex products (S-b)

Take (a + ib)(c + id) with d = 0 (real stored amplitude):
- real part: ac - b*0;
- imaginary part: ad + bc becomes a*0 + bc.

Each component is one real product plus or minus an exact signed zero. Adding or subtracting a zero is exact, also for
a subnormal product. This also holds under FMA contraction, because fma(x, y, -0) = fl(xy). A purely imaginary
amplitude (c = 0) works the same way. So each component of each product receives at most one delta and one eta, and
the modulus receives at most sqrt2 u_min.

The chain t_hat_l = fl(t_hat_{l-1} f_hat_l) has L_max products, starting from fl(c f_hat_1). The eta introduced at
product l is then multiplied by the L - l later factors, each of modulus at most F(1+u), where F bounds |f_hat|
(stored values). Summing over l = 1..L gives sum_{k<L} (F(1+u))^k sqrt2 u_min = e_hat, as stated.

The code matches this:
- `Fu = mul_up(F, 1 + 2U)` is at least F(1+u), since 1 + 2U = 1 + 2^-52 is exact;
- the loop adds p = Fu^k for k = 0..L_max-1;
- the final p = Fu^{L_max} is formed but not used, so an overflow of p in the last iteration is harmless;
- the case F = 0 gives geo = 1 and X >= sqrt2 m u_min, which is correct.

2.3 Basis convention of the exact test (S-c)

Let D be real, diagonal and positive. Then (D^-1 M D^-1)^H = D^-1 M^H D^-1, so D^-1 M D^-1 is Hermitian if and only if
M is (congruence). The convention is therefore right for a Hermiticity test. A similarity D^-1 M D would not be.

The weights make the entries rational:
- bosons, d_n^2 = n!: sqrt(n+1) d_n d_{n+1} = (n+1) n!;
- spin S, binomial weights: the analogue.

These are product-state weights, and K is complex rational, with its adjoint conjugated.

Testing K against K^H is equivalent to H_spec = H_spec^H only if W is a nonzero real scalar. A complex scalar or a
non-scalar diagonal W would break the equivalence. The text does not define W (R-2).

The exact test also applies to the restriction to `states`. That is the operator the statements concern, and with leak
= 0 it is what H_spec means.

2.4 Necessary test above `exact_max_dim` (part of S-d)

Under H:

  H_ref - H_ref^H = E - E^H, with E = H_ref - H_spec,

so ||H_ref - H_ref^H||_2 <= 2||E||_2 <= 2 Delta. This uses only the part of A3' that does not use H.

Every real or imaginary part of an entry of a matrix is at most its 2-norm.

The computed difference is one subtraction per component. That subtraction is exact if the result is subnormal and
relative otherwise. So |exact component| >= comp/(1+u). One `mul_down(., 1 - U)` already gives a value at or below
that; two are safe.

`two = add_up(shift, shift)` is at least 2 Delta. The rule "low > two implies FAILED" therefore fails only
Hermitian-violating specs. The test is sound as a necessary condition.

2.5 Code change C-1 (nan becomes +inf)

Where nan can arise:

- rc = row*col. Row and column sums are sums of moduli, so they are at least 0 and contain no inf - inf. A row sum of
  +inf forces a nonzero entry, hence col > 0 and rc = +inf. rc is nan only if row or col is nan. That happens if a
  computed monomial is nan, for example:
  - a nan coupling;
  - fl(c f1) overflowing to inf and then multiplied by a stored zero amplitude (e.g. S^z at m = 0), giving inf * 0 =
    nan, while the exact monomial is 0.

- Branch (b) is reached when rc is finite and some guard fails. The guards are written positively (`rc >= _NORMAL_MIN
  and X <= ... and E <= ...`). Every comparison with nan is False, so a nan X or E cannot lead to the bit-for-bit
  branch (a) with a finite rc. A nan X or E goes to (b), whose result is nan or +inf provided the `fp` directed
  operations propagate nan and inf (R-3). It is then returned as +inf.

Is +inf a correct bound? For finite couplings, H_spec is a finite real or complex matrix (exact arithmetic), and any
statement of the form "|lambda_j(H_spec) - lambda_j(H_h)| <= +inf" or "within r + inf" is true, though vacuous. A nan
is not an ordered value, and every consumer that guards with "Delta > 0" silently drops it (see section 3). +inf is
therefore at least as safe, and in several places strictly safer.

For a nan coupling, H_spec is not a real matrix and no statement about it has a meaning. Soundness then depends on the
spec validator rejecting non-finite couplings, which is not shown (R-4).

Values in the normal range (C-3): the new `isnan` checks act only on a nan value. Any finite or +inf value is returned
bit for bit as before, in both branches.

2.6 Code change C-2 and branch (d) (S-f)

- H_spec: every monomial is c f_1...f_L with c = 0 and finite exact f, so t = 0.
- Computed side: fl(c f_hat_1) with c = +-0 (Python `c == 0` holds also for -0.0, 0j and Fraction(0)) and finite f_hat
  gives +-0 in every component (section 2.2). Every later product gives +-0, sums of signed zeros are +-0, and halving
  them is exact.

So H_ref = fl(H_hat) = H_spec = 0 entrywise as real values, on every state set. On any `states` the restricted
operator is P 0 P = 0.

Leak: the stated `build_bitwise` rule reports a leak only for nonzero couplings. With all couplings 0 the leak is 0,
so S1 is not FAILED, and a structural leak of the support changes nothing. Hypothesis H holds trivially (0 is
Hermitian).

Delta_builder = 0 is the exact value of both norms, so it is a valid bound and the tightest possible.

The test has to be on the couplings and not on r_hat c_hat = 0. Monomials that are nonzero in exact arithmetic can all
underflow, giving r_hat = c_hat = 0 with H_spec != 0. The code tests the couplings, which is correct.

The previous value for an all-zero spec came from branch (b) (rc = 0 < `_NORMAL_MIN`). That value was G (nextafter
sqrt X)^2 + E > 0, usually below 2^-900, which made S2 INCONCLUSIVE through the scan. The new 0 turns that
INCONCLUSIVE into a possible CERTIFIED. This is sound because the 0 is exact.

The sentence of A3' "returns Delta_builder >= B" is literally false in (d): B >= E >= 2 sqrt2 m u_min > 0. In (d),
Delta_builder bounds the norms directly (R-5).

The correctness of (d) also relies on H_spec having no contribution outside the terms' couplings, as the builder
description says. If `ModelSpec` carried any other contribution (a constant or a field outside `terms`), the test
would be wrong. None is shown (R-6).

2.7 Branch (c) (S-e)

- If rc = +inf, the 3.3.1 expression is up(g * inf / (1 - gamma) * (1 + 4u)) with g > 0, which is +inf if `up(inf)` is
  +inf. If `up(inf)` were nan, the new mapping still gives +inf.
- If rc = nan, sqrt(nan) is nan and the result is mapped to +inf.

This agrees with the statement.

An overflow of row*col alone (for example row = col = 1e200) gives +inf where sqrt(row)*sqrt(col) would be finite.
This is a loss of use only, and pre-existing (R-7).

2.8 Overflow remark (S-g)

If (F(1+u))^{L_max-1} overflows, the upward `geo` is +inf. Then:
- `count = m sqrt2 geo` is +inf;
- X = `umin_term(+inf)` is +inf (or nan, depending on `fp`);
- E is +inf or nan;
- the guard `X <= ...` is False, so the code takes branch (b) (or (c) if rc is non-finite);
- the result is +inf or nan, and nan is mapped to +inf.

So Delta_builder = +inf, as stated, and this is sound.

The condition in the text is sufficient but not necessary. X already becomes +inf when the upward count m * sqrt2 *
geo overflows, because the code multiplies by u_min only inside `umin_term`. That happens when geo or m*geo exceeds
about 2^1024, long before (F(1+u))^{L_max-1} itself overflows, and while the true X would still be a tiny finite
number. The text should read "at least when", or state the actual condition (R-8).

If `umin_term` used `math.ceil`, an infinite or nan count would raise an exception instead of returning +inf. That
would be a crash, not a soundness issue, and cannot be checked from the code shown (R-3).

"No local space of the library comes near it" is plausible for spins and small boson cutoffs, but depends on L_max.

2.9 Positive Delta below 2^-900 (S-h)

Branch (a) cannot produce it: there rc >= 2^-1022, so the value is at least about gamma_W 2^-511, well above 2^-900. A
tiny Delta comes only from branch (b), meaning the near-underflow scale. Before this change it also came from all-zero
specs.

In `certify`, eps_shift = model_shift on the non-sector path, and line 1365 scans it when 0 < eps_shift < inf. The
scan runs only if `opts.underflow_check and not nonfinite`. Whether S3, S4, S7 and S8 are made INCONCLUSIVE whenever
S2 is, and whether the scan runs at all for C-02 eigenvalue-only claims (which have no S2 vectors), is not visible
(R-9).

On the visible S3, S7 and S8 paths the decisive operations on eps are directed (`add_up` / `sub_down`), so they are
sound even without the scan. The round-to-nearest uses of eps are:
- S2 lines 1441-1461;
- the heuristic probe margins (739, 741, 764, 766, 931);
- S4 lines 1743-1745;
- `davis_kahan`, which computes `up(sqrt(1+eta)*model_shift)`.

For these, the sentence's claim depends on S4 inheriting S2's INCONCLUSIVE.

-------------------------------------------------------------------------------
3 Uses (each consumer with Delta = +inf, Delta = 0, and 0 < Delta < 2^-900)
-------------------------------------------------------------------------------

Before this change a nan reached the same places. The nan behaviour is noted wherever it differs from +inf.

U-1. `_spec_not_hermitian` (line 630)
- +inf: two = +inf, not finite, so the function returns None and the test passes vacuously. A nan did the same.
- 0 (case (d)): A - A^H is empty. scipy prunes zero results, and even if it kept them, low = 0 and two = 0, so `0 > 0`
  is False and the function returns None. Correct.
- Tiny: sound by section 2.4.

U-2. Line 652 (producer matrix)
- The value is up(||D||-bound + Delta). With +inf it is +inf.
- With 0 and D = 0, the value is up(0). If `up(0)` returns 2^-1074, Delta becomes tiny and S2 is INCONCLUSIVE by the
  scan. That is a loss of use only (R-10).

U-3. Lines 1341-1347
- model_shift is taken only if S1 is CERTIFIED.
- Sector path: up(e + inf) = +inf. A nan gave nan.

U-4. Line 1365 (scan)
- +inf: not scanned, same as nan.
- 0: not scanned; the 0 is exact.
- Tiny: scanned, so S2 is INCONCLUSIVE.

U-5. S2 fail-safe, line 1441
- With +inf, `radius + inf <= target` is False for a finite target, so the code goes to `isfinite`. That check is
  False, so the result is INCONCLUSIVE NONFINITE_BOUND, the same as with nan.
- If target = +inf, `inf <= inf` holds and S2 stays CERTIFIED, where a nan made it INCONCLUSIVE. This is the only
  visible transition from INCONCLUSIVE to CERTIFIED caused by C-1. It needs:
  - `accuracy_target = +inf` (stated by the producer, or the default when ||H|| overflows);
  - S1 CERTIFIED with nan builder sums;
  - finite S2 radii.
- The resulting statement ("matched within radius r + inf") is true for finite H_spec, but vacuous. The same case
  already existed for rc = +inf (R-11).

U-6. `_certify_lowest`
- With +inf: hi = +inf and lo = -inf. The decisive test `hi_k < s_minus_b` becomes `inf < -inf`, which is False, so no
  CERTIFIED.
- `_missing_below`: `inf < nan` is False, so the result is None and no FAILED arises.
- Control flow changes:
  - line 764 is now True, so sigma = +inf (up to 3 tries);
  - line 741 sets s_low = -inf;
  - with nan these conditions were False;
  - this can call `inertia_count` at +-inf (an exception or a wasted factorization, not a soundness issue) (R-12).
- 0: exact. Tiny: directed operations.

U-7. `_certify_window`
- With +inf: `inside` is all False and `touching` is all True. With nan both were False.
- Lines 890-903, which decide the status, are not shown. No positive decision is visible from inf (R-12).

U-8. `_edge_count_exact` and `_certify_window_vectorless`
- With +inf: delta = +inf and the shifts are +-inf. With nan, `max(nan, ...)` gave nan.
- The deciding lines are not shown (R-12).

U-9. Gaps (line 1640), isolation (1669-1678), S7 (1893, 1903, 1908)
- +inf gives infinite intervals. The visible comparisons are False or the code skips (`continue`).
- `merge_intervals` and `gap_records` are not shown.

U-10. S4 (1736-1779), `davis_kahan`, `labels_hook`
- With +inf: `eps_s3 > 0` is True, so rho and eps become +inf. In `davis_kahan` w' = +inf, gap = -inf, and the bound
  is None.
- With nan, `eps_s3 > 0` and `model_shift > 0` were False. The shift was then silently left out of rho, eps and s_DK:
  unsound if reachable. C-1 removes this.
- `labels_hook` already treats a non-number as +inf.

U-11. `degeneracy_counts`
- +inf gives JL = -inf, JU = +inf, so INCONCLUSIVE "non-finite level enclosure", the same as nan.
- 0: exact. Tiny: `add_up`.

U-12. Export, lines 2150-2154
- `_shift` is 0 for a non-finite eps_shift, so the exported `radius` array omits a +inf (formerly nan) shift.
  Meanwhile `radius_refers_to` says "declared model" (model_shift > 0), and `crossings._radii` prefers that array,
  documented as "including the model/lift shift".
- Unless code not shown (after 2154, or `level_interval`) checks S2's status or flags the dropped shift, a downstream
  interval for the declared model can be too narrow.
- Pre-existing, unchanged by this diff (GAP, R-13).

U-13. `crossings` (enclosure path)
- `shift > 0` adds +inf. A nan was dropped (unsound before).

U-14. `compose`
- `m_build` is +inf or 0 or tiny. Its use in Theorem 8 Step 4 is not shown. There is no visible underflow scan or
  float-environment probe (R-9, R-14).

U-15. `sweep.h1_norm_bound`
- With +inf: row = +inf, `row <= tri` is False, so the bound is the triangle bound. Same as nan.
- With 0: row = ||H1||_inf, which is correct since H1 is exactly 0 or exactly built.
- Tiny: `add_up`, sound.
- Separately, the step "Hermitian: ||.||_2 <= ||.||_inf" is applied to the stored H1. It needs that matrix to be
  exactly Hermitian, for example via `hermitian_part`, whose output is exactly Hermitian. Where H1 comes from is not
  shown (R-15, outside the changed part).

U-16. `variational`
- With +inf: `sigma > 0`, so the scan sees [inf]. Later lines are not shown. With nan, `sigma > 0` was False and any
  "if sigma > 0" guard dropped the shift.
- 0: exact.
- Tiny: scanned, so findings are non-empty and the interval is None.

U-17. `pyrochlore/spin_one`
- Asserts S2 CERTIFIED. With +inf and a finite target this cannot hold.
- `Fraction(0)` works.

U-18. Line 561
- A caller-supplied `bshift` is used unchecked (R-16).

-------------------------------------------------------------------------------
4 Attempts to break it
-------------------------------------------------------------------------------

B-1. Nan X with a finite normal rc, trying to reach a finite branch-(a) value. Blocked, because the guards are False
for nan.

B-2. All couplings 0 but H_spec != 0. Not possible under the builder description (R-6).

B-3. r_hat = c_hat = 0 with H_spec != 0 (every monomial underflows). The code correctly does not return 0 here; it
uses branch (b), a positive Delta, and then the scan.

B-4. A nan-to-inf transition from INCONCLUSIVE or FAILED to CERTIFIED. Found only with accuracy_target = +inf (U-5).
The resulting statement is true and vacuous.

B-5. A nan coupling. Then (d) is False, the value is +inf, and the exact test raises in `Fraction`. H_spec is
undefined (R-4).

B-6. A false FAILED from +inf. None is visible: `_missing_below` returns None, and the Hermiticity test passes.

B-7. A tiny Delta on the C-02 path without the scan. The visible decisive steps are directed (R-9).

B-8. A value change in the normal range. Only the all-zero specs change (their old values came from branch (b) and
were normal only for extreme m, F and L_max), and nan becomes +inf. Branch (a) is bit for bit unchanged.

B-9. Completeness of the open-condition list (section 5, I-6).

-------------------------------------------------------------------------------
5 Verdict
-------------------------------------------------------------------------------

I-1 (C-1, nan becomes +inf): AGREES-WITH-REMARKS (R-3, R-4, R-11, R-12). It is sound, and strictly safer than nan in
U-10, U-13 and U-16.

I-2 (C-2, all-zero gives 0): AGREES (R-6). The value 0 is exact on every state set, also with a structural leak.

I-3 (arithmetic model): AGREES-WITH-REMARKS (R-1).

I-4 (amplitude hypotheses, e_hat): AGREES.

I-5 (exact-test convention): AGREES-WITH-REMARKS (R-2).

I-6 (open conditions of H): AGREES-WITH-REMARKS. The list is complete for H on the code shown, with these additions:
- (i) Delta_builder = +inf, or 2 Delta overflowing, makes the necessary test vacuous for every departure. This is
  implicit in "below that threshold" but should be stated.
- (ii) Name both reference-free paths separately: D-02 (line 590) and "bitwise, matrix-free" above `reference_max_dim`
  (line 602).
- (iii) The sector path without a caller-supplied `H_full_ref` is not shown, so it cannot be checked.
- (iv) The float-environment probe is stated only for `certify`. `compose`, `variational` and `sweep` have the
  arithmetic hypothesis as an open condition as well (R-14).

I-7 (branch (c)): AGREES-WITH-REMARKS (R-7). A3' should also say that branch (b) maps nan to +inf, as the code does
(R-17).

I-8 (branch (d)): AGREES-WITH-REMARKS (R-5).

I-9 (overflow remark): AGREES-WITH-REMARKS (R-8).

I-10 (tiny Delta and INT-01): AGREES-WITH-REMARKS (R-9).

I-11 (consumers): GAP (R-13, pre-existing). Otherwise AGREES-WITH-REMARKS.

Overall: AGREES-WITH-REMARKS for the changed part. There is one pre-existing GAP in a consumer (R-13). It is neither
introduced nor fixed by this change.

Remarks:

R-1. State that the model applies to finite results. Overflow is handled by (c) and the overflow remark.

R-2. Define W. The K-versus-K^H test is equivalent to Hypothesis H only for a nonzero real scalar W and positive d_k.
Otherwise compare WK.

R-3. The soundness of the nan/inf handling in branch (b) and in `_builder_underflow_terms` assumes three things about
`fp`:
- `mul_up`, `add_up`, `div_up` and `up` return inf or nan, never a finite number, for an inf or nan operand;
- `umin_term` accepts inf and nan rather than raising;
- `up(inf)` is inf or nan.
These cannot be checked from the code shown.

R-4. For a nan or infinite coupling, H_spec is undefined and +inf bounds nothing. The library should reject non-finite
couplings at spec validation (not shown).

R-5. In (d), "Delta_builder >= B" is false, since B > 0. It should read "Delta_builder bounds both norms; in (d) it
equals them, 0".

R-6. (d) relies on H_spec consisting only of the terms' couplings, and on scalar couplings (array couplings would make
`c == 0` ambiguous).

R-7. rc = row*col overflowing while sqrt(row)*sqrt(col) is finite gives +inf. Loss of use, pre-existing.

R-8. X and E become +inf as soon as the upward count m sqrt2 geo overflows, before the scaling by u_min. That happens
far earlier than (F(1+u))^{L_max-1} overflowing. Write "at least when", or state the actual condition.

R-9. "Every statement that depends on it": whether S3, S4, S7 and S8 inherit S2's INCONCLUSIVE, whether the scan runs
for C-02 eigenvalue-only claims, and how `compose` uses a tiny `m_build` are not shown. On the visible S3, S7 and S8
paths the decisive operations are directed, so they are sound regardless. The round-to-nearest S4 steps (1744-1745,
`davis_kahan`) need the inheritance.

R-10. Delta = 0 with D = 0 gives up(0) at line 652. If that is 2^-1074, the result is a loss of use only.

R-11. With accuracy_target = +inf, C-1 can turn an INCONCLUSIVE S2 into a CERTIFIED one with an infinite radius. That
statement is true but vacuous. The doc's implicit "cannot become CERTIFIED" is not established without excluding a
target of +inf, either by validation or by checking `isfinite(eps_shift)` before CERTIFIED.

R-12. +inf changes the control flow in `_certify_lowest`, `_certify_window` and `_edge_count_exact` (probes at +-inf).
No visible line certifies from it. The status-deciding lines 890-903 and the rest of `_edge_count_exact` are not
shown.

R-13 (GAP, pre-existing). Line 2152 drops a non-finite shift from the exported `radius`, while the certificate says
the radii refer to the declared model. `crossings._radii` uses that array as "including the model/lift shift". Either
export +inf, or have `crossings` and `level_interval` require a finite shift or a CERTIFIED S2.

R-14. `compose`, `variational` and `sweep` call `_builder_shift` outside `certify`. The float-environment probe and
(for `compose` and `sweep`) the INT-01 scan are not shown there, so the arithmetic hypothesis and the tiny-Delta
handling are open conditions on those paths.

R-15 (outside the changed part). `sweep.h1_norm_bound` uses ||.||_2 <= ||.||_inf on the stored H1. That needs H1 to be
exactly Hermitian as stored, and where H1 comes from is not shown.

R-16. Line 561 uses a caller-supplied `bshift` without any check. This is an open condition of Theorem A4 on the
sector path and should be listed with the others.

R-17. Before C-1, every consumer guard of the form "Delta > 0" (`davis_kahan`, S4 line 1736, `crossings`,
`variational`) silently ignored a nan, which was unsound wherever reachable. After the change `_builder_shift` never
returns nan, but a nan can still reach these guards from line 652 or from a caller-supplied `bshift`. A defensive "not
(Delta >= 0) means +inf" at those guards, as `labels_hook` already does, would close this.
