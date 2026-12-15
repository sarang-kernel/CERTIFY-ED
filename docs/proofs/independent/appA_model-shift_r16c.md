# Independent re-derivation, fourth round: section 1 of appA_model-shift.md at ca46740

Fresh context, written from section 1 of `docs/proofs/appA_model-shift.md` at 835f3e9 and at ca46740 (the correction
of 2026-12-08 as first committed) and the code it names, without the proofs of section 2; not a human check.
UNVERIFIED (D-12). The text below is the re-derivation as written; what was done with each remark is in
`docs/proofs/VERDICTS.md` and in section 1 of `docs/proofs/appA_model-shift.md`.

Review of the amendment to section 1 (835f3e9 → HEAD)

Scope. The text from "The builder" through Theorem A5 is identical in both versions. The diff only appends material:
the Correction paragraph, Hypothesis H, Leak, and Lemmas A1′, A2′ and A3′.

Labels. The document uses "D-12" and "D-02" as its own tracking ids. The item labels D-1 to D-17 below are separate
from those.

1. Changed or added sentences

- D-1. Correction header and motivation. The original lemmas treat every rounding as relative. A monomial "below
  2⁻¹⁰⁷⁴" is built as 0. The halving in `hermitian_part` is inexact for a subnormal result. The old √(fl(r·c)) loses
  accuracy or becomes 0.
- D-2. Arithmetic model: fl(x∘y) = (x∘y)(1+δ) + η, with |δ| ≤ u, |η| ≤ u_min, and η = 0 for additions and subtractions.
- D-3. The probe runs in `certify`, and so in `sweep`. If it fails, every CERTIFIED statement except S6 becomes
  INCONCLUSIVE. In `compose` and `variational` the arithmetic model is an open condition.
- D-4. Stored local amplitudes are real or purely imaginary. Each component of a build product is one real product,
  rounded once. NumPy's complex multiply adds an exact ±0.
- D-5. Notation: u_min, F, ê, p_ij, and m (with n_terms counting couplings).
- D-6. Hypothesis H, how S1 tests it, the exact test convention, the necessary condition above `exact_max_dim`, and
  the list of open paths.
- D-7. Leak: a positive leak, at least 2⁻¹⁰⁷⁴, is reported even when the amplitude or its square underflows.
- D-8. Lemma A1′: the entrywise bound, at most m monomials per row and column, and the bounds on r and c from r̂ and ĉ.
- D-9. Lemma A2′.
- D-10. Lemma A3′: the bound B, the conditions on X and E, and Δ_builder bounding both norms.
- D-11. Branches (a) to (d) of `_builder_shift`.
- D-12. X and E are +∞ when the upward count exceeds the binary64 range, and then Δ_builder = +∞.
- D-13. `certify` and `check_model_fidelity` refuse a spec with a non-finite coupling. A nan then reaches
  `_builder_shift` only from overflow in the build.
- D-14. Theorem A4 holds in any range with this Δ_builder, and so do the listed uses.
- D-15. Branch (a) never gives a Δ below 2⁻⁹⁰⁰.
- D-16. A positive Δ below 2⁻⁹⁰⁰ is an INT-01 finding. S2, and S3, S4, S7 and S8 where dependent, are INCONCLUSIVE.
- D-17. `variational` scans the shift in the same way. `compose` does not.

2. Re-derivation, verdicts per item

**D-1: AGREES-WITH-REMARKS.**
- The three defects are real. The new branch (a) forms √ only when fl(r̂ĉ) ≥ `_NORMAL_MIN`.
- The phrase "a monomial below 2⁻¹⁰⁷⁴ is built as 0" is imprecise. See R-1.
- The original A1 to A3 still stand in the text, unmarked. See R-2.

**D-2: AGREES.**
- A subnormal sum or difference is exact under gradual underflow.
- For a product or quotient, |η| ≤ 2⁻¹⁰⁷⁵ = u_min.
- Square roots do not underflow for positive inputs.
- The usual δη = 0 is not stated, but it is not needed.

**D-3: GAP.**
- `fp.probe_float_environment` is not shown. Neither is its call in `certify`, nor the INCONCLUSIVE override with the
  S6 exception. All three are conditions.
- `sweep` does call `certify` (sweep.py 244).
- `sweep` also calls `_builder_shift(h1, states)` at line 222, outside `certify`. Whether the sweep's own between-grid
  conclusions are gated on the probe is not shown. See R-3.

**D-4: AGREES-WITH-REMARKS.**
- Real × complex promotes to complex with a +0 imaginary part. Each output component is then one rounded real product
  plus or minus an exact ±0. The same holds for a purely imaginary factor and for an FMA-contracted multiply.
- The bound needs the coupling c to be the first factor, t̂ = fl(⋯fl(c·f̂₁)⋯), so that an underflowed partial product
  is scaled only by later f̂'s, which are bounded by F. If `_apply_string` multiplies by c last, the additive error
  scales by |c|, and ê is not a bound.
- The order in `_apply_string` is not shown. This is a condition. See R-4.

**D-5: AGREES-WITH-REMARKS.**
- u_min = 2⁻¹⁰⁷⁵ is half of 2⁻¹⁰⁷⁴. Correct.
- The code bound F ≥ the stored moduli depends on `fp.modulus_up`, which is not shown.
- Python `max(F, nan)` keeps F, so a nan amplitude would be silently ignored. This is harmless for library spaces.
- That `spec.n_terms` counts couplings is a condition (not shown). See R-5.

**D-6: AGREES-WITH-REMARKS.**
- The exact test convention is correct. `is_hermitian_exact` checks (WK)_cr = conj((WK)_rc) for every stored (r, c),
  defaulting to 0 for an absent transpose.
- D⁻¹(WK)D⁻¹ = DKD⁻¹ when W = D². A congruence by a real positive diagonal preserves Hermiticity, so H_spec is
  Hermitian exactly when WK is.
- `exact_dense` uses d = √weights, which is consistent with this.
- Conditions:
  - `exact_matrix` stores no duplicate coordinates. The dict keeps only the last one.
  - Its weights are `LocalSpace.exact_weights()`.
  - It is exact for the given binary couplings.
- The necessary condition is correct as derived:
  - Under H, H_ref − H_refᴴ = E − Eᴴ, so its norm is ≤ 2‖E‖₂ ≤ 2Δ_builder. This uses only the H-free part of A3′, so
    it is not circular.
  - A component of an entry is ≤ the 2-norm.
  - The computed subtraction has only relative error: exact ≥ comp/(1+u) ≥ comp·(1−u)² ≥ low.
- "Taken one step down twice" describes two `mul_down` by (1−U), not two `nextafter` steps. See R-6.
- The code runs the test only when "audit_space" is in ev (certify.py 547). The mapping from that key to "the paths
  with a stored reference, not the caller-supplied one" is not shown. See R-7.
- "and sweep, which call `_builder_shift` without S1" is true only for h1. The grid-point specs pass through S1 via
  `certify`. See R-3.

**D-7: AGREES-WITH-REMARKS.**
- The claim rests entirely on `build_bitwise`, which is not shown. This includes the leak floor of 2⁻¹⁰⁷⁴ under
  underflow. It is a condition.
- `sweep` rejects leak > 0 (line 230). This is consistent.

**D-8: AGREES.** Re-derived as follows.
- With c first, e_k = e_{k−1}·f̂_k·(1+δ_k) + η_k, with |η_k| ≤ √2 u_min (two components).
- So |e_L| ≤ √2 u_min Σ_{k<L}(F(1+u))^k ≤ ê, and t̂ = t(1+θ_{2L}) + e in modulus.
- Summing p ≤ m terms with p − 1 relative-only additions gives γ_{m+2L−1}|H|_abs + (1 + γ_{m−1}) p ê.
- Σ_j p_ij ≤ m and Σ_i p_ij ≤ m hold because each monomial is a digit shift, hence injective. This follows from
  `shift_components` yielding (delta, amp).
- The bound r ≤ (r̂ + mê)/(1 − γ) needs `abs_matvec` to sum moduli of monomials, not of entries, with the same factor
  order and the same additive structure. That code is not shown. See R-4.

**D-9: AGREES-WITH-REMARKS.**
- Under H, H_spec_ij = (S_ij + conj S_ji)/2. One relative rounding of the sum plus at most u_min per component in the
  halving gives the stated bound, with (1+u)(1+γ_{m−1}) ≤ 1 + γ_m.
- The "at most 2m entries" count holds for columns as well as rows, and both are needed for the 1-norm.
- The stated relative term uses max(A_ij, A_ji). Row sums of the max can reach r + c, so A3′'s √(rc) for fl(Ĥ) does
  not follow from A2′ together with A3. It does follow from the stronger average form, γ_{m+2L}(A_ij + A_ji)/2, which
  also holds and has 2-norm ≤ ‖A‖₂ ≤ √(rc). Original A2 had the same weakness. See R-8.
- This also depends on `hermitian_part` computing (A + Aᴴ)/2, one sum then one halving. That code is not shown.
  Halving each term first would double the u_min term.

**D-10: AGREES.**
- The relative part is ≤ γ_{m+2L}√(rc), and √(rc) ≤ √(r̂+X)√(ĉ+X)/(1 − γ_{m+2L−1}).
- The additive part of H_ref − H_spec has row and column sums ≤ (1 + γ_{m−1})X.
- The additive part of fl(Ĥ) − H_spec has row and column sums ≤ (1 + γ_m)X + 2√2 m u_min ≤ E.
- In the code:
  - Fu ≥ F(1+u), since 1 + 2U is exact.
  - geo is upward.
  - X ≥ mê, given `umin_term`, which is UNVERIFIED per its own docstring.
  - g1 ≥ γ_{m+1}, and E is as stated.
  - `gamma(width)` raises unless width < 2⁵², so float(m) and (m+1)·U are exact.

**D-11: AGREES-WITH-REMARKS.**
- (a): fl(r̂ĉ) ≥ `_NORMAL_MIN` (value not shown) means no η in rc. With X ≤ u·min and E ≤ u²√(r̂ĉ), B ≤
  [γ_{m+2L}(1+u)/(1 − γ_{m+2L−1}) + u²]√(r̂ĉ). This lies well within γ_W/(1 − γ_W), since γ_W − γ_{m+2L} ≈ 2u. The
  remaining roundings rely on `_GUARD` (not shown) and on the 3.3.1 expression (not shown), "bit for bit".
- (b): g_up ≥ γ_W, G ≥ g_up/(1 − g_up), and the square roots are rounded once with one step up. Correct.
- (c): +∞ or nan → +∞. Correct.
- (d): the code also returns 0 for n == 0 and for n_terms == 0, which are not listed. See R-9.
- In (b) a nan "from a nan X or E" cannot occur, because `umin_term` returns inf for a non-finite count and inf·(1+g1)
  is inf. The guard is harmless.
- An overflow of a build product that does not show as an infinite fl(r̂ĉ) is not covered by (c). See R-10.

**D-12: AGREES-WITH-REMARKS.**
- If the exact count exceeds the range, the upward computation overflows. `umin_term` then gives inf, so X = E = +∞,
  and (a) is excluded because inf ≤ finite is false. (b) adds inf and returns +∞ without producing a nan.
- "At least when" is correct.
- The exception is (d), together with n == 0 and n_terms == 0, which return 0 before X is formed. See R-9.

**D-13: AGREES-WITH-REMARKS.**
- `check_model_fidelity` calls `spec.sha256()` first (line 534), and `canonical_json` uses allow_nan=False, so it
  raises.
- This needs `to_dict` to emit couplings as JSON numbers. Complex values must become number pairs, not strings. Not
  shown.
- The call in `certify` is not shown.
- "Refuse" means an exception, not a FAILED statement.
- `variational` calls `_builder_shift` (line 286) before `sha256` (line 288). It then raises anyway.
- `sweep`'s `_builder_shift(h1, ...)` is not shown to be guarded. A nan there yields +∞ through (c), so the outcome
  stays sound. See R-11.

**D-14: AGREES-WITH-REMARKS.**
- The triangle inequality gives A4 with any valid Δ_builder.
- "In any range" also requires the upper bound on max(‖D‖₁, ‖D‖_∞) from `matrix_difference` to be underflow-safe.
  Moduli of complex subnormals are involved. That code is not shown.
- The fl(Ĥ) path needs H.

**D-15: AGREES.**
- In (a), the minimum W is 3 (empty op string), so γ_W > 2⁻⁵².
- Δ ≥ ≈ γ_W·2⁻⁵¹¹ > 2⁻⁵⁶³ ≫ 2⁻⁹⁰⁰.
- Wording: it is fl(r̂ĉ), not r̂ĉ, that is ≥ 2⁻¹⁰²².
- Since (c) gives +∞ and (d) gives 0, a positive Δ_builder below 2⁻⁹⁰⁰ comes only from (b).

**D-16: GAP.**
- `UNDERFLOW_THRESHOLD = 2⁻⁹⁰⁰` and the semantics of `underflow_scan` are not shown.
- The scanned value is eps_shift. With an audit, eps_shift = up(e + model_shift), so a subnormal model_shift is not
  scanned on its own. This is sound only if model_shift reaches no rounding-to-nearest step except through eps_shift.
  Not shown.
- Code shown:
  - S2 (1473).
  - S3 for kinds lowest, window and all with enclosures (1510), and the window count without enclosures (1559).
  - S4 (1702).
  - S7 for kinds all and lowest with enclosures (1921).
  - S8 with enclosures (1990).
- Not shown: S3 for other kinds, S7 for window, and S5 and S6.
- The earlier branches (non-finite, FP_GUARD_RANGE) take precedence. Their status is not shown to be non-CERTIFIED.
- S2 still computes its result ("would otherwise be"). "Never reaches" should read "is never certified from". See R-12.

**D-17: AGREES-WITH-REMARKS.**
- `variational` scans sigma only under `underflow_check`, only for a non-"matrix" adapter, and only when sigma > 0,
  with no isfinite gate (lines 362–370). Whether `OperatorAdapter(SpecOperator)` has a kind other than "matrix" is not
  shown.
- Findings mark `VARIATIONAL_STATEMENT_IDS[:3]` INCONCLUSIVE.
- `compose` (lines 95–104) has no scan in the excerpt. Absence elsewhere in compose.py cannot be confirmed.

3. Meaning of the lemmas, and dropped hypotheses

- The texts of A1, A2, A3, A4 and A5 are unchanged.
- A1′ contains A1 as a special case.
- A2′ states Hypothesis H. The original A2 already needed H, since Ĥ − H_spec = (E + Eᴴ)/2 only if H_spec is
  Hermitian. This makes it explicit rather than adding a hypothesis.
- A3′ separates the H-free bound on H_ref from the bound on fl(Ĥ), which needs H.
- leak = 0 is kept.
- No hypothesis is silently dropped.
- The only drop is the unneeded upper direction of A1's (1 ± γ) bound for `abs_matvec`.
- Two incompatible definitions of Δ_builder now coexist: A3's, and the one returned by the code under A3′. See R-2.

Overall verdict: GAP. No ERROR was found in the mathematics. D-3 and D-16 need the unshown code paths, or a narrower
wording. The remaining items agree, with remarks.

Remarks

- R-1. A component of modulus ≤ 2⁻¹⁰⁷⁵ rounds to 0. A component in (2⁻¹⁰⁷⁵, 2⁻¹⁰⁷⁴) rounds to 2⁻¹⁰⁷⁴. Replace "below
  2⁻¹⁰⁷⁴ is built as 0" with "has an absolute error up to u_min per component".
- R-2. Mark A1 to A3 as superseded by A1′ to A3′, or restrict them to the case "no product underflows". Today A3
  defines Δ_builder := γ_W√(rc), but A4 is said to use the A3′ value.
- R-3. "The probe runs in `certify` (and so in `sweep`)" covers only the per-point certificates. The
  `_builder_shift(h1, states)` call at sweep.py 222 and any between-grid conclusion are not shown to be gated.
  Likewise, Hypothesis H is untested in `sweep` only for h1.
- R-4. A1′, ê, and the bounds on r̂ and ĉ assume that the coupling is the first factor, in both `_apply_string` and
  `SpecOperator.abs_matvec` / `abs_rmatvec`. Name both as conditions or show them.
- R-5. m relies on `spec.n_terms` counting couplings (certify.py 481). Not shown.
- R-6. In Hypothesis H, "taken one step down twice" should read "multiplied twice by (1 − u), rounding down", which is
  what line 524 does.
- R-7. S1 tests H only when "audit_space" is in ev (line 547). The claim that this matches the listed open paths
  depends on code that is not shown.
- R-8. State A2′, and A2, in the average form γ_{m+2L}(A_ij + A_ji)/2. The max form is true but does not give the
  √(rc) in A3′. Also state the column count (≤ 2m) for the u_min term.
- R-9. `_builder_shift` also returns 0 for n == 0 and for n_terms == 0 (line 478). List these with (d), and except
  them from "X and E +∞ ⇒ Δ_builder = +∞".
- R-10. Branch (c) catches overflow only through fl(r̂ĉ). If a build component overflows while the moduli computed in
  `abs_matvec` stay finite, H_ref − H_spec is unbounded but Δ_builder is finite. Either show that the two use
  identical products, or add the condition.
- R-11. The refusal of non-finite couplings is an exception. It depends on `to_dict` emitting numbers, and the call in
  `certify` is not shown. It does not cover `sweep`'s h1, where a nan still yields +∞.
- R-12. In D-16, say "eps_shift" (the scanned quantity) rather than Δ. Show that model_shift is not used elsewhere.
  List what happens for S3 kinds other than lowest, window and all, for S7 on window, and for S5 and S6. Say "is not
  certified" instead of "never reaches".
- R-13. The rounding proofs rest on `umin_term` and on the steps of `mul_up` and `div_up` across underflow and
  overflow. Both are self-declared UNVERIFIED (D-12 in the document's numbering). So the soundness of branch (b)
  inherits that status.
