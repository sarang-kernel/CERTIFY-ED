# Independent re-derivation: D-03_ozaki_draft (error-free residual and Gram products by integer splitting, Ozaki
scheme)

Not a human check. Written from the header, section 1 (Statement) and section 3 (code map) of
`docs/proofs/D-03_ozaki_draft.md`, the module `certify_ed/ozaki.py` at commit 8a60887 and the excerpted parts of
`certify_ed/enclosure.py`, `certify_ed/fp.py` and `certify_ed/precision.py` only; the author's proof (section 2) not
read; the comparison with it follows below once written. **UNVERIFIED (D-12).**

Throughout: u = 2⁻⁵³, F the binary64 numbers, γ_k = ku/(1 − ku), `ULP_MIN` = 2⁻¹⁰⁷⁴, `_GUARD` = 1 + 8u, and
`up`(x) = fl(x·`_GUARD`). The error model of the statement is assumed: the standard model for operations whose exact
result is normal or zero, fl(z) = z for z ∈ F in the whole range (normal and subnormal), and BLAS/CSR kernels that
evaluate each product entry as a sum of exact operand products by ×, + or FMA in any order.

## Proofs

**Lemma S0 (exponent).** `_exponent` (line 69) returns t with `amax` < 2^t. Proof: `np.frexp(a)` returns (f, e) with
a = f·2^e, ½ ≤ f < 1 for a > 0, so a < 2^e; for a = 0 the code returns 0 and max|a| = 0 < 1 = 2⁰. Hypotheses: a
finite and non-negative (guaranteed by `_check_finite` at lines 134, 150, 209, 238 and by the `np.abs`/`np.maximum`
reductions upstream). The value is exact (frexp is exact). **Agrees.**

**Lemma S1 (one slice step is exact).** Let r ∈ F with |r| < 2^{t} and s = t − pβ ≥ `MIN_UNIT` = −537, β ≥ 1, and let
m = rint(r·2^{−s}) (round to nearest even). Then (i) `np.ldexp(r, -s)` is exact whenever r·2^{−s} is representable;
(ii) m is an integer with |m| ≤ 2^{β}; (iii) x_p = 2^s·m ∈ F; (iv) r − x_p ∈ F, so the subtraction at line 121 is
exact.

Proof. For p = 1, |r| < 2^t = 2^{s+β}, so |r·2^{−s}| < 2^{β} and |m| ≤ |r·2^{−s}| + ½ < 2^β + ½, hence |m| ≤ 2^{β}.
For p ≥ 2, the previous step gives |r| ≤ ½·2^{s_{p−1}} = 2^{s+β−1} (Lemma S2 below), so again |m| ≤ 2^{β}. In all
cases m is an integer of at most β + 1 bits. Scaling: (H2) bounds |r| < 2^{481} and s ≥ −537 gives 2^{−s} ≤ 2^{537},
so |r·2^{−s}| < 2^{1018} < 2^{1024}: no overflow. If |r·2^{−s}| ≥ 2^{−1022} the scaling by a power of two is exact;
otherwise the scaled value, exact or rounded, is below 2^{−1022} < ½ and rint returns 0, which is also the nearest
integer to the exact r·2^{−s}. So line 118 yields the correct m either way. Then x_p = m·2^s: writing m = m′·2^j with
m′ odd and |m′| < 2^{53}, x_p = m′·2^{s+j} with s + j ≥ −1074 and |x_p| ≤ 2^{β+s} ≤ 2^{481}, so x_p ∈ F and the ldexp
at line 120 is exact. **This step needs the hypothesis s ≥ −537**, which is enforced at line 114 by the `active`
mask: inactive entries get m = 0 (line 119), hence x_p = 0, and r is unchanged. **Agrees, with the remark that the
code's comment "|m| ≤ 2^β" at line 118 is correct only because of the mask.**

**Lemma S2 (remainder shrinks; the subtraction is exact).** With m = rint(r·2^{−s}), |r·2^{−s} − m| ≤ ½, so
|r − x_p| ≤ ½·2^{s}. Exactness of the subtraction: if m = 0 then r − x_p = r ∈ F. Otherwise |r| ≥ 2^{s−1}. Let 2^e be
the spacing of F at r: for normal r with 2^E ≤ |r| < 2^{E+1} one has e = E − 52 and, from |r| < 2^{s+β} with β ≥ 1,
E ≤ s + β − 1 ≤ s + 52 for β ≤ 53, hence e ≥ s − 53; for subnormal r, e = −1074 and |r| < 2^{−1022} forces s < −1021,
so again e ≥ s − 53. If e ≥ s then r·2^{−s} is an integer and x_p = r, difference 0 ∈ F. If e < s then r and x_p are
both integer multiples of 2^e, so r − x_p = d·2^e with |d| ≤ 2^{s−1−e} ≤ 2^{52}: r − x_p ∈ F and the subtraction at
line 121 is exact, with no underflow issue since it is exact at the spacing of r. **Agrees.** Remark: the shrink
factor is 2^{−β} per step, so after K steps |r_K| ≤ 2^{t−Kβ−1}, which is the basis of "exhausted" and of the
remainder bounds.

**Lemma S3 (exact decomposition).** a = Σ_{p≤K} a_p + r_K exactly, by induction on Lemma S2 (each subtraction is
exact). When s_p < −537 no slice is formed, a_p = 0 and r_p = r_{p−1}; since s_p decreases with p, none is formed
later either. The code returns `out, units, r` (line 126) with this invariant. **Agrees.**

**β(L) and (H3).** `split_beta` (line 57) refuses L > 2²⁶ (line 60), computes c = ⌈log₂ L⌉ as
`(max(1,L)-1).bit_length()` and β = (53 − c)//2 (lines 62–63), refusing β < 1. Check: L·2^{2β} ≤ 2^{c}·2^{53−c} =
2^{53} since 2β ≤ 53 − c. And β is the largest such integer for the stated definition ⌊(53 − ⌈log₂L⌉)/2⌋; the
maximality claim is not used by any bound. For L = 1, c = 0 (bit_length of 0), β = 26. **Agrees.** Remark: for
L = 2²⁶, c = 26 and β = 13; L·2^{2β} = 2^{52} ≤ 2^{53}, one bit of slack.

**Lemma P (slice products are exact).** Let x_p have entries m·2^{σ}, |m| ≤ 2^{β} integer, with σ constant along the
summation index (columns of X: one σ per column; rows of H: one σ per row), and y_q likewise with unit τ. Then every
term of an inner product of length L is m m′·2^{σ+τ}, an integer of magnitude ≤ 2^{2β} times 2^{σ+τ}, and the sum
of L such terms is an integer of magnitude ≤ L·2^{2β} ≤ 2^{53} times 2^{σ+τ}. **Hypotheses needed**: (a) L ≤ the
value given to `split_beta` (n for the Gram, w for the residual); (b) σ + τ ≥ −1074, so that an integer multiple of
2^{σ+τ} of magnitude ≤ 2^{53+σ+τ} is in F at the low end; (b′) σ + τ + 53 < 1024, so that it is finite at the high
end — under (H2) and β ≥ 13, σ + τ + 53 ≤ 2(480 − 13) + 53 < 1024; (c) every **partial** sum in whatever order the
kernel uses is also an integer multiple of 2^{σ+τ} of magnitude ≤ 2^{53+σ+τ}, which holds because each partial sum is
a sub-sum of the same terms, bounded in modulus by Σ|terms| ≤ L·2^{2β+σ+τ}. Hence every ×, + and FMA in the kernel is
exact: the kernel returns the exact inner product. **Agrees**, under the error model's "no Strassen-type algorithm"
hypothesis, which the document states. Remark: (b) is the content of (H4); (b′) is a hypothesis I had to supply and
that section 1 does not state separately — see the comparison, where it turns out the author does state it in
Lemma P.

**Hypothesis (H4) as the code enforces it.** Two mechanisms. First, slices are only formed with σ ≥ −537 (line 114),
so any two formed units satisfy σ + τ ≥ −1074 automatically. Second, `_units_ok` (line 305) checks
min(units left) + min(units right) ≥ −1074 and the callers raise `NotApplicable` (lines 364, 412, 491). The second is
therefore redundant given the first, as the document says ("kept as a second guard"), and it is never triggered.
**Agrees-with-remarks**: the guard is dead code under the present MIN_UNIT, and the document is honest about this.
The real content of (H4) is the floor at line 114 plus the fact that entries below the floor stay in the remainder
and are bounded, not summed.

**Theorem G (Gram).** Claim: `ozaki_gram(X, Y)` returns G, E with |G_ab − (X^H Y)_ab| ≤ E_ab.

Proof. Write X = Σ_p X_p + R_X, Y = Σ_q Y_q + R_Y (Lemma S3, applied to real and imaginary parts with the shared
per-column exponent, `split_complex_columns` line 143; both parts use the same t = max of the two parts' maxima,
line 152, so Lemma S1's bound |r| < 2^t holds for each part). Set X_s := X − R_X = Σ_p X_p. Then

  X^H Y = Σ_{p,q} X_p^H Y_q + R_X^H Y + X_s^H R_Y,

by expanding (Σ X_p + R_X)^H(Σ Y_q + R_Y) and regrouping R_X^H Y_s + R_X^H R_Y = R_X^H Y. Each X_p^H Y_q is computed
as four real gemms (lines 377, 381–383); by Lemma P with L = n and β = β(n) (line 360), each gemm is **exact** (the
negation in the imaginary part is exact). The real part accumulates the terms via `_Sum2`; the imaginary part
likewise.

`_Sum2` (Lemma A). The class runs the cascaded TwoSum of Ogita–Rump–Oishi Algorithm 4.4: `s` is the running
floating-point sum, `c` accumulates the TwoSum errors (lines 274–278), `A` the sum of |t| (line 279). The bound
used is |v − Σt| ≤ u|Σt| + γ²_{T−1}Σ|t|. TwoSum is error-free for all finite inputs whose sum does not overflow, and
only additions occur, so gradual underflow does not weaken it. Converting to a bound in terms of the computed v:
from |v − S| ≤ u|S| + γ²A and |S| ≤ |v| + |v − S| one gets |v − S| ≤ (u|v| + γ²A)/(1 − u). The code's
floating-point realisation (line 288) is

  err = (|v|·(u(1 + 2u)) + A_c·coef)·`_GUARD` + 2·`ULP_MIN`,  coef = `sum2_coefficient`(T).

Direction check: u(1 + 2u) ≥ u/(1 − u) for u ≤ ½: correct, upward. `A_c` is a **computed** sum of non-negative
terms, so A ≤ A_c/(1 − γ_{T−1}); `sum2_coefficient` (line 292) returns up(up(g²)/(1 − γ(T))/(1 − u)) with
g = γ(T−1), which is ≥ γ²_{T−1}/((1 − γ_{T−1})(1 − u)) because γ(T) ≥ γ(T−1) makes 1 − γ(T) smaller and hence the
quotient larger: upward, correct. The extra /(1 − u) absorbs the rounding of the product A_c·coef. The
multiplications and additions forming `err` are covered by `_GUARD` = 1 + 8u, and the final +2·`ULP_MIN` covers the
underflow of the two products (each losing at most 2^{−1075} < `ULP_MIN`). `gamma(T)` raises when T·u ≥ ½, i.e.
T ≥ 2^{52}: unreachable here. **Agrees**, with the remark that T = 0 and T = 1 are handled by `max(int(T), 2)` at
line 295 (for T = 1 there is no TwoSum error and the bound is conservative; for T = 0, v = 0, A = 0 and
err = 2·ULP_MIN ≥ 0).

Remainder bound. `_remainder_gram` (line 328) returns

  (|R_X|ᵀ|Y| + |X_s|ᵀ|R_Y|)·(1 + γ_{n+3})·`_GUARD` + 2n·`ULP_MIN`

with moduli taken as |Re| + |Im| (line 300), which is ≥ |z| and computed with one rounding per entry. The exact
quantity |R_X^H Y + X_s^H R_Y| is bounded entrywise by (|R_X|ᵀ|Y| + |X_s|ᵀ|R_Y|)_ab. Its floating-point evaluation
of a non-negative expression satisfies computed ≥ exact·(1 − γ_{n+3}) − n·2^{−1074} (n products and n − 1 additions
per gemm, the moduli one rounding each, one final addition), so the exact value is ≤ computed·(1 + γ_{n+3})(1 + 8u)
+ 2n·`ULP_MIN` provided (1 − γ²_{n+3})(1 + 8u) ≥ 1, which holds to first order 8u − γ²_{n+3} > 0 for n ≤ 2²⁶. Note
`X_s` is computed as X − R_X at lines 334–335; **this subtraction is exact**: X − r_K = Σ_{p≤K} a_p, and each partial
sum X − r_j is representable by the induction of Lemma S2. **Agrees.**

Assembly for complex data: G = G_re + i·G_im (line 388, exact), and E = (E_re + E_im)·`_GUARD` (line 389), using
|z| ≤ |Re z| + |Im z| and one guarded addition. Then at line 394, E ← (E + remainder)·`_GUARD`. Both are upward. The
exhaustion test (line 392) checks all four splits. **Agrees.**

The second sentence of Theorem G — "when `exhausted`, E_ab = O(u|G_ab| + γ²_{T−1}Σ|terms|)" — is a statement about
the *form* of the bound, not an inequality to verify; it matches line 288 with T = `acc_re.T`. **Agrees-with-remarks**:
for complex data the sentence should read E_ab = O(u(|Re G_ab| + |Im G_ab|) + γ²(Σ|terms|_re + Σ|terms|_im)), since
line 389 adds the two parts' bounds. No bound is affected.

**Theorem R (residual).** Claim: `ozaki_residual(H, μ, X)` returns R̂, E with |R̂_ic − R_ic| ≤ E_ic, and
`upper[c]` ≥ ‖H x_c − μ_c x_c‖₂, `rel_bound[c]` ≥ `upper[c]`/‖x_c‖₂.

Proof of the entrywise bound. Split H by rows (`split_rows`, line 200; on the stored entries for sparse H, with one
exponent per row, line 217), X by columns (line 487) and μ by "columns" of the 1×k array (line 488, one exponent per
claimed value). Write H = H_s + R_H, X = X_s + R_X, μ = μ_s + r_μ. Then

  HX − X diag(μ) = [H_s X_s − X_s diag(μ_s)] + [H R_X + R_H X_s − X_s diag(r_μ) − R_X diag(μ)],

from H X = H_s X_s + H R_X + R_H X_s and X diag(μ) = X_s diag(μ_s) + X_s diag(r_μ) + R_X diag(μ). The first bracket
is Σ_{q,p} H_q X_p − Σ_{p,r} X_p diag(μ_r); each H_q X_p is exact by Lemma P with L = w (each row of H has at most w
stored entries) and β = β(w) (line 485); each (X_p)_ic(μ_r)_c is a single exact product (L = 1). For complex data the
four real matvecs at lines 513–518 carry the real/imaginary split, each exact by the same argument. The Sum2
accumulators (lines 505–506, 524, 527) give |v − Σ terms| ≤ e as in Lemma A, and for complex data
Eb = up(1)·(e_re + e_im) (line 529) uses |z| ≤ |Re| + |Im| with one guarded rounding — `up(1.0)` = 1 + 8u exactly.

Remainder: line 541 forms B = |H|_up·|R_X| + |R_H|·|X_s| + |X_s|·|r_μ| + |R_X|·|μ|, which bounds the modulus of the
second bracket entrywise (|H| from `fp.abs_up` is ≥ the exact moduli; the slice/remainder moduli are |Re| + |Im|).
Rounding of B: at most w products and w − 1 additions per matvec, the two elementwise products one each, three
additions, and one rounding per modulus for complex data: γ_{w+6} covers them, with `_GUARD`·`_GUARD` as margin.
Underflow: ≤ 2w + 2 products per entry, each losing ≤ 2^{−1075}, total ≤ (w+1)·`ULP_MIN` ≤ (2w+4)·`ULP_MIN`. Line
546 applies exactly this, line 547 adds it to Eb with one guarded rounding. **Agrees.** Hypotheses needed and
present: w ≤ 2²⁶ (line 485), n ≤ 2²⁶ (line 483), so γ(w+6) is defined.

Proof of `upper`. Lines 551–553: R_up = `norm2_upper`(R̂_c) ≥ ‖R̂_c‖₂, E_up = `norm2_upper`(E_c) ≥ ‖E_c‖₂,
upper = fl(R_up + E_up). Since |R̂ − R| ≤ E entrywise,
‖R_c‖₂ ≤ ‖R̂_c‖₂ + ‖R̂_c − R_c‖₂ ≤ R_up + E_up. **But `upper` is the round-to-nearest sum fl(R_up + E_up), which can
be strictly below the exact sum R_up + E_up by up to u·(R_up + E_up).** The comment at line 553 says "the rounding
of this sum is absorbed below", which is true for `rel` (line 555) but not for the stored `upper` itself. See
Findings F1. For complex R̂, `norm2_upper` is applied to a complex array; `fp.py` line 461 uses `_real_components`
= 2n in the underflow term, so the complex case is covered.

Proof of `rel_bound`. xl = `norm2_lower`(x_c) ≤ ‖x_c‖₂ (specification of `fp.norm2_lower`; 0 when it cannot resolve
or when the sum of squares overflows). Line 555: rel = fl(fl(upper/xl)·(1 + 4u)) + 2·`ULP_MIN` when xl > 0, else ∞.
Three roundings have to be undone: the addition of line 553, the division, and the multiplication by (1 + 4u). Each
undoes a factor (1 − u)⁻¹, so the requirement is (1 + 4u) ≥ (1 − u)⁻³ = 1 + 3u + 6u² + 10u³ + …, which **holds** with
room u − 6u² > 0. The +2·`ULP_MIN` covers a subnormal quotient or product. Hence

  ‖R_c‖₂/‖x_c‖₂ ≤ (R_up + E_up)/xl ≤ fl(fl(upper/xl)·(1 + 4u)) + 2·`ULP_MIN` = `rel_bound`[c],

and also `rel_bound`[c] ≥ `upper`[c]/‖x_c‖₂. **Agrees.** My first pass mis-stated the per-rounding factor as
(1 + 2u) instead of (1 − u)⁻¹ and concluded a shortfall; that was an error of mine, corrected here — see the
comparison and F2.

The last sentence of Theorem R — "E has no term in |H||X| + |X||μ| of first order in u; its leading term is u|R̂_ic|"
— is a qualitative statement about the *form* of the bound. It is true when `exhausted` (then E is the Sum2 bound
alone, line 288, whose first-order term is u|v|); when a remainder survives, line 541 does contain terms of the shape
|H||R_X|, but with |R_X| ≤ 2^{t−Kβ−1} rather than |X|. With `DEFAULT_MAX_SLICES` = 8 and β = β(w), the remainder is
≤ 2^{−8β} relative, which for w ≤ 2²⁶ (β = 13) is 2^{−104} — below u². For small `max_slices` this degrades; the
statement does not quantify `max_slices`. **Agrees-with-remarks** (a description, not a bound).

**Consequence.** `residual_report` (line 562) builds `ResidualReport(computed, upper, xnorm_lower, rel_bound,
est, R̂, E_up, True, OperatorAdapter(H), mu, X)`. The fields `enclose`/`_cluster_bound` read are:

* `rel_bound` → `radius` (enclosure line 711) and the merge test (line 720): needs `rel_bound[c]` ≥ ‖R_c‖/‖x_c‖.
  Theorem R provides it (established above).
* `upper` → `Rg_fro` = `norm2_upper`(upper[idx]) (line 636), used as a ‖R‖_F bound: needs upper[c] ≥ ‖R_c‖₂. Modulo
  F1.
* `R` → `residual_columns` (line 644), fed to `XR = Xg^H Rc` (line 645): the Theorem-2′ term needs
  ‖R̂_c − R_c‖₂ ≤ `E_norm`[c] = `norm2_upper`(E_c) ≥ ‖E_c‖₂ ≥ ‖R̂_c − R_c‖₂. **This is exactly the meaning the
  Consequence states, and it holds.**
* `rigorous = True`: justified if the above hold.
* `xnorm_lower` is carried but `_cluster_bound` does not read it; `rel_estimate` is used only when `rigorous` is
  False.

So Theorems 1, 2 and 2′ hold with this report **provided** `upper` is a genuine upper bound: the Consequence is
conditional on F1 alone. **Agrees-with-remarks.** Further remark: `_cluster_bound` calls `adapter.norm_upper()`
(line 637) on `OperatorAdapter(H)` built inside `residual_report` from the **summed** H (line 569), which is the
matrix the residuals refer to: consistent.

**Hypothesis checking by the code.** (H1): `_check_finite` at lines 134, 150, 209, 238 and line 470 for μ. (H2):
lines 137, 156, 218, 241 refuse t > 480, i.e. max|entry| ≥ 2^{480}; the message says "≥ 2^480" and the test is
t > 480, consistent since t is the smallest exponent with max < 2^t. (H3): `split_beta` line 60, line 483 for n.
(H4): the floor at line 114 plus `_units_ok` at lines 363, 411, 489–490. **Agrees-with-remarks**; see F4.

## Code

Line numbers refer to `certify_ed/ozaki.py` at 8a60887 unless marked `enclosure.py` or `fp.py`.

| object | lines | direction |
|---|---|---|
| β(L), refusal n or w > 2²⁶ | 57–66 (`split_beta`), 483 | exact integers; refusal |
| exponent t (Lemma S0) | 69–73 (`_exponent`) | exact (frexp) |
| MIN_UNIT floor of (H4) | 114 (`active`), 117 (`np.maximum`), 119 (`m` zeroed) | exact; keeps remainder |
| slice m, x_p, r (Lemmas S1–S3) | 118, 120, 121 | exact |
| column split | 129–140 (`split_columns`), 143–163 (`split_complex_columns`) | exact |
| shared exponent of Re/Im | 152 (`np.maximum` of the two maxima) | exact |
| row split (sparse stored entries) | 200–233; dense 234–250 | exact |
| (H2) refusals | 137–138, 156–157, 218–219, 241–242 | refusal |
| (H1) refusals | 76–79 (`_check_finite`), called 134, 150, 209, 238, 470 | refusal |
| Sum2 accumulation (Lemma A) | 269–280 (`add`), TwoSum 274–276 | exact transformation |
| Sum2 bound | 286–289 (`result`), 292–297 (`sum2_coefficient`) | upward |
| \|Re\| + \|Im\| ≥ \|z\| | 300–302 (`_abs_upper`) | upward (one rounding, guarded) |
| unit-pair second guard | 305–308 (`_units_ok`); raised 364–365, 412–413, 491–492 | refusal |
| Gram slice products (Lemma P) | 377, 381, 382, 383 | exact |
| Gram complex assembly | 388 (G), 389 (E) | upward |
| Gram remainder | 328–339 (`_remainder_gram`), applied 394 | upward |
| residual H·X slice products | 513, 515, 517, 518 | exact |
| residual μ terms | 521, 523 | exact |
| residual complex E assembly | 529 | upward |
| residual remainder B | 541–542, inflation 546, addition 547 | upward |
| `upper` = R_up + E_up | 551, 552, 553 | **round-to-nearest, see F1** |
| `rel_bound` | 550 (`xl`), 554–555 | upward (three roundings covered by (1 + 4u) ≥ (1 − u)⁻³) |
| report into Theorems 1/2/2′ | 562–577; `enclosure.enclose` 709, 711; `_cluster_bound` 636, 644, 647 | as default |

## Findings

**F1 (GAP, `upper` is not rounded outward).** Line 553 is `upper = R_up + E_up`, a plain binary64 addition, i.e.
round to nearest. The quantity it must bound is ‖R_c‖₂ ≤ R_up + E_up (exact real sum). When the exact sum is not a
binary64 number the stored `upper` can be **strictly below** R_up + E_up, by up to u(R_up + E_up). The step
"`upper[c]` ≥ ‖H x_c − μ_c x_c‖₂" is therefore not established by the accounting as written: the chain stops at the
exact sum and the last rounding is not undone.

Witness for the rounding itself (not for the statement): any pair a, b ∈ F with a + b strictly between two binary64
numbers and rounding downward, e.g. a = 1 + 2⁻⁵¹ and b = 2⁻⁵³, for which the exact sum needs 54 bits and
fl(a + b) = 1 + 2⁻⁵¹ < a + b. Whether an input inside (H1)–(H4) realises `upper[c]` < ‖R_c‖₂ is a separate question:
`norm2_upper` carries (1 + γ_{n+2})(1 + 8u) of multiplicative slack over the exact norm, which exceeds u for every
n ≥ 1, so a realised violation needs that slack to be fully consumed. The script searched for one in exact rationals
and found none (857 cases, 0 violations); the dedicated negative control that removes 2u from `upper` was detected 0
of 14 times, which is the quantitative confirmation that no tight case exists inside the hypotheses. So the
inequality is true in fact, through slack the statement does not invoke.

Repair: `upper = up(R_up + E_up)`, one `_GUARD`, as every other sum of two bounds in the package does (cf.
`enclosure.py` lines 622, 628, 641). Cost 8u relative. **Verdict for "`upper[c]` ≥ ‖…‖₂": GAP.**

**F2 (withdrawn; the (1 + 4u) of `rel_bound` is sufficient).** My first pass asserted that line 555 must satisfy
(1 + 4u) ≥ (1 + 2u)³ and was short by 4u². That accounting was wrong: undoing one round-to-nearest of a positive
quantity requires the factor (1 − u)⁻¹, not (1 + 2u). The three roundings to undo (line 553, the division, the
multiplication) need (1 + 4u) ≥ (1 − u)⁻³ = 1 + 3u + 6u² + 10u³ + …, and 1 + 4u exceeds this by u − 6u² − … > 0 for
u = 2⁻⁵³. The `+2·ULP_MIN` covers a subnormal quotient or product. The script found no violation of `rel_bound` in
857 cases, and the control that removes 4u was likewise not detected, consistent with the additional slack of
`norm2_lower`. **none** — the statement `rel_bound[c]` ≥ `upper[c]`/‖x_c‖₂ is established as written.

**F3 (observation, `exhausted` for a column that never forms a slice).** `Split.exhausted` (line 97) is
`not np.any(self.remainder)`. If a column's exponent t gives s₁ = t − β < −537, no slice is formed (line 114 masks
it) and `r` keeps the whole column. If **all** columns are in that state, `_slice_values` breaks at line 116 on
p = 1 with `out` empty, so `Split.slices` = [] and `Split.k` = 0; `min_unit` returns None (line 102), `_units_ok`
passes on an empty list (line 308), and `ozaki_gram` forms no products: `acc_re.T` = 0, G = 0, E the remainder bound
alone. Still **correct** (G = 0 and the remainder bound covers the whole product), but `GramResult.G` is silently
zero. Reachable input: X = [[2⁻⁶⁰⁰]] with n = 1 (β = 26, t = −599, s₁ = −625 < −537). The script exercises this and
reports no violation. **Observation, not a violation.**

**F4 (observation, the second guard `_units_ok` is unreachable).** With `MIN_UNIT` = −537 and the mask at line 114,
every formed unit is ≥ −537, so min + min ≥ −1074 = `MIN_UNIT_SUM` always: the branches at lines 364, 412, 491 are
dead. The document says so. If `MIN_UNIT` were lowered, the guard would still be correct, since min + min ≤ σ + τ
for every formed pair. The script's control "MIN_UNIT floor attained (flipped direction)" was detected 0 of 6, which
records that no input inside the hypotheses puts a unit below the floor — the clamp fires but is never violated.
**Observation.**

**F5 (the μ term in the same accumulator).** Line 521 adds −(x_r · m_r) to `acc_re`, an elementwise product: a single
term (L = 1), so Lemma P needs only σ + τ ≥ −1074 for that pair, guaranteed by line 114 and rechecked at line 490.
The count w in γ_{w+6} at line 546 also covers the two elementwise products of line 541 (w + 5 roundings ≤ w + 6).
**none.**

**F6 (observation, `rel_bound` is +∞ when `norm2_lower` returns 0).** Line 555 sets rel = ∞ for xl = 0, which
propagates to `radius` (enclosure line 711); `enclose` line 759 treats a non-finite radius as "encloses nothing":
safe. Reachable for x_c = 0 and for ‖x_c‖ ≳ 1.3·10¹⁵⁴ (`fp.norm2_lower` line 476 returns 0 on overflow). The run
reports such cases as observations (part of the 697 under N). **Observation.**

**F7 (observation, `residual_report` divides by a possibly zero or overflowing ‖X‖ for `rel_estimate`).** Line 575
computes `r.computed / np.linalg.norm(X, axis=0)` under `errstate`; a zero column gives nan, which reaches
`ResidualReport.rel_estimate`. Since `rigorous=True`, `enclose` (line 711) uses `rel_bound`, so no bound is
affected. **Observation.**

**F8 (`split_complex_columns` on a real input).** Line 149 builds `Ai` as zeros when A is not complex; the returned
imaginary `Split` has `remainder` = 0, `exhausted` True (line 98): correct, and `cplx` guards every use. **none.**

**F9 (`ozaki_residual` and a non-Hermitian or non-square H).** Line 479 refuses H.shape ≠ (n, n). Hermiticity is not
checked and is not needed for Theorem R; it is needed by Theorems 1/2/2′ downstream, where `enclose` checks it via
the adapter. **none.**

**F10 (observation, `max_slices` is not part of the hypotheses).** All four theorems hold for any `max_slices` ≥ 1
(the remainder path covers whatever is left), but the *claim* that the leading term is u|R̂| degrades silently for
small `max_slices`. Not a violation of an inequality. **Observation.**

**F11 (observation, overflow of ‖R_c‖ and of E is outside (H2)).** The run records 697 observations under N and 321
under E in which the exact ‖R_c‖² or the computed bound overflows binary64 while every entry stays below 2^{480}:
(H2) bounds the entries, not the norms, so a wide column of near-2^{480} entries can overflow the sum of squares.
`norm2_upper` then returns +∞ and `norm2_lower` returns 0, both safe directions. No bound is violated, but **(H2)
does not by itself imply that the norm-level quantities are finite**; the statement's "no overflow" intent needs
n·2^{960} < 2^{1024}, i.e. entries below 2^{480 − ⌈log₂ n⌉/2}. **Observation**, recorded because it is a hypothesis
the statement leaves implicit.

## Comparison with section 2 (read after the above)

**Lemmas S1–S3.** The author's S1 states the hypothesis as s ≥ −1074 with |r| < 2^{s+β}, i.e. in the form the
induction actually uses, where I stated it as s ≥ `MIN_UNIT` = −537 (the code's floor) and carried |r| < 2^t. The
two are the same statement with different bookkeeping; the author's is the better one, since −537 is a code constant
and −1074 is the arithmetic requirement. The author's treatment of the subnormal scaling is the argument I reached
in my second paragraph: if |r·2^{−s}| < 2^{−1022} then rint returns 0, which is the correct nearest integer anyway.
The author's |m| ≤ 2^β follows from |m| ≤ |r·2^{−s}| + ½ < 2^β + ½; my first pass gave a clumsier case split on
p = 1 versus p ≥ 2 and reached the same bound. **Same constants, same hypotheses.**

The author's S2 is the proof I converged on after an initial misstep: the spacing argument e ≥ s − 53, with the
subnormal case handled by e = −1074 and |r| < 2^{−1022} ⟹ s < −1021. My draft contained a visible correction of
itself at this point ("is **not** automatic ... The correct argument"); the author's version is clean and identical
in content. The author additionally notes that m = 0 gives r − x = r, which my σ-based argument covered implicitly.
**Agrees.**

The author's S3 states explicitly what my F3 observed: where s_p < −537 the slice is not formed, a_p = 0,
r_p = r_{p−1}, and since s_p decreases it is not formed later. So the degenerate zero-slice case is inside the
author's lemma, not an oversight; F3 is downgraded accordingly (it remains an observation about `GramResult.G` being
silently zero, which the lemma does not address). **Agrees.**

**Lemma P.** The author states four hypotheses: |m|, |m′| ≤ 2^β, L·2^{2β} ≤ 2⁵³, σ + τ ≥ −1074, and
**σ + τ + 53 < 1024**. The last is the no-overflow condition at the high end that section 1 does not state and that
I had to supply myself (my (b′)); the author both states it and discharges it, with (H2) and β ≥ 13 giving
σ + τ + 53 ≤ 2(480 − 13) + 53 < 1024. This is the one place where the author's Lemma P is strictly more complete
than my first pass, which asserted finiteness "under (H2)" without the arithmetic. The author also records the term
counts explicitly — L = w_i for H_q X_p, L = n for X_p^T Y_q, L = 1 for μ_c x_ic — which is the mapping I gave in
Theorem R. **Agrees; the author's statement is the better one.**

**Lemma A.** The author cites Ogita–Rump–Oishi Proposition 4.5 rather than re-deriving it, and then performs the
same conversion I did: |v − S| ≤ (u|v| + γ²A)/(1 − u) from |S| ≤ |v| + |v − S|. My first pass derived the
Σ|y_i| ≤ γ_{T−1}Σ|t| estimate by hand and asserted the result "is the standard one"; the author is explicit that the
proposition is cited, not re-proved, which is the honest formulation. Two details the author supplies that I did
not: (i) `sum2_coefficient` was checked exactly in rational arithmetic for T = 2 … 3000 and T = 10⁴, 10⁵, 10⁶ —
i.e. the inequality c_T ≥ γ²_{T−1}/((1 − γ_{T−1})(1 − u)) is verified numerically rather than proved for all T,
which is a residual gap in coverage that neither of us closes for arbitrary T (my own argument, that γ(T) ≥ γ(T−1)
shrinks the denominator, does establish it for all T in the valid range, so between us the point is covered — see
the verdict line for Lemma A); (ii) the author counts "four roundings" in `_Sum2.result` where I counted five or
six and said "within six"; 1 + 8u covers either count, and recounting the line (|v| is exact, so: two products, one
addition, one product by the guard) the author's four is right and my count was loose. **Agrees; one loose count
on my side.**

**Theorem G.** Identical decomposition X^H Y = X_s^H Y_s + X_s^H R_Y + R_X^H Y and identical use of Lemma P for the
four real gemms. The author's inflation argument for `_remainder_gram` is sharper than mine: where I wrote that
γ_{n+3} "covers n + 3 roundings" and left the guard as margin, the author gives the inequality that is actually
needed, (1 − γ²_{n+3})(1 + 8u)(1 − u)² ≥ 1, with its first-order form 6u − γ²_{n+3} > 0 for n ≤ 2²⁶. That is the
correct way to state it — the computed value is a lower bound on the exact one by (1 − γ), and restoring an upper
bound needs (1 + γ)(1 + 8u) ≥ (1 − γ)⁻¹ — and my version asserted the direction without the inequality. The author
does not mention the exactness of X_s = X − R_X at line 334; I proved it (the partial sums X − r_j are
representable). That is a small step the author's proof leaves implicit and my re-derivation supplies.
**Agrees; one step supplied on each side.**

**Theorem R, entrywise.** The author's bracketing is identical to mine, including the four remainder terms
|H||R_X| + |R_H||X_s| + |X_s||r_μ| + |R_X||μ| and the rounding count (w products, w − 1 additions per matvec, three
additions, one rounding per modulus), yielding γ_{w+6} and (1 + 8u)². The underflow count 2w + 2 products against
the code's (2w + 4)·2⁻¹⁰⁷⁴ matches. **Agrees, same constants.**

**Theorem R, norms — the decisive difference.** The author writes: "the sum, the division by `norm2_lower`(x_c) and
the product with 1 + 4u are covered exactly as in step 5 of `thm1_fp-accounting.md` (three roundings,
(1 + 4u) ≥ (1 − u)⁻³, + 2·2⁻¹⁰⁷⁴)". Two consequences.

First, my F2 was **wrong and is withdrawn**. I had written that each rounding to undo costs a factor (1 + 2u) and
concluded that (1 + 4u) falls short of (1 + 2u)³ = 1 + 6u + O(u²). The correct factor for undoing one
round-to-nearest of a positive quantity is (1 − u)⁻¹ = 1 + u + u² + …, so three roundings need
(1 − u)⁻³ = 1 + 3u + 6u² + 10u³ + …, and 1 + 4u exceeds that with margin u − 6u² > 0. The author's accounting is
correct and mine was not; the (1 + 2u) factor I used is the one for undoing a rounding *and* a relative error bound
together, and I applied it where only the rounding was at issue. The script's silence on `rel_bound` (0 violations
in 857 cases) and the non-detection of the −4u control are consistent with the author, and I had mis-read them as
evidence of slack rather than of correctness.

Second, the author's three roundings **are** the addition of line 553, the division, and the multiplication — that
is, the author's accounting covers the rounding of line 553 *inside the chain for `rel_bound`*. This is exactly what
the comment at line 553 says ("the rounding of this sum is absorbed below"), and it is right for `rel_bound`. But
the statement of Theorem R also asserts `upper[c]` ≥ ‖H x_c − μ_c x_c‖₂ for the **stored** `upper`, which is not
inside that chain and for which nothing undoes the rounding of line 553. The author's proof establishes
‖R_c‖₂ ≤ `norm2_upper`(R̂_c) + `norm2_upper`(E_c) — the exact sum — and then moves directly to the quotient. The
step from the exact sum to the stored binary64 `upper` is absent from the author's proof as it is absent from the
code. So **F1 survives the comparison unchanged**: it is a gap in the accounting for `upper` alone, and the author's
own text confirms that the rounding is accounted for only downstream, in `rel_bound`. The run's negative control on
`upper` (0 of 14 detected at −2u) shows the inequality is nevertheless true on every input tried, through the slack
of `norm2_upper`, which neither proof invokes.

**"What the theorems do not need."** The author's closing paragraph — no hypothesis on the producer, on BLAS
ordering or blocking, or on FMA, and the γ_n model used only for the remainder terms — matches the error model I
assumed and the structure of my Lemma P (any evaluation order). The remark that the remainder terms vanish when the
split is complete is the content of `exhausted` and of my F3/F10. **Agrees.**

**Hypotheses.** The author discharges (H2) and (H4) inside Lemma P and notes that `_units_ok` "checks it again on
the smallest units", i.e. acknowledges the second guard as redundant, as my F4 found. Neither the author's proof nor
mine states the implicit no-overflow condition at the *norm* level that my F11 records (n·2^{960} < 2^{1024}); the
author's σ + τ + 53 < 1024 covers the entrywise products only. **One hypothesis implicit on both sides.**

## Runs

`docs/proofs/independent/adversarial_D-03_ozaki_draft.py` at scale 1, seed 20261118, certify_ed 3.3.1.dev0,
Python 3.11.17, NumPy 2.4.4, SciPy 1.17.1, mpmath 1.4.1; code at 737cf8e; wall time 55.9 s.

| section | checked | observations | violations |
|---|---|---|---|
| S split identity (Lemmas S1–S3) | 909 | 0 | 0 |
| P slice products exact (Lemma P), dense gemm and sparse CSR matvec | 4162 | 0 | 0 |
| G Theorem G (`ozaki_gram`) | 1106 | 0 | 0 |
| R Theorem R entrywise (\|R̂ − R\| ≤ E) | 857 | 51 | 0 |
| N Theorem R norms (`upper`, `rel_bound`) | 857 | 697 | 0 |
| E `E_norm` ≥ ‖R̂_c − R_c‖₂ | 857 | 321 | 0 |
| C Consequence (`enclose` with `residual_report`) | 260 | 0 | 0 |

The 51 observations under R are `NotApplicable("operator entries of magnitude >= 2^480")`, i.e. the (H2) refusal
firing on the "mixed" generator: outside the hypotheses, correctly refused. The observations under N are of two
kinds: non-finite `rel_bound` when `norm2_lower` returns 0 (F6) and exact ‖R_c‖² overflowing binary64 on "wide" and
"big" cases (F11); those under E are non-finite `E_norm` from the same overflow. All are outside the no-overflow
intent of (H2) and none is a violation.

Negative controls (tight cases constructed: gram 14, residual 14, norms 14, `E_norm` 14):

| control | detected |
|---|---|
| G/E halved | 14 of 14 |
| G/E zeroed | 14 of 14 |
| R/E halved | 14 of 14 |
| R/E zeroed | 14 of 14 |
| N/`upper` halved | 14 of 14 |
| N/`rel_bound` halved | 14 of 14 |
| N/`upper` reduced by (1 − 2u) | 0 of 14 (informational, not counted) |
| N/`rel_bound` reduced by (1 − 4u) | 0 of 14 (informational, not counted) |
| E/`E_norm` zeroed | 14 of 14 |
| E/`E_norm` halved | 8 of 14 (informational, not counted) |
| A/`sum2_coefficient` halved | 9 of 9 |
| A/Sum2 bound without its u\|v\| term | 4 of 4 |
| S/\|m\| bound lowered to 2^(β−1) | 4 of 4 |
| S/remainder bound of Lemma S3 lowered to 2^(s_q−2) | 4 of 4 |
| S/MIN_UNIT floor attained (flipped direction) | 0 of 6 (informational, not counted) |

Last line of the run: `violations: 0; expectations not met: 0; wall time 55.9 s`; exit status 0.

Reading of the two non-detections that bear on the findings. The `upper` control at −2u is the quantitative form of
F1: `norm2_upper`'s slack (1 + γ_{n+2})(1 + 8u) exceeds 2u for every n ≥ 1, so no input inside the hypotheses makes
the inequality tight at the ulp level, and the missing outward rounding of line 553 cannot be realised as a
violation by any input the script can construct. That is why F1 is a GAP in the accounting and not an ERROR. The
`rel_bound` control at −4u is now read differently than in my first pass: it is not evidence that the (1 + 4u) is
short and rescued by `norm2_lower`, but simply the slack of `norm2_lower` on top of an accounting that is already
sufficient — see the withdrawal of F2.

## Verdict

**Lemmas S1–S3 (slices and remainder exact):** AGREES (same hypotheses and constants; the author states the slice
hypothesis as s ≥ −1074, which is the arithmetic requirement, where I used the code floor −537).
**Lemma P (slice products exact):** AGREES-WITH-REMARKS — the author additionally states and discharges the
high-end condition σ + τ + 53 < 1024, which section 1 does not state and which my first pass supplied only
informally; with it the lemma is complete.
**β(L), `split_beta`, (H3):** AGREES-WITH-REMARKS (maximality of β is stated and unused; one bit of slack at 2²⁶).
**Lemma A (`_Sum2`, `sum2_coefficient`):** AGREES-WITH-REMARKS — the author cites Proposition 4.5 rather than
re-deriving it and verifies c_T ≥ γ²_{T−1}/((1 − γ_{T−1})(1 − u)) numerically on a finite set of T; my argument
(γ(T) ≥ γ(T−1) shrinks the denominator) gives it for every T in range, so the point is covered between the two.
**Theorem G (Gram):** AGREES — identical decomposition and constants; the author's inflation inequality
(1 − γ²_{n+3})(1 + 8u)(1 − u)² ≥ 1 is sharper than my wording, and the exactness of X_s = X − R_X (line 334) is a
step my re-derivation supplies that the author leaves implicit.
**Theorem R, entrywise |R̂ − R| ≤ E:** AGREES (same brackets, same γ_{w+6}, same (2w + 4)·2⁻¹⁰⁷⁴).
**Theorem R, `upper[c]` ≥ ‖H x_c − μ_c x_c‖₂:** GAP — line 553 rounds to nearest and nothing undoes it for the
stored `upper`; the author's proof reaches the exact sum `norm2_upper`(R̂_c) + `norm2_upper`(E_c) and accounts for
that rounding only downstream in `rel_bound`. True in fact on every input tried (the −2u control was detected 0 of
14), through slack in `norm2_upper` that neither proof invokes. One `up` on line 553 repairs it.
**Theorem R, `rel_bound[c]` ≥ `upper[c]`/‖x_c‖₂:** AGREES — the author's (1 + 4u) ≥ (1 − u)⁻³ for three roundings is
correct; my first-pass F2 used (1 + 2u) per rounding instead of (1 − u)⁻¹ and is withdrawn.
**Consequence (`enclose`, `_cluster_bound` may use the report):** AGREES-WITH-REMARKS, conditional on F1 only;
`E_norm` carries exactly the meaning the Consequence states and that part is sound.
**Hypotheses (H1)–(H4) checked by the code:** AGREES-WITH-REMARKS (F4: the (H4) pair check is dead code under
`MIN_UNIT` = −537, as the author acknowledges; F11: neither proof states the norm-level no-overflow condition
n·2^{960} < 2^{1024}, which (H2) does not imply).

**Verdict: AGREES-WITH-REMARKS overall. After reading section 2, one of my two first-pass gaps is withdrawn (F2:
the (1 + 4u) of line 555 does cover its three roundings, since each costs (1 − u)⁻¹ and not (1 + 2u)); the other
stands (F1: the stored `upper` at line 553 is rounded to nearest and the author's accounting absorbs that rounding
only downstream in `rel_bound`), repaired by a single `up` on line 553. The error-free split, Lemma P — with the
author's high-end hypothesis σ + τ + 53 < 1024, which the statement omits — Lemma A, Theorem G and the entrywise
bound of Theorem R are sound with the stated constants; the run at scale 1 found 0 violations in 9008 checked cases
with every tight negative control detected. UNVERIFIED (D-12).**
Note of the author of the branch (2026-12-08): the GAP on the stored `upper` of Theorem R was corrected on the same day
(`fp.add_up` at `certify_ed/ozaki.py` line 553, test `tests/test_ozaki_upper.py`, whose single-line mutant restoring the
plain sum fails); the run recorded in `docs/proofs/runs/adversarial_D-03_ozaki_draft.txt` is of the corrected code (0
violations, every counted control detected). Second correction of the script (same day): its remainder check
skipped every column whose last unit equals `MIN_UNIT`, so the bound |r_K| ≤ 2^{s_q−1} of Lemma S3 at the last
formed slice q was not checked where later slices fall below the floor; the check now takes q from t and β (and
|r_K| < 2^t where no slice is formed), with a negative control that lowers the bound to 2^{s_q−2} (detected 4 of 4).
The rerun at 737cf8e has the same 9008 checks and 0 violations; the count in the verdict paragraph above, first
written as 8008, is the sum of the table.

## Re-derivation of the second resolution (2026-12-08)

Not a human check. Written from the current section 1 and the code of branch docs/d62-proofs only; the author's proof
of the resolution not read; the comparison follows below once written.

### Proofs

**Theorem R, stored `upper`.** Hypotheses (H1)–(H4) as stated; in addition the specifications of `fp.norm2_upper`
(`fp.py:451-456`: an upper bound on the exact 2-norm of the stored vector, for 1 ≤ n ≤ 2²⁶) and of `fp.add_up`
(`fp.py:135-137`: an upper bound on the exact a + b). Write R_c^exact := H x_c − μ_c x_c, R̂_c the stored residual
column, R_up := `norm2_upper`(R[:, c]) ≥ ‖R̂_c‖₂ and E_up := `norm2_upper`(E[:, c]) ≥ ‖E_c‖₂. Theorem R's entrywise
part gives |R̂_ic − R_ic^exact| ≤ E_ic, hence ‖R̂_c − R_c^exact‖₂ ≤ ‖E_c‖₂ ≤ E_up (the 2-norm is monotone in the
entrywise moduli and E ≥ 0). By the triangle inequality ‖R_c^exact‖₂ ≤ ‖R̂_c‖₂ + ‖R̂_c − R_c^exact‖₂ ≤ R_up + E_up,
an inequality between exact reals. The stored value is `add_up(R_up, E_up)` (`ozaki.py:553`), which by the `add_up`
specification is a binary64 number ≥ the exact sum. Chaining, `upper[c]` ≥ ‖H x_c − μ_c x_c‖₂. The last rounding is
undone; this is the repair F1 asked for, with one outward step rather than `up(·)`.

**Why `add_up` suffices, and where it is tight.** `add_up(a, b) = nextafter(fl(a + b), +∞)`. For non-negative finite
a, b, fl(a + b) is the nearest binary64 number to a + b, so fl(a + b) ≥ a + b or fl(a + b) < a + b with the next
number up at or above a + b; in both cases nextafter(fl(a + b), +∞) > a + b strictly, so `add_up` is never below the
exact sum. Edge cases inside (H1)–(H4): an overflowing sum gives ∞ (a valid, vacuous bound; the script counts a
non-finite bound as an observation); a = b = 0 gives 2⁻¹⁰⁷⁴ > 0; a subnormal sum is exact and the step adds 2⁻¹⁰⁷⁴.
No hypothesis beyond "R_up, E_up non-negative binary64, not nan" is needed, and `norm2_upper` produces such values.
This is now checked directly: section B3 of the script wraps `ozaki.norm2_upper`, captures the two values per column
and compares the stored `upper[c]` against their exact rational sum.

**`rel_bound`.** `ozaki.py:554-555`: `rel = where(xl > 0, upper/xl, ∞) * (1 + 4u) + 2·2⁻¹⁰⁷⁴` with
xl = `norm2_lower`(X[:, c]) ≤ ‖x_c‖₂ (`fp.py:464-467`). Two roundings must be undone: the division (factor (1 − u)
downward at worst, plus a possible η with |η| ≤ 2⁻¹⁰⁷⁵) and the multiplication by the exactly representable (1 + 4u)
(another (1 − u) and another η). The final addition of 2·2⁻¹⁰⁷⁴, itself rounded by at most (1 − u), more than covers
the two η terms, since 2·2⁻¹⁰⁷⁴(1 − u) > 2·2⁻¹⁰⁷⁵. Multiplicatively (1 + 4u)(1 − u)² > 1 + 2u − O(u²) > 1, so both
roundings are covered with about 2u to spare. Since xl ≤ ‖x_c‖₂, upper/xl ≥ upper/‖x_c‖₂, and the claim
`rel_bound[c]` ≥ `upper[c]`/‖x_c‖₂ follows. Hypotheses used and not stated: xl > 0 (the `where` returns ∞ otherwise,
a valid bound), `upper` finite and non-negative, xl finite — all given by (H1) and the specifications. Not
re-checked here: `norm2_lower` ≤ ‖x_c‖₂, taken from its docstring.

**`E_norm` and the consequence.** `residual_report` (`ozaki.py:562-577`) passes `r.E_norm` = E_up as
"‖R̂_c − R_c‖₂ ≤ E_norm[c]", which the proof above establishes. The run confirms that the report's `upper` and
`rel_bound` are bit-identical to those of `ozaki_residual` (section B2, 120 cases, 0 violations).

### Code

`ozaki.py:551` R_up per column; `ozaki.py:552` E_up per column (two groups of k calls, in this order — the capture
of section B3 relies on it); `ozaki.py:553` `upper = add_up(R_up, E_up)`, the changed line, previously a plain
`R_up + E_up`. `fp.py:135-137` gives `add_up` as `np.nextafter(np.add(a, b), +∞)`, one outward step. `ozaki.py:554-555`
forms `rel` with the (1 + 4u) factor and 2·ULP_MIN (`fp.py:44`, `fp.py:34`). `ozaki.py:559` returns them in the
`OzakiResidual`; `ozaki.py:576` passes them to the `ResidualReport`. The entrywise E is formed at `ozaki.py:524-548`,
its remainder term rounded up at `ozaki.py:546-547` and the `up(1.0)` guards at `ozaki.py:529` and `ozaki.py:547` —
all outward. Note that `ozaki.py` calls `norm2_upper` through the name imported into its own module namespace, so an
instrumenting wrapper must rebind `ozaki.norm2_upper`, not `fp.norm2_upper`.

### Comparison with section 2 (read after the above)

The author's closing chain is mine: ‖R_c‖₂ ≤ ‖R̂_c‖₂ + ‖R̂_c − R_c‖₂ ≤ `norm2_upper`(R̂_c) + `norm2_upper`(E_c),
followed by the observation that the stored `upper` is that sum, now rounded up by `add_up`, whence
`upper[c]` ≥ ‖R_c‖₂. The two derivations agree on the triangle-inequality step, on the use of the entrywise part to
pass from E to ‖E_c‖₂, and on which rounding had to be undone.

The author's `rel_bound` argument is by reference: "the sum, the division by `norm2_lower`(x_c) and the product with
1 + 4u are covered exactly as in step 5 of `thm1_fp-accounting.md` (three roundings, (1 + 4u) ≥ (1 − u)⁻³,
+ 2·2⁻¹⁰⁷⁴ for a subnormal quotient or product)". Mine counts two roundings after the sum, since the sum is now
rounded up by `add_up` and needs no share of the (1 + 4u); the author counts three, covering the sum's rounding as
well. (1 + 4u) ≥ (1 − u)⁻³ is true and is the stronger statement, so the author's accounting implies mine and leaves
one factor (1 − u) of further slack, consistent with my "about 2u to spare". I did not read step 5 of
`thm1_fp-accounting.md`, so the imported inequality is taken on the author's word; everything I state about
`rel_bound` is derived here from the code alone and does not depend on it.

The author's correction note describes F1 exactly as the earlier re-derivation raised it — "can give a value below
the exact sum of the two norm bounds and so is not established as an upper bound" — and records that no input was
found where the result fell below the exact residual norm, attributing that to the slack of `norm2_upper`. My
NC-B2 (0 of 60) is the quantitative form of the same observation. The author's regression test
(`tests/test_ozaki_upper.py`, norm bounds 1 and 2⁻⁵⁴, sum rounding to nearest down to 1) is the construction my B3
reaches by sampling skewed pairs; it is sharper than mine, and I would adopt it as the decisive case. No divergence.

### Runs

Section B at scale 1: B1 `upper` and `rel_bound`, 2282 checked, 209 observations, 0 violations; B2 `residual_report`,
120 checked, 0 observations, 0 violations; B3 `upper` against the exact rational sum of the two captured norm bounds,
1415 checked, 97 observations, 0 violations, 64 inexact-sum cases collected. Controls: NC-B3 (add_up replaced by the
plain sum, on inexact sums) detected 45 of 120 — the misses are cases where fl(R_up + E_up) rounds up rather than
down, or where the downward rounding is still above ‖R_c^exact‖₂ because of `norm2_upper`'s slack, so the inequality
has slack there and the control is informational for those cases, not ill-posed; NC-B2 (`upper` reduced by 2u)
detected 0 of 60 — `norm2_upper` carries (1 + γ_{n+2})(1 + 8u) over the exact norm, so no case tight against
‖R_c‖₂ exists inside (H1)–(H4): informational, and only a test that sets the norm bounds directly, as the author's
`tests/test_ozaki_upper.py` does, is decisive here; NC-B4 (`rel_bound`'s 2·ULP_MIN removed) detected 0 of 60 — the
(1 + 4u) factor alone covers the division outside the subnormal range, which these inputs do not reach, so
informational. Section B contributed 0 violations; the run's exit status 1 comes from section A.

### Findings

1. **F1 of the earlier re-derivation.** Resolved. The repair is `add_up` (`ozaki.py:553`) rather than the suggested
   `up(R_up + E_up)`; `add_up` is the tighter of the two (one ulp rather than 8u relative) and sound for the same
   reason, so the chain "`upper[c]` ≥ ‖H x_c − μ_c x_c‖₂" is established without appeal to the slack of
   `norm2_upper`. The author's correction note and regression test state the same repair and the same reason. None.
2. **Section B1.** 2282 exact-rational checks of `upper[c]` ≥ ‖R_c^exact‖₂ and of `rel_bound[c]`, with
   near-overflow, near-underflow and zero entries, real and complex, 0 violations, 209 observations (non-finite
   bounds and zero vectors). None.
3. **`rel_bound` at xl = 0 and at `upper` = ∞.** `ozaki.py:555` returns ∞ in both cases. Valid, vacuous, counted as
   observations. None.
4. **Slack remark (not a defect).** The code divides by xl ≤ ‖x_c‖₂ and multiplies by (1 + 4u); the author's
   accounting charges three roundings to (1 + 4u) ≥ (1 − u)⁻³ where only two now remain, so there is one further
   factor (1 − u) of slack beyond what I derived. The 2·ULP_MIN matters only at the subnormal edge, which these
   inputs did not reach (NC-B4 detected 0 of 60, informational). None.
5. **Control NC-B2 (`upper` reduced by 2u) detected 0 of 60, informational, not ill-posed.** It confirms the
   author's remark that no input was found below the exact residual norm before the repair. A decisive control must
   set the two norm bounds directly, as `tests/test_ozaki_upper.py` does (1 and 2⁻⁵⁴). None.
6. **Script defect found and corrected (not a defect of the package).** The first corrected run reported B3 as
   "checked 0; observations 900": the capture guard required 2k + 1 values where the wrapper sees exactly 2k (the k
   `norm2_lower` calls at `ozaki.py:550` go through a different function and are not captured), and the wrapper was
   installed on `fp.norm2_upper`, which `ozaki.py` does not consult. Both are corrected. None in the package.

### Verdict

- Theorem R, stored `upper[c]` ≥ ‖H x_c − μ_c x_c‖₂: **AGREES** — my proof gives it from the `add_up` and
  `norm2_upper` specifications alone, with no appeal to unstated slack, and agrees step for step with the author's
  closing chain; 2282 exact checks and 1415 direct checks against the exact sum, 0 violations. Earlier finding F1
  **RESOLVED**.
- Theorem R, `rel_bound[c]` ≥ `upper[c]`/‖x_c‖₂: **AGREES-WITH-REMARKS** — valid with about 2u and 2⁻¹⁰⁷³ of spare
  margin, and with one further factor (1 − u) under the author's three-rounding accounting; remark: the code divides
  by xl, a lower bound on ‖x_c‖₂, which the statement does not say, the hypotheses xl > 0 and `upper` finite are
  handled by the ∞ branches rather than stated, and the author's proof imports step 5 of `thm1_fp-accounting.md`,
  not re-derived here. Earlier finding **RESOLVED** (it did not concern `rel_bound`).
- Theorem R, `E_norm` as passed to the report: **AGREES-WITH-REMARKS** — consistent with the entrywise bound, which
  is not re-derived here.

**Verdict: AGREES overall; the earlier finding F1 is RESOLVED, the repair and its reason agree with the author's
correction note, and the resolved step is now checked directly against the exact sum of the two stored norm
bounds.** UNVERIFIED (D-12).
