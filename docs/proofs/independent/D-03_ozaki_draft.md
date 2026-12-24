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

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**Changed part 1: the sentence of section 3 on `rel_bound`.** The correction of 2026-12-08 now reads: "`rel_bound`
(line 555) is computed from that `upper` by the same formula (monotone roundings), so its value can grow by about a
unit in the last place" (before: "`rel_bound` is unchanged"). Two things must be checked: (a) that `rel_bound` is
still an upper bound on `upper[c]`/‖x_c‖₂ (Theorem R's claim), and (b) that the described change in its *value* —
growth by about one ulp, and no shrinkage — is what the code produces.

*(a) `rel_bound` is an upper bound.* Line 555 computes
`rel = where(xl > 0, upper/xl, inf) * (1 + 4*U) + 2*ULP_MIN`, with `xl[c] = norm2_lower(X[:,c])` ≤ ‖x_c‖₂ (the
specification of `norm2_lower`, lines 464–477: the computed norm scaled by (1 − γ_{n+2})/_GUARD minus an additive
underflow term, and 0 when the sum of squares overflowed). Let U_c := `upper[c]` ≥ ‖Hx_c − μ_c x_c‖₂ (part (b) of
Theorem R, which I take as given here; it is the other half of the same correction and is checked below under
`upper`). Let L_c := `xl[c]`, 0 < L_c ≤ ‖x_c‖₂. The exact target is T_c := U_c/‖x_c‖₂ ≤ U_c/L_c, since dividing by
a smaller positive denominator increases the quotient. The code forms q := fl(U_c/L_c) ≥ (U_c/L_c)(1 − u), then
fl(q·(1 + 4u)) ≥ q(1 + 4u)(1 − u) ≥ (U_c/L_c)(1 − u)(1 + 4u)(1 − u) ≥ (U_c/L_c)(1 + 4u − 2u − O(u²)) > U_c/L_c for
u = 2^-53 (indeed (1 − u)²(1 + 4u) = 1 + 2u − 7u² + 4u³ > 1). The constant 1 + 4u is exactly representable
(4u = 2^-51, needing 52 bits). The final `+ 2*ULP_MIN` adds 2^-1073 and costs one more rounding to nearest, whose
error is at most half an ulp of the result and is dominated by the 2 ULP_MIN added when the result is subnormal, and
by the 2u relative slack when it is normal — more carefully: if the result r = fl(a + 2^-1073) with a ≥ 0, then
r ≥ a + 2^-1073 − ulp(r)/2 ≥ a when r is normal and ulp(r)/2 ≤ r·u ≤ (a + 2^-1073)u, since the 2u relative slack
already established exceeds u; and when r is subnormal the addition is exact (both operands are multiples of
2^-1074). So `rel[c]` ≥ U_c/L_c ≥ T_c. The three required hypotheses are: L_c ≤ ‖x_c‖₂ (`norm2_lower`'s contract),
U_c ≥ the exact residual norm (Theorem R, part (b)), and L_c > 0 (otherwise the code returns +∞, which is an upper
bound vacuously). **Direction: upward throughout.** Established.

*(b) the described change in value.* At 33a1226 the code had `upper = R_up + E_up` (one rounding to nearest) and the
same line 555; now `upper = add_up(R_up, E_up) = nextafter(fl(R_up + E_up), +∞)`. Write a := fl(R_up + E_up) and
a⁺ := succ(a). Then `upper` grows from a to a⁺, exactly one ulp, for every c with R_up + E_up not exactly
representable **and also** when it is (nextafter steps unconditionally). So `upper` grows by exactly one ulp in every
case. The map v ↦ fl(fl(v/L)·(1 + 4u)) + 2^-1073 (with the roundings as written) is **monotone non-decreasing** in v:
each of division by a positive constant, rounding to nearest, multiplication by a positive constant, rounding to
nearest, addition of a positive constant and rounding to nearest is non-decreasing. Hence `rel_bound` cannot shrink,
and it can grow. How much? Since a⁺/a ≤ 1 + 2u (the relative step of one ulp is at most 2^-52 = 2u, attained just
above a power of two) and each rounding to nearest can add at most one further ulp of slack, the computed `rel`
changes by at most a couple of ulps; generically by 0 (when the extra 2u relative increase does not cross a rounding
boundary) or by 1 ulp. "About a unit in the last place" is therefore an accurate description of the upper end of the
change, and "can grow" (not "does grow") is the right modality: for many inputs `rel_bound` is bit-identical to
before. **The sentence is correct as written.** The replaced sentence ("`rel_bound` is unchanged") was false for the
inputs where the extra ulp in `upper` propagates: an exact instance is given in Findings (G1).

*What the sentence does not say, and need not.* It does not claim `rel_bound` is a *tight* bound; it is not (it
carries (1 + 4u), 2 ULP_MIN, and `norm2_lower`'s own slack). It does not claim monotonicity as a proved property; I
have proved it above and it is what makes "can grow" rather than "can change in either direction" the correct
statement. I checked that no step of line 555 is a subtraction or a `nextafter(..., -inf)`, which would break
monotonicity: it is not.

**Changed part 2: `upper` itself (the line the sentence refers to).** Though the change to `upper` was the subject of
the previous correction, the sentence under re-derivation depends on it, so I state what I need. Line 553:
`upper = add_up(R_up, E_up)` with R_up[c] = `norm2_upper(R[:,c])` ≥ ‖R̂_c‖₂ and E_up[c] = `norm2_upper(E[:,c])` ≥
‖E_c‖₂ ≥ ‖R̂_c − R_c‖₂ (entrywise |R̂ − R| ≤ E, hence the column 2-norms are ordered). The triangle inequality gives
‖R_c‖₂ ≤ ‖R̂_c‖₂ + ‖R̂_c − R_c‖₂ ≤ R_up[c] + E_up[c], and `add_up` (Lemma N upward) returns ≥ that exact sum. So
U_c ≥ ‖Hx_c − μ_c x_c‖₂. Had the sum been rounded to nearest, the result could be strictly below R_up + E_up: the
document's own test case (R_up = 1, E_up = 2^-54) is exactly such a pair — fl(1 + 2^-54) = 1 < 1 + 2^-54 — and then
no proof of U_c ≥ ‖R_c‖₂ is available from these two bounds alone. **Direction: upward.** Established.

**Changed part 3: the functions and constants newly named in the code mapping.**

*`enclosure._cluster_bound` (604–664).* D-03's "Consequence" says Theorems 1, 2 and 2′ (`enclose`, `_cluster_bound`)
use only `upper`, `rel_bound`, the stored residual columns and `E_norm`, with `E_norm[c]` ≥ ‖R̂_c − R_c‖₂. Checking
against the code: `_cluster_bound` reads `res.upper[idx]` at line 636 (into `Rg_fro` through `norm2_upper`),
`res.residual_columns(idx, Xg)` at 644, and `res.E_norm[idx]` at 647 (into `Rerr`). It does **not** read `rel_bound`
(that is `enclose`'s Theorem-1 radius). So the consumption is exactly as the Consequence says, with `rel_bound` used
by `enclose` and `upper`, the columns and `E_norm` by `_cluster_bound`. The meanings assumed: `upper[c]` an upper
bound on the exact residual norm (used at 636 to build ‖R‖_F ≤ ‖(‖r_1‖, …, ‖r_g‖)‖₂ via `norm2_upper` of the vector
of per-column bounds — correct, since the Frobenius norm of R restricted to the cluster columns is the 2-norm of the
vector of column norms, and `norm2_upper` of a vector of upper bounds is an upper bound on the 2-norm of the vector
of true column norms because the 2-norm is monotone in each non-negative component); `E_norm[c]` an upper bound on
‖R̂_c − R_c‖₂ (used at 647–648 as `xnorm * Rerr` ≥ ‖X‖₂‖R_c − R‖_F). Both are what Theorem R provides.
**Direction:** every line inside `up(...)` with additive ULP_MIN terms at 628, 641, 649, 654 — upward. The one
downward-rounded quantity is none here (`sub_up` at 653 for the spread is upward, correct for a quantity that enters
the numerator). Agrees as a consumer of D-03's outputs.

*`fp.U` 34, `fp._GUARD` 35, `fp.ULP_MIN` 44.* As in E-07's section: u = 2^-53 is the binary64 unit roundoff for
round to nearest; 1 + 8u = 1 + 2^-50 is exactly representable and `up` absorbs up to six roundings on a non-negative
quantity; 2^-1074 is the smallest positive binary64 number and equals 2u_min. All exact powers of two (and 1 + 2^-50).
Used in `ozaki_residual` at 529, 546, 547, 555 (`U`, `_GUARD`, `ULP_MIN`) and inside `up`. **Direction:** relative
guard upward, ULP_MIN additive outward. Agrees.

*`fp._real_components(v)` (412–413).* Returns 2·v.size for a complex array and v.size otherwise. Used by
`norm2_upper`/`norm2_lower` to size `norm_underflow_term`: the number of **real** squarings performed when the 2-norm
of a complex vector is computed as the root of a sum of Re² + Im². The count is exact (not a bound to be rounded);
the assumption it encodes is that each complex entry contributes two real squares, which matches how a complex 2-norm
is formed. **Direction:** a count, over-counting would be safe; here it is exact. Agrees.

*`fp.check_guard_range(n, w, where)` (88–93).* Raises `GuardRangeError` when n or w exceeds `GUARD_RANGE_MAX` = 2^26.
D-03's hypothesis (H3) is n ≤ 2^26 and w ≤ 2^26; `ozaki_residual` enforces n ≤ 2^26 itself at 483–484
(`MAX_TERMS = 2^26`, `NotApplicable`), and `norm2_upper`/`norm2_lower` call `check_guard_range` at 459 and 470 before
computing anything. So the guard range of the norm helpers and (H3) coincide at 2^26. The comparison is `int(val) >
GUARD_RANGE_MAX`, so n = 2^26 exactly is **accepted** — matching "n ≤ 2²⁶" in (H3). **Direction:** a refusal, the
safe side. Agrees.

*`fp.gamma(n)` (95–100).* γ_n = nu/(1 − nu), computed with two roundings to nearest and a guard that raises for
nu ≥ 1/2. **Not** an outward bound in itself. In `ozaki_residual` it appears at line 546 as
`B * (1.0 + gamma(w + 6)) * _GUARD * _GUARD`: the two `_GUARD` factors (each ≥ 1 + 8u, together ≥ 1 + 16u − O(u²))
must cover `gamma`'s own two roundings (≤ 2u relative, and the subtraction 1 − nu is exact by Sterbenz when
nu ∈ [1/2, 2], which holds since nu < 1/2 is enforced, so in fact one rounding: nu itself may round, 1 − nu is exact,
the quotient rounds — two roundings), the rounding of 1 + γ, and the three multiplications of line 546, which is five
or six roundings against 16u of guard. Ample. **Direction:** to nearest in `gamma`, outward in the caller.
Agrees-with-remarks (the constant is nominal; the caller supplies the direction).

*`fp.modulus_up(z)` (267–316).* The function whose Lemma M gives m ≥ |z| for finite binary64 components. D-03 uses it
through `abs_up(Hc)` at line 496 (`absH`), as the 2026-11-18 correction records. What Theorem R assumes of it is
exactly Lemma M (i): absH ≥ |H| entrywise. The code path for a complex sparse H is `abs_up` → `modulus_up(A.data)`;
for real data `abs(A)`, exact. The documented edges are: ∞ for a finite z within a relative 12u of Ω (Lemma M (iii)),
which propagates to an infinite B and an infinite E, which the callers must treat as no bound; nan only from a nan
component. **Direction: upward.** Agrees. The remark that `modulus_up` is not a lower bound does not bite here:
`absH` appears only in the non-negative product `absH @ RXa` at line 541, which enters B additively.

*`fp.norm2_lower(v)` (464–477).* Returns max(0, s(1 − γ_{n+2})/_GUARD − norm_underflow_term(_real_components(v)))
with s = fl(‖v‖) from `np.linalg.norm`, and 0 when s is not finite. Three things to check. (i) The relative
correction: the standard-model analysis of a computed 2-norm gives s ≥ ‖v‖(1 − γ_{n+2})(1 − 8u)-ish, i.e.
s/((1 + γ_{n+2})(1 + 8u)) ≤ ‖v‖ — the code instead multiplies s by (1 − γ_{n+2})/_GUARD, and since
(1 − γ)/(1 + 8u) ≤ 1/((1 + γ)(1 + 8u)) is **false** in general (1 − γ ≤ 1/(1 + γ) is true: (1 − γ)(1 + γ) =
1 − γ² ≤ 1), we have (1 − γ_{n+2})/_GUARD ≤ 1/((1 + γ_{n+2})(1 + 8u)), so the code's factor is at most the
mathematically required one. Downward, correct. (ii) The additive underflow term is **subtracted**, downward,
correct. (iii) The overflow case returns 0.0 rather than ∞ (lines 472–476), which is a valid lower bound and, as the
comment records, avoids a spurious tiny radius; the price is `rel_bound` = +∞ (line 555's `where(xl > 0, ...)`),
which is an upper bound vacuously. **Direction: downward.** Agrees. This is the denominator of `rel_bound`, so
downward is the direction the changed sentence needs.

*`fp.up(x)` (232–234).* `float(x)*_GUARD + 0.0`: one rounding on the product by the exact 1 + 8u; for x ≥ 0 the
result is ≥ x(1 + 8u)(1 − u) ≥ x(1 + 6u). The `+ 0.0` normalises −0.0 to +0.0. **Direction: upward for non-negative
x; it is NOT an upper bound for negative x** (multiplying a negative number by 1 + 8u makes it more negative). Every
use in `ozaki_residual` (529, 547) and in `_cluster_bound` is on a non-negative quantity, so the hypothesis holds.
Agrees-with-remarks (the hypothesis x ≥ 0 is in the docstring and must be honoured; see Findings G3).

*`precision.binary64` (592–681).* Converts data to binary64 exactly or refuses with `PrecisionError`. D-03's "Error
model" assumes binary64 arithmetic throughout and the slices are "error-free for binary64 data only" (the comment at
line 463). The function returns the object unchanged when it is already binary64 (line 612 for sparse, 644–645 for
dense), converts narrower floating data exactly (float16/float32 → float64 is exact, every value representable), and
refuses or checks integer data (`_exact_ints`, every value a binary64 number). Byte order is normalised for sparse
(610–611). **Direction:** exact or refusal. Agrees. What matters for D-03 is that no value is *changed* by the
conversion; widening a narrower binary format to binary64 is exact, and an integer that is not a binary64 number is
refused rather than rounded.

*`precision.claimed_reals(values)` (707–718).* `np.array(values, dtype=float)` plus the rule that a claimed value
whose imaginary part is not finite becomes nan. `ozaki_residual` calls it at line 462 on `mu`. The property D-03
needs is that μ is a vector of binary64 reals, so that `split_columns(mu[None,:], ...)` splits exactly and the
products x·m_r at line 521 are exact. A complex input has its real part taken (with NumPy's `ComplexWarning`), which
is exact; a value with non-finite imaginary part becomes nan, which `_check_finite(mu)` at line 470 then rejects.
**Direction:** exact, with a refusal for non-finite. Agrees. Remark: the conversion silently discards a *finite*
imaginary part; for a Hermitian claim that is the intended reading, and the callers' `check_values` is documented as
running first.

*`precision.is_narrow_float(dtype)` (95–101).* True for float16, float32, complex64. Used by `fro_upper` (486) and
`abs_up` (384) to widen before summing. The predicate is exact (a dtype test). Agrees.

*`precision.needs_summing(a)` (464–472).* True exactly when `summed` would copy: a CSR/CSC/BSR/COO not flagged
canonical, or a DIA with a repeated offset. The flag `has_canonical_format` is **trusted** (as scipy trusts it); the
docstring says so. This is a hypothesis, not a theorem: a caller that sets the flag on a matrix with duplicates
defeats the summing. Within the hypotheses (scipy's own invariant) it is correct. Agrees-with-remarks.

*`precision.require_binary64(a, what)` (103–113).* Raises `PrecisionError` when floating data that are not binary64
reach a step whose bounds count binary64 arithmetic; integers and booleans pass (numpy converts them exactly against
binary64 data); an object without a dtype passes. This is the fail-closed guard that makes D-03's error model
(binary64 everywhere) checkable rather than assumed. **Direction:** refusal. Agrees. Remark: "objects without a dtype
pass" means the guard is not total; it is a guard against the specific failure of a missed conversion in an entry
point, which is what it claims.

*`precision.summed(a, what)` (475–549).* Returns `a` unchanged when `needs_summing` is false, else a canonical copy
of the same format, class and index dtypes in which each position holds the correctly rounded exact sum of its stored
values (exact for integers). `ozaki_residual` applies it at line 464 (`summed(binary64(H, "operator"), "operator")`)
— in that order, so narrower data are widened **before** summing, which is required (summing in a narrow precision
would round in that precision; `summed` itself refuses narrower data at line 501). The sums are formed by
`_group_sums`/`_exact_real_sums`, documented as correctly rounded exact sums per position, each real part on its own.
**Direction:** one rounding per position for binary64 data, exact for integers; the result is the matrix every
later step of the call sees, so the moduli, the norms and the products all refer to the same matrix. Agrees. This is
exactly the invariant D-03's Theorem R needs so that `absH` at line 496 bounds the entries of the matrix whose
products are formed at 513.

### Code

`certify_ed/ozaki.py`, `ozaki_residual` at 83b6907:

* inputs normalised: `claimed_reals(mu)` 462, `binary64(X, "eigenvectors")` 463, `summed(binary64(H, "operator"),
  "operator")` 464 (widen then sum — the required order).
* hypotheses: `_check_finite(mu)` 470, (H3) n ≤ 2^26 at 483–484, (H4) `_units_ok` at 489–492 with `NotApplicable`.
* β and the splits: `split_beta(max(w,1))` 485, `split_rows` 486, `split_complex_columns` 487, `split_columns(mu)`
  488.
* |H| for the remainder bound: `absH = abs_up(Hc)` 496 (the 2026-11-18 correction; `np.abs` before).
* slice products, exact: 513, 515, 517, 518 (H·X) and 521, 523 (the μ terms, "one exact product per entry").
* Sum2 results and the complex combination: 524–532, with `Eb = up(1.0)*(e_re + e_im)` at 529 (upward).
* remainder bound B: 541–542 (the four non-negative terms), 546
  `B = B*(1.0 + gamma(w + 6))*_GUARD*_GUARD + (2*w + 4)*ULP_MIN` — relative guard for the γ-rounding and the three
  additions, additive ULP_MIN for the at most 2w + 2 products per entry that may underflow (the code adds 2w + 4,
  slack of two), and `Eb = up(1.0)*(Eb + B)` at 547 (upward).
* per-column norms: `R_up = norm2_upper(R[:,c])` 551, `E_up = norm2_upper(E[:,c])` 552 (both upward),
  `xl = norm2_lower(X[:,c])` 550 (downward).
* **the line the changed sentence refers to**: `upper = add_up(R_up, E_up)` 553 (upward; `R_up + E_up` to nearest
  before the 2026-12-08 correction), and `rel = where(xl > 0, upper/xl, inf)*(1 + 4*U) + 2*ULP_MIN` 555.
* returned: `OzakiResidual(R, E, upper, xl, rel, E_up, computed, info)` 559 — `upper` and `rel` in the third and
  fifth positions, `E_up` as `E_norm` in the sixth, consumed by `enclosure._cluster_bound` at 636 (`res.upper[idx]`),
  644 (`res.residual_columns`) and 647 (`res.E_norm[idx]`).

Newly named helpers, by line: `enclosure._cluster_bound` 604–664 (reads at 636, 644, 647); `fp.U` 34, `fp.ULP_MIN`
44, `fp._GUARD` 35, `fp._real_components` 412–413, `fp.check_guard_range` 88–93 (called at `norm2_upper` 459 and
`norm2_lower` 470), `fp.gamma` 95–100 (used at ozaki 546 and inside `norm2_upper` 461 / `norm2_lower` 477),
`fp.modulus_up` 267–316 (through `abs_up` 370–397, called at ozaki 496), `fp.norm2_lower` 464–477 (ozaki 550),
`fp.up` 232–234 (ozaki 529, 547); `precision.binary64` 592–681 (ozaki 463, 464), `precision.claimed_reals` 707–718
(ozaki 462), `precision.is_narrow_float` 95–101 (through `fro_upper` 486 and `abs_up` 384),
`precision.needs_summing` 464–472 (through `summed` 498 and `abs_up` 383), `precision.require_binary64` 103–113
(`summed` 501), `precision.summed` 475–549 (ozaki 464).

### Findings

**G1 (the replaced sentence was false; the new one is correct).** The old section-3 text said "`rel_bound` is
unchanged" by the move from `R_up + E_up` to `add_up(R_up, E_up)`. Exact counterexample, in the arithmetic of line
555 alone (so no run of `ozaki_residual` is needed to exhibit it; it is a counterexample to the *old sentence*, not
to any bound). Take R_up = 1.0, E_up = 2^-54, xl = 1.0. Then:
old `upper` = fl(1 + 2^-54) = 1.0 (ties to even: 1 + 2^-54 is exactly halfway between 1 and 1 + 2^-52, and 1 has the
even significand), new `upper` = succ(1.0) = 1 + 2^-52. Then
old `rel` = fl(fl(fl(1.0/1.0)·(1 + 4u)) + 2^-1073) = fl(fl(1·(1 + 2^-51)) + 2^-1073) = 1 + 2^-51 (exact, then the
addition of 2^-1073 rounds back to 1 + 2^-51);
new `rel` = fl(fl(fl((1 + 2^-52)/1.0)·(1 + 2^-51)) + 2^-1073). The exact product (1 + 2^-52)(1 + 2^-51) =
1 + 2^-51 + 2^-52 + 2^-103, which lies strictly between the binary64 numbers 1 + 2^-51 + 2^-52 and
1 + 2^-51 + 2^-52 + 2^-52, so it rounds to nearest to 1 + 2^-51 + 2^-52 = 1 + 3·2^-52; the final addition of 2^-1073
rounds back. So new `rel` = 1 + 3·2^-52 ≠ 1 + 2·2^-52 = old `rel`: a growth of exactly one ulp. The new sentence
("can grow by about a unit in the last place") is confirmed on this instance, and the old one is refuted.

**G2 (the direction is one-sided, as the sentence implies).** The map of line 555 is monotone non-decreasing in
`upper` (division by a positive L, rounding to nearest, multiplication by a positive constant, rounding, addition of a
positive constant, rounding — each non-decreasing). Since `add_up` only ever increases `upper` (by exactly one ulp),
`rel_bound` can only grow or stay equal. **No input exists** inside the hypotheses for which `rel_bound` shrinks. I
looked for one at the edges: `upper` crossing a binade boundary (`upper` = Ω with succ = +∞ gives `rel` = +∞ ≥ the
old value — growth, not shrinkage); `upper` subnormal (succ adds 2^-1074, the division by L ≥ 2^-1074 and the rest
are still monotone); `xl` = 0 (both old and new give +∞). none.

**G3 (remark, `up` on a negative argument).** `fp.up` (232–234) multiplies by 1 + 8u, which moves a **negative**
argument away from zero, i.e. **down**, not up. Exact instance: `up(-1.0)` = −(1 + 2^-50), which is strictly below
−1. No line of `ozaki_residual` passes a negative value (529 and 547 take sums of non-negative error terms; 546's B
is a sum of products of moduli), and `_cluster_bound`'s uses are on norms and the non-negative δ. So the hypothesis
"non-negative computed quantity" of the docstring holds everywhere D-03 uses it. Reported because the mapping lists
`fp.up` among the functions the statements rely on, and its contract carries this hypothesis.

**G4 (remark, `gamma` is nominal, not outward).** `fp.gamma(n)` rounds to nearest (one rounding in nu when n·2^-53
is not exact, the subtraction 1 − nu exact by Sterbenz since nu < 1/2, one rounding in the quotient), so the returned
value can be below the exact γ_n. Exact instance: n = 3·2^50, nu = 0.375 exactly, 1 − nu = 0.625 exactly, and
0.375/0.625 = 0.6, which is not a binary64 number and rounds to nearest; the rounded value is 0.59999999999999997779…
= 0x1.3333333333333p-1, **below** 0.6. At line 546 the deficit is covered by the two `_GUARD` factors (≥ 16u
relative against a deficit of at most u relative in γ and the three multiplications). No violation inside the
hypotheses; the remark is that the direction is supplied by the caller, not by the constant.

**G5 (observation, outside the hypotheses, on `_real_components` and complex norms).** `norm2_upper`/`norm2_lower`
size their underflow term with `_real_components(v)` = 2·size for complex v, which presumes the complex 2-norm is
formed as a sum of 2n real squares. `np.linalg.norm` on a complex vector is documented to compute
√(Σ|v_i|²); whether the implementation forms Re² + Im² (2n squarings) or a complex modulus per entry is not fixed by
NumPy's contract. If an implementation used a per-entry `hypot`, the number of underflowing squarings would be n, not
2n, and the term would be an over-count — still safe. If it used an entry modulus that is not an upper bound, the
relative analysis of `norm2_upper` would need the modulus's own error, which is not counted. This is a hypothesis of
the norm helpers, not of D-03's changed sentence, and it is not stated in the lines I was given. Reported as an
observation; it does not bear on the direction of `rel_bound`.

**G6 (nothing found against the changed sentence).** No input inside (H1)–(H4) was found for which `rel_bound` fails
to be an upper bound on `upper[c]`/‖x_c‖₂, or for which the description "can grow by about a unit in the last place"
is wrong. **none.**

### Verdict

Changed part 1 (the sentence on `rel_bound`: computed from the stored `upper` by the same formula with monotone
roundings, value can grow by about one ulp): AGREES — the formula is monotone, the growth is at most about one ulp
and never a shrinkage, and `rel_bound` remains an upper bound on `upper[c]`/‖x_c‖₂; the replaced sentence was false
(G1).
Changed part 2 (`enclosure._cluster_bound` as the named consumer): AGREES — it reads `upper`, the residual columns
and `E_norm` with exactly the meanings Theorem R provides, at lines 636, 644, 647.
Changed part 3a (`fp.U`, `fp._GUARD`, `fp.ULP_MIN`): AGREES.
Changed part 3b (`fp._real_components`): AGREES-WITH-REMARKS — an exact count under the assumption that a complex
2-norm is formed from 2n real squares (G5).
Changed part 3c (`fp.check_guard_range`): AGREES — the boundary 2^26 is accepted, matching (H3)'s "≤ 2²⁶".
Changed part 3d (`fp.gamma`): AGREES-WITH-REMARKS — nominal, rounded to nearest; the caller supplies the direction
(G4).
Changed part 3e (`fp.modulus_up`): AGREES — Lemma M (i) is what Theorem R assumes of it, and it is used only in
non-negative products.
Changed part 3f (`fp.norm2_lower`): AGREES — relative factor (1 − γ_{n+2})/_GUARD ≤ 1/((1 + γ_{n+2})(1 + 8u)),
additive term subtracted, 0 on overflow.
Changed part 3g (`fp.up`): AGREES-WITH-REMARKS — upward for non-negative arguments only (G3).
Changed part 3h (`precision.binary64`, `is_narrow_float`, `require_binary64`): AGREES — exact conversion or refusal.
Changed part 3i (`precision.needs_summing`, `precision.summed`): AGREES-WITH-REMARKS — correct given scipy's
`has_canonical_format` invariant, which is trusted rather than checked.
Changed part 3j (`precision.claimed_reals`): AGREES — exact real part, non-finite imaginary part refused downstream.
**Verdict: AGREES-WITH-REMARKS.**

## Re-derivation of the constants named after the last re-derivation (content and mapped functions at b1e3e76)

Not a human check. Written from the changed parts, the current statement, the code mapping and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

The only change of the content since the last independent re-derivation is in the last paragraph of section 3: the
list of functions and module-level constants the statements and the proof rely on now also names
`fp.GUARD_RANGE_MAX`. Nothing else changed. This section re-derives which statements use that constant, through
which helper, and whether its value is what they assume.

### Proofs

**Which statements use `fp.GUARD_RANGE_MAX`, through which helper.** `GUARD_RANGE_MAX` (line 61) is used in
exactly one place in the supplied code: `fp.check_guard_range` (lines 88-92), which raises `GuardRangeError` when
`n` or `w` exceeds it. `check_guard_range` is itself named in the last paragraph of section 3 as one of the
functions the statements rely on. The statement that reaches it is **hypothesis (H3)**: "n ≤ 2²⁶ and w ≤ 2²⁶ (the
range of finding L-3)". (H3) is listed under "Hypotheses (checked by the code, `NotApplicable` otherwise)", so
(H3) is a *checked* hypothesis, and `check_guard_range` is the check. Through (H3), the constant reaches both
**Theorem G** and **Theorem R**, each of which is stated "under (H1)–(H4)", and through the Consequence it reaches
Theorems 1, 2 and 2′ as consumers of `ozaki.residual_report`.

**The contract `GUARD_RANGE_MAX` must satisfy.** (H3) states the numeric bounds n ≤ 2²⁶ and w ≤ 2²⁶. The code is
to refuse (raise, so that the caller reports `NotApplicable`) every input outside the hypothesis. The contract is
therefore an **equality**, not an inequality in one direction only:

**(GR) `check_guard_range(n, w)` must raise for every (n, w) with n > 2²⁶ or w > 2²⁶, and must not raise for any
(n, w) with n ≤ 2²⁶ and w ≤ 2²⁶.**

The first half is soundness: if the check let through an input with n > 2²⁶, Theorems G and R would be applied
outside (H3) and their conclusions would not be established. The second half is applicability: if the check
rejected an input satisfying (H3), the theorems would simply not be used there — no bound would be violated, but
the document's claim that (H3) is "the range of finding L-3" and that the code checks exactly it would be wrong.

*Hypotheses needed.* n and w are nonnegative integers (sizes of a matrix and a row count of nonzeros); they are
passed as Python ints or NumPy integers; `int(val)` at line 91 is exact for both and for a Python float with an
integral value. The comparison `int(val) > GUARD_RANGE_MAX` at line 91 compares a Python int with a Python float.

*Proof that the value satisfies (GR).* `GUARD_RANGE_MAX = 2 ** 26` (line 61). In Python, `2 ** 26` with two int
operands evaluates to the **int** 67108864, not a float — Python's `**` on two ints yields an int. So
`GUARD_RANGE_MAX` is exactly the integer 2²⁶ = 67108864, and the comparison at line 91 is an exact int-to-int
comparison with no conversion and no rounding. Hence:

- for n = 67108864 = 2²⁶, `int(n) > GUARD_RANGE_MAX` is `67108864 > 67108864` = False: no raise. Correct — (H3)
  admits n = 2²⁶ (it says "n ≤ 2²⁶").
- for n = 67108865 = 2²⁶ + 1, the comparison is True: raise. Correct — (H3) excludes it.
- the same for w, by the loop at line 90 over both names.
- `val is not None` at line 91 means an omitted argument is not checked; a caller that passes only `n` leaves `w`
  unchecked. This matches the signature's defaults (`n=None, w=None`) and the statement, which does not require
  both to be supplied at every call site.

So (GR) holds **exactly at the boundary in both directions**: the check raises on exactly the complement of (H3).
**The value is what the statements assume**, with no slack and no gap, because the constant is an exact integer
and the comparison is exact. This is the cleanest of the three constants in this round.

*Why exactness matters here, and the counterfactual.* Had `GUARD_RANGE_MAX` been written `2.0 ** 26` (a float),
it would still be exactly 67108864.0 — 2²⁶ is far inside binary64's exactly-representable integers (up to 2⁵³) —
and the mixed int/float comparison at line 91 would still be exact, since CPython compares int with float
exactly, not by converting the int to float. So the value is robust to that spelling. The spelling would only
matter for a threshold above 2⁵³, where an int literal and a float literal diverge; 2²⁶ is nowhere near that.
I note this because the *other* two constants in this round are floats where representability had to be checked;
here it needs no check.

*Where (H3) is used in the theorems, and whether 2²⁶ is the right number.* The document says (H3) is "the range of
finding L-3". Finding L-3 is not reproduced in the material supplied for this leg, so **I cannot prove that 2²⁶ is
the right threshold for the underlying accounting** — only that the code enforces exactly the threshold the
statement names. The chain is: the statement names 2²⁶; the constant is 2²⁶; the check is exact. Whether 2²⁶ is
in turn justified by L-3 is a hypothesis this leg must name and cannot discharge. I name it: **(L-3) the slice and
summation accounting of Theorems G and R is valid for every n ≤ 2²⁶ and w ≤ 2²⁶.**

*Interaction with (H4) and the γ constants.* (H4) requires slice units s ≥ −537 so that s + s′ ≥ −1074. (H3)'s
role is different: it bounds the **number of terms** in a summation, which is what the γ_m and γ̇_m constants of
the Sum2 accounting depend on. For the γ accounting to be usable, the document's standing requirement of the form
m·u < 1 (so that γ_m = mu/(1 − mu) is finite and positive) must hold at m roughly n or w plus a small constant.
With n ≤ 2²⁶ and u = 2⁻⁵³, we get n·u ≤ 2²⁶⁻⁵³ = 2⁻²⁷, comfortably below 1, and even
(w + 6)u ≤ (2²⁶ + 6)·2⁻⁵³ < 2⁻²⁶ ≪ 1/2. So 2²⁶ is **more than sufficient** for every γ constant named in the
document (γ_{w+1}, γ̇_{w+2}, γ_{w+6}) to be well defined and small. Indeed any threshold up to about 2⁵¹ would
keep m·u < 1/2. **The constant is conservative by roughly 2²⁵ relative to what the γ accounting alone needs**;
the binding reason for 2²⁶ must lie elsewhere (in L-3), which is consistent with the document attributing it to
L-3 rather than to the γ bounds.

*Edges.* n = 0 and w = 0: not raised (0 ≤ 2²⁶), correct. Negative n (not meaningful but representable): not
raised, since −1 > 2²⁶ is False; (H3) as written says "n ≤ 2²⁶", which −1 satisfies, so the check is faithful to
the statement. A non-integral float such as n = 2²⁶ + 0.5: `int(val)` truncates towards zero to 2²⁶, which is not
> 2²⁶, so no raise — the check would admit a non-integral size just above the threshold. This is an **observation
about input outside the hypotheses** (n is an integer by hypothesis), not a violation.

**Statements re-checked.** Theorem G: stated under (H1)–(H4); (H3) is enforced exactly by the constant; the
theorem's own bound E_ab is unaffected by the constant's value except through the well-definedness of the γ
terms, which holds with margin as shown. Theorem R: identically. The Consequence (Theorems 1, 2, 2′ consuming
`upper`, `rel_bound`, `E_norm`): uses the constant only through (H3) of Theorems G and R; unaffected. The two
Corrections (complex moduli, and the `fp.add_up` rounding of `upper` at line 553): neither touches
`GUARD_RANGE_MAX`.

### Code

- `certify_ed/fp.py` line 61: `GUARD_RANGE_MAX = 2 ** 26` — the constant. Both operands are Python ints, so the
  value is the exact int 67108864; no binary64 representability question arises.
- `certify_ed/fp.py` lines 88-92: `def check_guard_range(n=None, w=None, where="")`, docstring at line 89
  ("Raise GuardRangeError when n or w exceeds GUARD_RANGE_MAX"), the loop at line 90 over `(("n", n), ("w", w))`,
  and the test at line 91 `if val is not None and int(val) > GUARD_RANGE_MAX:` raising at line 92. Direction:
  this is a **refusal**, not a numeric bound, so "the safe direction" means raising on a superset of the
  complement of (H3); the code raises on exactly that complement, which is safe and tight.
- `certify_ed/ozaki.py`: the mapping table of section 3 lists `split_beta` line 57 against "β(L), (H3)". That is
  the site where (H3) is consumed in the construction; the supplied material does not include the body of
  `ozaki.py`, so **the call site of `check_guard_range` inside `ozaki.py` could not be shown with a line
  number**. The mapping of the constant to its definition and its sole consumer in `fp.py` — the changed part —
  is complete.

### Findings

1. **No counterexample to (GR).** The check raises for exactly {n > 2²⁶} ∪ {w > 2²⁶} among integer inputs, with
   the boundary n = w = 2²⁶ admitted, matching "n ≤ 2²⁶ and w ≤ 2²⁶" exactly. Both halves verified at the
   boundary: n = 67108864 admitted, n = 67108865 refused. **none.**
2. **A non-integral argument just above the threshold is admitted.** Exact example: `check_guard_range(n=2**26 +
   0.5)` does not raise, because `int(67108864.5)` truncates to 67108864. Inputs with non-integral n are outside
   the hypotheses (n is a matrix dimension), so this is reported as an **observation**, not a violation. A caller
   passing a float size would be admitted at a value exceeding 2²⁶; if any call site can do so, a check that the
   argument is integral would close it.
3. **`None` arguments are skipped.** Exact example: `check_guard_range(n=2**30)` raises, but
   `check_guard_range(w=2**30)` called as `check_guard_range(2**30)` binds to `n` and raises, while
   `check_guard_range(where="x")` checks nothing. A call site that forgets to pass `w` silently leaves (H3)'s
   second half unchecked. Whether every call site passes both is not visible from the supplied material.
   **Observation**, not a violation of the constant's contract.
4. **The value's justification is inherited, not proved here.** 2²⁶ is attributed to "finding L-3", which was not
   supplied. This leg establishes that the code enforces the number the statement names; it does not establish
   that the number is the right one for the underlying accounting. Named as hypothesis (L-3) above. The γ
   accounting of the document is satisfied with a margin of about 2²⁵, so the constant is conservative for that
   purpose. **Observation.**
5. **No slack, no rounding, no direction to get wrong.** Unlike the float constants of the other two documents,
   this one enters no arithmetic; there is nothing to round outward. **none.**

### Verdict

- `fp.GUARD_RANGE_MAX` (value 2²⁶ = 67108864, line 61; consumer `check_guard_range`, lines 88-92):
  **AGREES** — the constant is the exact integer the statement names, the comparison that uses it is exact, and
  the check raises on exactly the complement of (H3), boundary included.
- Hypothesis (H3) as checked by the code: **AGREES** — enforced exactly, in the safe direction (refusal).
- Theorem G, Theorem R, the Consequence: **AGREES-WITH-REMARKS** — unaffected by the change; (H3) holds with
  ample margin for every γ constant the document names, and the only remark is that the numeric value 2²⁶ is
  inherited from finding L-3, which this leg names as a hypothesis rather than discharges.

**Verdict: AGREES — `fp.GUARD_RANGE_MAX` has exactly the value (H3) assumes, the check built on it is exact at
the boundary in both directions, and no statement of D-03 is affected other than by that exact enforcement; the
only remarks are the inherited justification of 2²⁶ from finding L-3 and two observations about inputs outside
the hypotheses (non-integral or omitted arguments).**

## Further re-derivation of the changes of review round 17b: the changed passages (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg. The changed passages of D-03 are: (i) the error model, which now names gradual underflow in the
kernel threads (no flush-to-zero, no denormals-are-zero) as a hypothesis and records that `fp.float_env_record` probes
the interpreter thread only; (ii) (H4), which now says the unit-pair check is *stricter* than (H4) and why; (iii)
Lemma A, which now counts three products and two additions in `_Sum2.result`, states (1 − u)⁵(1 + 8u) ≥ 1, and
re-derives 2·2⁻¹⁰⁷⁴ = 4u_min as covering three products at u_min each; (iv) the proof of Theorem G, which now argues
that fl(X − R_X) is exact and counts the roundings of the inflation line of `_remainder_gram`, changing (1 − u)² to
(1 − u)⁴ and 6u to 4u; (v) the proof of Theorem R, which now argues the two complex combinations
`up(1.0) * (e_re + e_im)` and `up(1.0) * (Eb + B)`, and states that X_s is formed as in Theorem G. Everything
downstream that uses these — Theorem G's and Theorem R's conclusions, the `Consequence`, and the mapping rows for
`_Sum2.result`, `_remainder_gram`, `ozaki_gram` and `ozaki_residual` — is re-derived here.

Cited and not re-derived: Proposition 4.5 of Ogita–Rump–Oishi for Sum2, Lemma P and Lemmas S1–S3 of this document (the
slice construction), Theorems 1, 2, 2′ of their documents, Lemma M of `fp_modulus-up.md` for `fp.abs_up`, step 5 of
`thm1_fp-accounting.md`. Throughout, u = 2⁻⁵³, u_min = 2⁻¹⁰⁷⁵ (half the smallest subnormal) and the smallest positive
binary64 number is 2⁻¹⁰⁷⁴ = 2u_min. `_GUARD` is taken to be the binary64 number 1 + 8u exactly, as the changed text
asserts for `up(1.0)` and as `fp.up` uses it (`float(x) * _GUARD + 0.0`).

### Proofs

**Error model, the gradual-underflow hypothesis (changed).** The added clause is: "and with gradual underflow: no
flush-to-zero or denormals-are-zero mode in the kernel threads, which Lemma P needs for slice products with units down
to 2⁻¹⁰⁷⁴ (`fp.float_env_record` probes the interpreter thread, not the kernel threads; an open condition of this
document since review round 17b)."

This leg checks that the hypothesis is (a) needed and (b) not checked, and that calling it an open condition is the
right label.

(a) Needed. Lemma P's content, as this document uses it, is that each slice product is *exact*. A slice entry is
2^{s}·m with m an integer of at most β + 1 bits (`_slice_values`: `m = np.rint(np.ldexp(r, -s))`, `|m| ≤ 2^β`, then
`xp = np.ldexp(m, s)`), and a product of two slices is 2^{s+s′}·m·m′ with |m·m′| ≤ 2^{2β} ≤ 2⁵³ by the choice
β = β(L) = ⌊(53 − ⌈log₂ L⌉)/2⌋, so the integer part fits in 53 bits and the product is representable *provided*
s + s′ ≥ −1074, which (H4) secures. Now the critical point: when s + s′ is near −1074, the product 2^{s+s′}·m·m′ is a
*subnormal* binary64 number (its magnitude can be as small as 2⁻¹⁰⁷⁴, and up to 2^{s+s′+53}). Under flush-to-zero or
denormals-are-zero the kernel would return 0 for such a product, or treat a subnormal operand as 0, and the product
would not be exact — it would be *wrong by its whole value*, and in the direction that makes the computed G or R̂
differ from the exact slice sum by an unbounded relative amount while the error bound E, which is built from the Sum2
bound on the *terms actually summed*, would not see it. So the hypothesis is genuinely load-bearing for Lemma P at the
bottom of the unit range, exactly as the clause says. Exact instance where it bites: take β = 26 (L ≤ 2, so β = ⌊(53 −
1)/2⌋ = 26), a slice of X with unit s = −537 and integer m = 1, i.e. the value 2⁻⁵³⁷, and a slice of Y with unit
s′ = −537 and m′ = 1, value 2⁻⁵³⁷. Their product is 2⁻¹⁰⁷⁴, the smallest positive binary64 number — a subnormal. With
denormals-are-zero the operands are normal and the product underflows to 0 under flush-to-zero; the exact contribution
2⁻¹⁰⁷⁴ is lost. Both units satisfy (H4) (s = s′ = −537 = `MIN_UNIT`) and the pair check passes (s + s′ = −1074 =
`MIN_UNIT_SUM`), so the input is *inside* the hypotheses as checked by the code. This is why the clause names 2⁻¹⁰⁷⁴
explicitly.

(b) Not checked. `fp.float_env_record` is not given here; this leg assumes of it only what the clause says — that it
records the hypothesis and probes the thread it runs in. BLAS gemm and SciPy's CSR matvec may run on worker threads
whose MXCSR (or equivalent) is set independently of the interpreter thread's; nothing in `ozaki.py` sets or queries it
(`ozaki_gram` lines 342+ and `ozaki_residual` lines 454+ contain no environment query), and no `NotApplicable` is
raised on this account. So the clause's parenthetical is an accurate description of the code's coverage.

(c) "An open condition of this document since review round 17b" is therefore the right label: the hypothesis is stated,
needed, and not verified by the code. It is a *hypothesis*, not a defect of a bound: under the stated hypothesis every
bound of Theorems G and R goes through as before; outside it, Lemma P fails and the theorems are simply not claimed.
Naming it is an improvement over the previous text, which left it implicit. Remark: the clause says Lemma P "needs" it
"for slice products with units down to 2⁻¹⁰⁷⁴"; strictly, it is needed as soon as a slice *product* can be subnormal,
i.e. over a range of unit sums, not only at the floor. The clause's "down to 2⁻¹⁰⁷⁴" names the extreme, which is the
binding case. This is a wording remark.

**(H4), the pair check is stricter (changed).** The added clause: "(the pair check is kept as a second guard; it is
stricter than (H4): `split_rows` records the unit t − pβ of every slice of a row, also of a slice not formed below
2⁻⁵³⁷, so `_units_ok` can refuse an input that (H4) allows, a conservative refusal)."

This leg derives the claim from the given code. In `_slice_values` (line 107) the loop computes, for each p,
`s = np.asarray(t - p * beta)`, then `active = s >= MIN_UNIT`, then `s = np.maximum(s, MIN_UNIT)`, then
`m = np.where(active, m, 0.0)`. So for an entry whose nominal unit t − pβ is below `MIN_UNIT` = −537, the slice value
`xp` is zero and the remainder `r` is unchanged — the slice is *not formed*, which is (H4)'s "an entry whose next slice
would have a smaller unit keeps its remainder". The `units` list returned by `_slice_values` contains the *clamped*
`s = max(t − pβ, MIN_UNIT)`.

But `split_rows` (line 200) does not use that returned `units` list. In both branches it discards it (`pr, _, rr =
_slice_values(...)`) and recomputes `units = [(t - (p + 1) * beta).astype(np.int64) for p in range(len(pr))]` — the
*unclamped* nominal unit t − (p+1)β, for every p up to `len(pr) − 1`, including a p whose slice was not formed for some
rows (`active` false) and is therefore identically the clamped-to-zero value. So `RowSplit.units` can contain integers
strictly below −537 for the rows whose exponent t is small, while the corresponding slice values are zero.

`_units_ok` (line 305) takes `min` over the supplied `min_unit()` values and refuses when `min(ml) + min(mr) <
MIN_UNIT_SUM`. Assuming `RowSplit.min_unit()` returns the minimum of the recorded `units` (the natural reading, and the
one the changed clause asserts), a recorded unit below −537 drags the minimum down and can make the sum fall below
`MIN_UNIT_SUM` = −1074 even though every *formed* slice has unit ≥ −537 and every *formed* pair satisfies s + s′ ≥
−1074. That is precisely "`_units_ok` can refuse an input that (H4) allows". The refusal is `NotApplicable` (lines 365,
413, 492 of the mapping; in `ozaki_gram` the `raise NotApplicable(f"slice units too small for exact products (2^{ma} x
2^{mb})")`, in `ozaki_residual` the combined `if not (ok1 and ok2): raise NotApplicable(...)`), i.e. the code declines
to certify. Declining is the conservative direction: no bound is claimed, so no bound can be below the exact quantity.
The clause's "a conservative refusal" is therefore correct.

Exact instance of the strictness. Take a real sparse H of two rows with β = 26 (w = 2 so L = 2, β = ⌊(53−1)/2⌋ = 26).
Row 0 has its largest stored modulus of exponent t_0 = 0 (say the entries 1.0 and 0.5), row 1 has its largest stored
modulus of exponent t_1 = −500 (say the entry 2⁻⁵⁰⁰). Suppose `max_slices` is large enough that the loop runs to
p = 2 for row 0 (because row 0's remainder is still nonzero), so `len(pr) = 2`. Then `units = [t − β, t − 2β]` per row
= for row 0: [−26, −52]; for row 1: [−526, −552]. Row 1's second slice has nominal unit −552 < −537, so in
`_slice_values` it was *not formed* (`active` false for that row, `m` set to 0, remainder kept) — yet `split_rows`
records −552. Now `min(units)` over the whole `RowSplit` is −552. Pair it with an X whose minimum recorded unit is
−530: −552 + (−530) = −1082 < −1074, so `_units_ok` returns false and `ozaki_residual` raises `NotApplicable`. Yet
every formed slice pair has units s ≥ −537 and s′ ≥ −530, hence s + s′ ≥ −1067 ≥ −1074, so (H4) holds and Lemma P
applies to every product actually computed. The input is refused though (H4) allows it. This is the exact instance the
changed clause describes, and it confirms the clause rather than contradicting it.

Remark: the clause says "`split_rows` records the unit t − pβ of every slice of a row". The code records
`t - (p + 1) * beta` for `p in range(len(pr))`, i.e. t − β, t − 2β, …, t − len(pr)·β; with the clause's indexing
starting at p = 1 these are the same list. Consistent.

Remark on direction: the strictness is only ever a *refusal*; it never admits an input that (H4) forbids. For that, one
would need a formed slice with unit < −537, which `_slice_values` makes impossible (`active = s >= MIN_UNIT` gates
formation and `m` is zeroed otherwise). And `split_columns` (line 129) returns the *clamped* units
(`[np.broadcast_to(u, ...) for u in un]` where `un` is `_slice_values`'s clamped list), so the column splits record
units ≥ −537 only, while the row split records unclamped ones. So the strictness arises on the H side, which is the
side the instance above exercises. Both directions are safe; the asymmetry is a code remark.

**Lemma A (changed), the count of roundings in `_Sum2.result` — re-derived against the class as given.** The class
`_Sum2` (`certify_ed/ozaki.py`, lines 255–289) is now available, and this leg re-derives the changed sentence against
the actual line. The changed sentence asserts: "the line (`_Sum2.result`) has three products (|v| times the exact
constant u(1 + 2u), A_c times c_T, and their sum times 1 + 8u) and two additions; the factor 1 + 8u covers their
relative roundings, (1 − u)⁵(1 + 8u) ≥ 1, and 2·2⁻¹⁰⁷⁴ = 4u_min the underflow of the three products (each at most
u_min = 2⁻¹⁰⁷⁵, the first two multiplied afterwards by at most 1 + 9u: 3u_min(1 + 9u) < 4u_min(1 − u)); until review
round 17b this sentence counted four roundings and two products."

The line is

    err = (np.abs(v) * (U * (1.0 + 2.0 * U)) + self.A * coef) * _GUARD + 2.0 * ULP_MIN

with `v = self.s + self.c`, `coef = sum2_coefficient(self.T)`.

*Count of the operations of the line.* The constant `U * (1.0 + 2.0 * U)` is formed from the module constant `U` and
the literals; it is a compile-/call-time scalar expression, and this leg treats it as the exact value u(1 + 2u) as the
sentence does — justified below, since u(1 + 2u) = 2⁻⁵³ + 2⁻¹⁰⁵ is representable in binary64 (significand 1 + 2⁻⁵²,
53 bits, exponent −53), so `1.0 + 2.0 * U` is exact (1 + 2⁻⁵² is a binary64 number) and `U * (…)` is exact (a power of
two times a binary64 number, no overflow or underflow at that magnitude). So the constant is exactly u(1 + 2u), with
no rounding, as the sentence's "the exact constant u(1 + 2u)" asserts. Verified.

The operations on the data path are then, in evaluation order:

1. `np.abs(v)` — exact (sign mask, no rounding).
2. `np.abs(v) * (U * (1 + 2U))` — **product 1**, one rounding.
3. `self.A * coef` — **product 2**, one rounding.
4. `(…) + (…)` — **addition 1**, one rounding.
5. `(…) * _GUARD` — **product 3**, one rounding.
6. `2.0 * ULP_MIN` — exact (2 × 2⁻¹⁰⁷⁵ = 2⁻¹⁰⁷⁴, a binary64 subnormal; the literal `2.0` times a power of two is
   exact).
7. `(…) + 2.0 * ULP_MIN` — **addition 2**, one rounding.

So the line has exactly **three products and two additions**, five roundings in total. The changed sentence's count is
*correct as written*, and the reading this leg had to adopt in the previous round (that the second addition is the
`+ 2 * ULP_MIN`) is confirmed by the code: it is step 7. The previous round's uncertainty (recorded then as finding
F8, "`_Sum2.result` is not in the given material") is now resolved in favour of the sentence. The old count the
sentence supersedes ("four roundings and two products") undercounted the line by one rounding and one product, which
is exactly what the correction says.

*The relative factor.* Five roundings, each shrinking the computed value by at most a relative (1 − u) when the result
is normal, so the computed value of the line is at least its exact value times (1 − u)⁵. The guard `_GUARD` = 1 + 8u is
applied once (step 5), so what must hold is (1 − u)⁵(1 + 8u) ≥ 1. Derivation: (1 − u)⁵ ≥ 1 − 5u (Bernoulli, u ∈
[0, 1]), so (1 − u)⁵(1 + 8u) ≥ (1 − 5u)(1 + 8u) = 1 + 3u − 40u² ≥ 1 whenever 3u ≥ 40u², i.e. u ≤ 3/40; at u = 2⁻⁵³
this holds with fourteen orders of magnitude of room. Verified. Formally: let ℰ := |v|·u(1 + 2u) + A_c·c_T be the exact
value of the bracket and let the computed line be ℰ·∏_{i=1}^{4}(1 + δ_i)·(1 + 8u)·(1 + δ_5) + (the additive term, also
rounded), with |δ_i| ≤ u, so the computed value is ≥ ℰ(1 + 8u)(1 − u)⁵ ≥ ℰ. The quantity Lemma A needs the computed
`err` to dominate is exactly ℰ = u(1 + 2u)|v| + c_T A_c, so the relative accounting closes. Verified.

*The additive term.* Three products (steps 2, 3, 5), each with an exact result that may be subnormal; a multiplication
whose exact result is subnormal has an absolute error at most u_min = 2⁻¹⁰⁷⁵ (half the spacing 2⁻¹⁰⁷⁴ of the subnormal
grid). The two additions contribute no additive term: as derived for Lemma 5 (a) in the C-07b leg, if a and b are
binary64 numbers and a + b is subnormal, then a + b is a multiple of 2⁻¹⁰⁷⁴ of magnitude below 2⁻¹⁰²², hence itself a
binary64 number, so fl(a + b) = a + b exactly. So only the three products matter for the additive term, which is why
the sentence counts *products* for `2·2⁻¹⁰⁷⁴` and *roundings* for `(1 − u)⁵`. That split is exactly right for this
line.

The deficits of products 1 and 2 (steps 2 and 3) are subsequently multiplied by `_GUARD` = 1 + 8u (step 5) and that
multiplication rounds (so a further factor at most 1 + u), giving an amplification of at most (1 + 8u)(1 + u) =
1 + 9u + 8u². Product 3's own deficit (step 5) is not further multiplied; it is only carried through addition 2, whose
own rounding is accounted in the relative factor. So the total additive deficit is at most

    2·u_min·(1 + 8u)(1 + u) + u_min = u_min(3 + 18u + 16u²).

The added term is `2.0 * ULP_MIN` = 2·2⁻¹⁰⁷⁵ = 2⁻¹⁰⁷⁴ … here the sentence's arithmetic must be read carefully. The
sentence says "2·2⁻¹⁰⁷⁴ = 4u_min". The code adds `2.0 * ULP_MIN`. With `ULP_MIN` = 2⁻¹⁰⁷⁴ (the smallest positive
binary64 number, which is the reading used throughout this document — the C-07b leg and the inflation lines
`2.0 * n * ULP_MIN`, `(2 * w + 4) * ULP_MIN` all treat `ULP_MIN` as 2⁻¹⁰⁷⁴), the added term is 2·2⁻¹⁰⁷⁴ = 4u_min,
exactly the sentence's quantity. Verified: `ULP_MIN` = 2⁻¹⁰⁷⁴ = 2u_min, so `2.0 * ULP_MIN` = 4u_min, and the
docstring of `result` calling it "2 ULP_MIN the underflow of its two products" is the superseded (round-17a) wording
that the changed sentence corrects to three products — the *value added by the code is unchanged*, only the
accounting is corrected. The code's docstring still reads "two products", i.e. the docstring was not updated with the
statement; this is a documentation-only lag, noted as F9 below, and it does not change the value computed.

Does 4u_min dominate u_min(3 + 18u + 16u²), after the final addition's own rounding? The final addition (step 2 of the
additions) can shrink the added constant by at most a relative u, so what survives is at least 4u_min(1 − u). The
needed inequality is

    3 + 18u + 16u² ≤ 4 − 4u   ⟺   22u + 16u² ≤ 1,

true at u = 2⁻⁵³ by fifty orders of magnitude. Verified. The sentence states the slightly weaker-looking
3u_min(1 + 9u) < 4u_min(1 − u), i.e. 3 + 27u < 4 − 4u ⟺ 31u < 1, also true; this leg's sharper accounting
(1 + 9u + 8u² on two of the three deficits rather than 1 + 9u on all three) also satisfies the conclusion. So the
sentence's inequality holds and the conclusion holds a fortiori. Verified.

*Lemma A's hypotheses as the class realises them.* `add` implements the TwoSum chain of Ogita–Rump–Oishi Algorithm
4.4: `x = self.s + t`, `z = x - self.s`, `y = (self.s - (x - z)) + (t - z)`, `self.s = x`, `self.c += y`. The
docstring's "TwoSum (Knuth): x + y == s + t exactly" is the error-free transformation; this leg does not re-derive
Knuth's TwoSum (it is the cited Proposition 4.5's building block), but notes that it involves additions and
subtractions only, so the class's own docstring claim "additions only, so it holds with gradual underflow" is
supported by the additive-term-free property of binary64 addition derived above. `self.c += y` accumulates the errors
in floating point, and `result` returns `v = self.s + self.c` — "the errors added in floating point, one final
addition", exactly the algorithm Lemma A names. `self.A += np.abs(t)` forms A_c = fl(Σ|t_l|) by T − 1 additions after
the first (the first `add` sets `self.s` directly and `self.A` starts at zero, so `self.A += np.abs(t)` runs T times
from zero, i.e. T − 1 effective additions to a nonzero accumulator — consistent with "The code forms A_c = fl(Σ|t_l|)
by T − 1 additions, A ≤ A_c/(1 − γ_{T−1})"). `self.T` counts the terms and is passed to `sum2_coefficient`. Verified
that the class computes what Lemma A describes.

One hypothesis-edge worth naming: the first `add` does *not* run a TwoSum (`if self.T == 0: self.s = broadcast(t)`),
so the chain has T − 1 TwoSum steps for T terms, matching γ_{T−1} in the bound rather than γ_T. Consistent with the
statement's γ²_{T−1}.

`sum2_coefficient` (line 292) is checked: `T = max(int(T), 2)`; `g = gamma(T - 1)`; `return up(up(g * g) / (1.0 -
gamma(T)) / (1.0 - U))`. The specification in the docstring is "a binary64 number ≥ γ_{T−1}²/((1 − γ_{T−1})(1 − u))".
The code divides by `1.0 - gamma(T)`, not by `1 - gamma(T - 1)`. Since γ is increasing in its index, γ_T ≥ γ_{T−1}, so
1 − γ_T ≤ 1 − γ_{T−1} and the quotient is *larger* — the safe direction. The `up(g * g)` rounds the square up; the two
divisions are plain binary64 divisions (round to nearest), so each can round the quotient down by up to a relative u;
the outer `up(...)` multiplies by 1 + 8u, which covers two roundings-down by (1 − u)²(1 + 8u) ≥ (1 − 2u)(1 + 8u) =
1 + 6u − 16u² ≥ 1. Plus the slack from γ_T in place of γ_{T−1}. So `sum2_coefficient(T)` ≥ γ_{T−1}²/((1 − γ_{T−1})(1 −
u)) as specified, under Tu < 1. Verified. `T = max(int(T), 2)` guards T ≤ 1 (where γ_0 = 0 would give 0), a
conservative clamp.

With the class in hand, the previous round's gap on Lemma A is closed: the count of three products and two additions
is a true statement about the line, (1 − u)⁵(1 + 8u) ≥ 1 is the right inequality for five roundings, and 4u_min
dominates the three products' underflow with its amplification.

**Proof of Theorem G, the exactness of fl(X − R_X) (changed).** The added argument: "The code forms X_s as fl(X − R_X),
and the subtraction is exact: for an entry a with last formed slice unit s_K (X_s = 0 and R_X = a when no slice is
formed) and spacing 2^e, if e ≥ s_K the remainder is a multiple of 2^{s_K} of magnitude at most 2^{s_K−1}, hence 0;
otherwise X_s is a multiple of 2^{s_K} of magnitude below 2^{e+53} + 2^{s_K−1}, at most 2⁵² units of 2^{s_K} with s_K ≥
−537, a binary64 number (componentwise for complex data)."

This leg derives it. Fix one entry a of X (a real binary64 number; for complex data, one of its two components, as the
parenthetical says). Let the slices formed for a be a_1, …, a_K with units s_1 > s_2 > … > s_K (s_p = t − pβ, clamped
formation by `_slice_values` line 107+6–8), and let r_K = a − Σ_{p≤K} a_p be the remainder. Set X_s := Σ_{p≤K} a_p =
a − r_K, the exact value the code wants.

First, structure. Each a_p = 2^{s_p}·m_p with m_p an integer, |m_p| ≤ 2^β (`_slice_values` line 107+9–11:
`m = np.rint(np.ldexp(r, -s))`, `xp = np.ldexp(m, s)`). Since s_1 > … > s_K and each s_p is an integer, each a_p is a
multiple of 2^{s_K}, so X_s is a multiple of 2^{s_K}. By the construction (S2 of this document, cited), the remainder
after the p-th step satisfies |r_p| ≤ 2^{s_p − 1}: r_p = r_{p−1} − 2^{s_p}·rint(r_{p−1}2^{−s_p}), and rint rounds to
the nearest integer, so |r_{p−1}2^{−s_p} − rint(·)| ≤ 1/2, giving |r_p| ≤ 2^{s_p−1}. In particular |r_K| ≤ 2^{s_K−1}.

Now the magnitude of X_s. Let 2^e be the spacing (ulp) of a, i.e. a is a multiple of 2^e and |a| < 2^{e+53} (for a
normal a; for a subnormal a, e = −1074 and |a| < 2⁻¹⁰²²). Then |X_s| = |a − r_K| ≤ |a| + 2^{s_K−1} < 2^{e+53} +
2^{s_K−1}. That is the bound the changed text states.

Case e ≥ s_K. Then 2^e = 2^{s_K}·2^{e−s_K} with e − s_K ≥ 0, so a is a multiple of 2^{s_K}. Each a_p is a multiple of
2^{s_K}, so r_K = a − Σa_p is a multiple of 2^{s_K}. Combined with |r_K| ≤ 2^{s_K−1} < 2^{s_K}, the only multiple of
2^{s_K} in that range is 0. So r_K = 0, X_s = a, and fl(X − R_X) = fl(a − 0) = a exactly. Verified — the text's first
clause.

Case e < s_K. Then |X_s| < 2^{e+53} + 2^{s_K−1} ≤ 2^{s_K+52} + 2^{s_K−1} (using e + 53 ≤ s_K + 52, i.e. e ≤ s_K − 1,
which is e < s_K for integers). So X_s is a multiple of 2^{s_K} with |X_s|/2^{s_K} < 2^{52} + 1/2, and since
X_s/2^{s_K} is an integer, |X_s/2^{s_K}| ≤ 2^{52}. The text says "at most 2⁵² units of 2^{s_K}" — exactly this. An
integer of magnitude ≤ 2^{52} times 2^{s_K} with s_K ≥ −537 is representable in binary64: the significand needs at most
53 bits, and the exponent s_K + 52 ≥ −485 is far above the subnormal floor. Hence X_s ∈ F. Since X_s = a − r_K is the
*exact* difference of two binary64 numbers and lies in F, round to nearest returns it exactly: fl(a − r_K) = X_s.
Verified — the text's second clause.

The "X_s = 0 and R_X = a when no slice is formed" parenthetical: if `active` is false at p = 1 for this entry (t − β <
−537) the loop may break (`if not np.any(active): break`) or, for this entry among others, set m = 0 so a_1 = 0 and
r_1 = a. Then X_s = 0 and R_X = a; fl(a − a) = 0 exactly. Verified.

So the changed argument is correct, and the exactness it establishes is what the rest of Theorem G's proof needs: the
identity X = X_s + R_X holds *exactly in binary64* for the arrays the code actually uses, which is what makes the
decomposition X^H Y = X_s^H Y_s + X_s^H R_Y + R_X^H Y an exact identity on the computed arrays rather than on
idealised ones. The code forms X_s at `_remainder_gram` line 328+8–9: `Xsa = _abs_upper(np.real(X).astype(float) -
Xr.remainder, (np.imag(X).astype(float) - Xi.remainder) if cplx else None)` — the subtraction `np.real(X) -
Xr.remainder` is exactly the fl(X − R_X) the argument is about, and `_abs_upper` then takes |Re| + |Im|.

Remark on a boundary: the argument needs s_K ≥ −537, which is `MIN_UNIT` and is guaranteed by `_slice_values`'s
`active = s >= MIN_UNIT` gate. The conclusion would in fact survive even at the absolute floor (an integer ≤ 2^52 times
2^{s_K} with s_K ≥ −1074 is a multiple of 2⁻¹⁰⁷⁴ and so representable, normal or subnormal); `MIN_UNIT` = −537 gives a
wide margin. Noted as slack, not a gap.

**Proof of Theorem G, the inflation line of `_remainder_gram` (changed).** The changed text: "the computed value is at
least the exact one times (1 − γ_{n+3}) minus the underflow of at most 2n products per entry (≤ n·2⁻¹⁰⁷⁴), and the
inflation (1 + γ_{n+3})(1 + 8u) + 2n·2⁻¹⁰⁷⁴ restores an upper bound because (1 − γ²_{n+3})(1 + 8u)(1 − u)⁴ ≥ 1 for n ≤
2²⁶ (first order 4u − γ²_{n+3} > 0; the inflation line has three roundings, two products and one addition, and the
constant 1 + γ_{n+3} one more; until review round 17b this sentence used (1 − u)²)".

The line is `_remainder_gram` line 328+12: `return B * (1.0 + gamma(n + 3)) * _GUARD + 2.0 * n * ULP_MIN`.

Count the roundings of this line. `1.0 + gamma(n + 3)` — the constant, one rounding (`gamma(n+3)` is assumed to return
a binary64 number ≥ γ_{n+3}, its specification). Then `B * (that)` — one rounding. Then `* _GUARD` — one rounding.
Then `2.0 * n * ULP_MIN`: `2.0 * n` is exact for n ≤ 2²⁶, and `* ULP_MIN` is exact (an integer ≤ 2²⁷ times 2⁻¹⁰⁷⁴ is a
multiple of 2⁻¹⁰⁷⁴ below 2⁻¹⁰⁴⁷, representable). Then the final `+` — one rounding. So: two products on B's path, one
addition at the end, and one addition inside the constant — "three roundings, two products and one addition, and the
constant 1 + γ_{n+3} one more", total four roundings, matching the exponent 4 in (1 − u)⁴. The changed text's count is
correct. (The old (1 − u)² counted only the two products on B's path and missed the final addition and the constant's
own rounding.)

Does the inequality hold? Need (1 − γ²_{n+3})(1 + 8u)(1 − u)⁴ ≥ 1. With γ := γ_{n+3} and n ≤ 2²⁶, γ ≈ 2⁻²⁷, so
γ² ≈ 2⁻⁵⁴ = u/2. Then (1 − γ²)(1 + 8u)(1 − u)⁴ ≥ (1 − u/2)(1 + 8u)(1 − 4u) [Bernoulli] = (1 − u/2)(1 + 4u − 32u²) ≥
1 + 4u − u/2 − 2u − 32u² ≥ 1 + u ≥ 1 for u small. The text's "first order 4u − γ²_{n+3} > 0" is the right first-order
statement: (1 − γ²)(1 + 8u)(1 − u)⁴ ≈ 1 + 8u − 4u − γ² = 1 + 4u − γ², positive iff γ² < 4u, and γ² ≤ 2⁻⁵⁴ < 2⁻⁵¹.
Verified with three orders of magnitude of margin. (The old "first order 6u − γ²" corresponded to (1 − u)²: 8u − 2u =
6u. With the corrected count the margin drops from 6u to 4u, still ample.)

The semantics the inequality serves: B as computed is two gemms of non-negative numbers plus one addition, so
B_computed ≥ B_exact(1 − γ_{n+3}) − 2n·u_min = B_exact(1 − γ_{n+3}) − n·2⁻¹⁰⁷⁴ ("at most 2n products per entry (≤
n·2⁻¹⁰⁷⁴)" — 2n products each losing at most u_min = 2⁻¹⁰⁷⁵ gives 2n·2⁻¹⁰⁷⁵ = n·2⁻¹⁰⁷⁴; consistent). The compensating
term added is 2n·2⁻¹⁰⁷⁴, twice the deficit, which also absorbs the amplification of the deficit by the two subsequent
multiplications ((1 + γ)(1 + 8u) < 2) and the final addition's own rounding. Taking the two together: the computed
return is ≥ [B_exact(1 − γ) − n·2⁻¹⁰⁷⁴](1 + γ)(1 + 8u)(1 − u)⁴ + 2n·2⁻¹⁰⁷⁴(1 − u) ≥ B_exact(1 − γ²)(1 + 8u)(1 − u)⁴ +
n·2⁻¹⁰⁷⁴[2(1 − u) − (1 + γ)(1 + 8u)] ≥ B_exact, the bracket being ≥ 2 − 2u − 1 − 9u − γ ≈ 1 > 0. Verified.

Note `_GUARD` appears once in `_remainder_gram` and again in `ozaki_gram` line 342+40 (`E = (E + _remainder_gram(...))
* _GUARD`), and once more at line 342+36 for the complex combination `E = (E_re + E_im) * _GUARD`. Each outer guard
covers the addition it accompanies by (1 − u)²(1 + 8u) ≥ 1 (one addition, one product), with ample slack. Verified.

**Proof of Theorem R, the complex combinations (changed).** The added argument: "for complex data the code combines the
bounds of the two parts as `up(1.0) * (e_re + e_im)`, where up(1.0) = 1 + 8u exactly (`fp.up` multiplies by the guard):
with a normal result the sum and the product are two roundings and (1 − u)²(1 + 8u) ≥ 1; with a subnormal product the
sum is subnormal and exact, and the product with a factor ≥ 1 is not below it (rounding is monotone). The same holds
for the final `up(1.0) * (Eb + B)`."

Premise: `fp.up(x) = float(x) * _GUARD + 0.0` (line 232+2). So `up(1.0) = fl(1.0 · _GUARD) + 0.0 = _GUARD` (the product
of 1.0 with a binary64 number is exact; `+ 0.0` is the identity on non-negative finite values and normalises −0.0).
With `_GUARD` = 1 + 8u (a binary64 number: 1 + 2⁻⁵⁰), `up(1.0)` = 1 + 8u exactly. Correct. The line
`Eb = up(1.0) * (e_re + e_im)` is then one addition and one multiplication by a binary64 constant: exactly two
roundings, as the text says.

Case 1, normal result. Let a := e_re, b := e_im, both ≥ 0 and finite. fl(a + b) = (a + b)(1 + δ₁), |δ₁| ≤ u;
fl(fl(a+b)·(1+8u)) = fl(a+b)(1+8u)(1 + δ₂), |δ₂| ≤ u. So the computed value is (a+b)(1+8u)(1+δ₁)(1+δ₂) ≥
(a+b)(1+8u)(1 − u)² ≥ (a+b), using (1 − u)²(1 + 8u) ≥ (1 − 2u)(1 + 8u) = 1 + 6u − 16u² ≥ 1 for u ≤ 3/8. Verified.

Case 2, subnormal. If the exact product (a + b)(1 + 8u) is subnormal, then a + b < 2⁻¹⁰²², so a + b is a multiple of
2⁻¹⁰⁷⁴ below 2⁻¹⁰²², hence a binary64 number, hence fl(a + b) = a + b exactly (δ₁ = 0). Then fl((a+b)(1+8u)) ≥
fl(a + b) = a + b, since (a+b)(1+8u) ≥ (a+b) ∈ F and rounding to nearest is monotone and fixes binary64 numbers.
Verified — exactly the text's argument.

Case 3 (boundary, not named in the text, checked here): a + b subnormal but the product normal. Then fl(a+b) = a+b
exactly and fl((a+b)(1+8u)) ≥ (a+b)(1+8u)(1 − u) ≥ a+b. Covered. And a + b normal with the product subnormal is
impossible, since (1 + 8u) > 1. So the cases exhaust the possibilities and all give computed ≥ a + b. Verified.

The same argument applies verbatim to `Eb = up(1.0) * (Eb + B)`: one addition of two non-negative binary64 values, one
multiplication by 1 + 8u, same cases. The text's "The same holds" is correct.

Code locations: `ozaki_residual` (from line 454), the complex branch `Eb = up(1.0) * (e_re + e_im)` and, inside
`if rem_any:`, `Eb = up(1.0) * (Eb + B)`. In `ozaki_gram` the analogous combinations are `E = (E_re + E_im) * _GUARD`
and `E = (E + _remainder_gram(...)) * _GUARD` — the same binary64 constant, so the same argument applies; the changed
text argues only the `up(1.0)` form (remark F10).

**Proof of Theorem R, "X_s is formed as in the proof of Theorem G, exactly" (changed).** In `ozaki_residual` the
formation is `Xsa = _abs_upper(np.real(Xb).astype(float) - XR.remainder[:, cols], (np.imag(Xb).astype(float) -
XI.remainder[:, cols]) if cplx else None)` — the same subtraction, componentwise for complex data, on a column block.
The argument transfers verbatim. Note that `ozaki_residual` applies it to X only, not to H: H's remainder enters as
`RHa = abs(HS.rem_real)` (plus the imaginary part), and H_s never appears as a formed array — the decomposition on the
H side is |H||R_X| + |R_H||X_s|, in which `absH = abs_up(Hc)` is the full |H|, so no exactness of an H_s formation is
needed. Consistent with the bracket the text states. Verified that the code forms exactly that: `B = (np.asarray(absH @
RXa) + np.asarray(RHa @ Xsa) + Xsa * np.abs(MU.remainder[:, cols]) + RXa * abs_mu[cols][None, :])` — four terms,
matching the four of the bracket in order.

**Theorem R's remainder inflation and the counts (unchanged statement, re-derived because the proof around it
changed).** The line is `B = B * (1.0 + gamma(w + 6)) * _GUARD * _GUARD + (2 * w + 4) * ULP_MIN`. Here there are *two*
`_GUARD` factors, so the roundings on B's path are: the constant's addition, `B * (1+γ_{w+6})`, `* _GUARD`, `* _GUARD`,
and the final `+` — five roundings, against the inflation (1 + γ_{w+6})(1 + 8u)², which must satisfy
(1 − γ²_{w+6})(1 + 8u)²(1 − u)⁵ ≥ 1. Check: (1 + 8u)² ≥ 1 + 16u, (1 − u)⁵ ≥ 1 − 5u, so the product is ≥
(1 − γ²)(1 + 16u)(1 − 5u) ≈ 1 + 11u − γ², and with w ≤ 2²⁶, γ² ≈ u/2, so the bracket is ≈ 1 + 10.5u > 1. Verified. The
changed text says "(as for Theorem G, valid for w ≤ 2²⁶)" without restating the count; the count differs (five
roundings, two guards) from Theorem G's (four, one), and the inequality is correspondingly different. Verified here;
remark F11.

The additive term `(2 * w + 4) * ULP_MIN` against "the underflow of at most 2w + 2 products" (each ≤ u_min, total
(2w+2)·2⁻¹⁰⁷⁵ = (w+1)·2⁻¹⁰⁷⁴) compared with the added (2w + 4)·2⁻¹⁰⁷⁴: about twice the deficit, the same factor-2
slack as in Theorem G, which absorbs the amplification by (1 + γ)(1 + 8u)² < 2 and the final rounding. Verified.
`(2 * w + 4) * ULP_MIN` is exact for w ≤ 2²⁶. Verified.

**Theorem R's `upper` and `rel_bound` (unchanged by 17b, re-derived because they are downstream).** `upper = add_up(
R_up, E_up)` with `R_up = norm2_upper(R[:, c])` and `E_up = norm2_upper(E[:, c])`. Assuming `norm2_upper(v) ≥ ‖v‖₂`
and `add_up(a, b) ≥ a + b`, upper ≥ ‖R̂_c‖₂ + ‖E_c‖₂ ≥ ‖R̂_c‖₂ + ‖R̂_c − R_c‖₂ ≥ ‖R_c‖₂ by the triangle inequality —
provided ‖E_c‖₂ ≥ ‖R̂_c − R_c‖₂, which follows from |R̂_ic − R_ic| ≤ E_ic entrywise and the monotonicity of the ℓ₂ norm
on non-negative entrywise bounds. Verified. The 2026-12-08 correction (`add_up` in place of the plain sum) is in the
given code. Then `rel = np.where(xl > 0, upper / xl, np.inf) * (1 + 4 * U) + 2 * ULP_MIN` with `xl = norm2_lower(X[:,
c]) ≤ ‖x_c‖₂`: the quotient rounds to nearest, the `* (1 + 4U)` covers it and the product's own rounding
((1 − u)²(1 + 4u) = 1 + 2u − 8u² ≥ 1), and `+ 2 * ULP_MIN` covers the subnormal case. Dividing by a *lower* bound on
‖x_c‖₂ makes the quotient larger — the safe direction. Verified, matching the citation of step 5 of
`thm1_fp-accounting.md`.

**The `Consequence` (unchanged).** `OzakiResidual(R, E, upper, xl, rel, E_up, computed, info)` passes `E_up` in the
`E_norm` position, and `E_up[c] = norm2_upper(E[:, c]) ≥ ‖E_c‖₂ ≥ ‖R̂_c − R_c‖₂`. So the meaning "‖R̂_c − R_c‖₂ ≤
E_norm[c]" is provided, as the `Consequence` asserts. Verified, conditional on the cited Theorems 1, 2, 2′ using it as
stated. Nothing in round 17b touches this.

### Code

Line numbers are those given in the mapping table of section 3 and, within a function, counted from its stated starting
line.

Error model, the gradual-underflow hypothesis: no code. `fp.float_env_record` is named by the text but is not in the
given material; the mapping table has no row for it. `ozaki_gram` (342) and `ozaki_residual` (454) contain no
environment query and raise no `NotApplicable` on this account — confirming the clause's "an open condition".

(H4) and the pair check:

- `_slice_values` (107): +6 `s = np.asarray(t - p * beta)`; +7 `active = s >= MIN_UNIT`; +8–9
  `if not np.any(active): break`; +9 `s = np.maximum(s, MIN_UNIT).astype(np.int32)` — the clamp; +10
  `m = np.rint(np.ldexp(r, -s))`; +11 `m = np.where(active, m, 0.0)`; +12 `xp = np.ldexp(m, s)` ("exact: an integer of
  at most beta + 1 bits times 2^s, s >= -537"); +13 `r = r - xp` ("exact (Lemma S2…)"); +16 `units.append(s)` — the
  *clamped* unit.
- `split_columns` (129): +9–10 returns the clamped units.
- `split_rows` (200): sparse +22 `pr, _, rr = _slice_values(...)` (units discarded); +33 `units = [(t - (p + 1) *
  beta).astype(np.int64) for p in range(len(pr))]` — recomputed *unclamped*. Dense +44 and +49 likewise.
- `_units_ok` (305): +4 `return not (ml and mr and min(ml) + min(mr) < MIN_UNIT_SUM), …`.
- Raised at `ozaki_gram` 342+23–25 and `ozaki_residual` 454+35–38 (mapping lines 365, 413, 492).

Lemma A — `certify_ed/ozaki.py::_Sum2`, lines 255–289:

- 255 `class _Sum2:`; 257–259 the docstring naming the bound |fl(s + c) − Σt| ≤ u|Σt| + γ²_{T−1}Σ|t| and the
  gradual-underflow remark ("additions only").
- 262–266 `__init__`: `self.s`, `self.c`, `self.A` zeros of the shape, `self.T = 0`.
- 268–279 `add`: 269 `t = np.asarray(t, dtype=float)`; 270–271 `if self.T == 0: self.s = broadcast(t)` — the first
  term is not a TwoSum, so T terms give T − 1 TwoSum steps and γ_{T−1}; 273–277 the TwoSum
  `x = self.s + t`, `z = x - self.s`, `y = (self.s - (x - z)) + (t - z)`, `self.s = x`, `self.c += y` ("TwoSum
  (Knuth): x + y == s + t exactly"); 278 `self.A += np.abs(t)` — A_c = fl(Σ|t_l|); 279 `self.T += 1`.
- 281–289 `result`: 285 `v = self.s + self.c` — "one final addition"; 286 `coef = sum2_coefficient(self.T)`; 287
  `err = (np.abs(v) * (U * (1.0 + 2.0 * U)) + self.A * coef) * _GUARD + 2.0 * ULP_MIN` — **the line of the changed
  count**: product `np.abs(v) * (U*(1+2U))`, product `self.A * coef`, addition of the two, product `* _GUARD`,
  addition `+ 2.0 * ULP_MIN`: three products and two additions, five roundings, matching (1 − u)⁵(1 + 8u) ≥ 1 and the
  additive term 4u_min. The constant `U * (1.0 + 2.0 * U)` is exact (1 + 2⁻⁵² ∈ F, times a power of two). 288
  `return v, err`.
- The docstring at 282–284 still reads "2 ULP_MIN the underflow of its two products" — the superseded count; the
  value computed is unchanged (F9).
- `sum2_coefficient` (292): +1–5, checked above; `gamma(T)` in place of `gamma(T-1)` in the divisor is the safe
  direction, the outer `up` covers the two plain divisions.

Theorem G:

- Exactness of fl(X − R_X): `_remainder_gram` (328) +8–9 `Xsa = _abs_upper(np.real(X).astype(float) - Xr.remainder,
  …)`; the docstring at +2 states it ("Xs = X - R_X, exact").
- The four moduli: +4 `RXa`, +5 `RYa`, +6 `Ya`, +8 `Xsa`, via `_abs_upper` (300).
- The two gemms and the sum: +10 `B = reduce(RXa, Ya) + reduce(Xsa, RYa)`, `reduce = lambda A, B: A.T @ B` from
  `ozaki_gram` 342+40.
- The inflation line: +12 `return B * (1.0 + gamma(n + 3)) * _GUARD + 2.0 * n * ULP_MIN`, with the comment at +11
  naming the counts.
- `ozaki_gram` (342): +34–36 `E = (E_re + E_im) * _GUARD`; +38–40 `if not exhausted: E = (E + _remainder_gram(...)) *
  _GUARD`; +27–33 the slice products with "exact (Lemma P)".

Theorem R (`ozaki_residual`, 454):

- Slice products: +56 `acc_re.add(np.asarray(hr @ xr))`; +58–61 the complex combinations; +63–66 the μ terms.
- The complex combination of the Sum2 bounds: +70–71 `Eb = up(1.0) * (e_re + e_im)`.
- X_s: +76–78 `Xsa = _abs_upper(np.real(Xb).astype(float) - XR.remainder[:, cols], …)`.
- |H| and the four bracket terms: +51 `absH = abs_up(Hc)`; +79–83 `RHa`, `B = (absH @ RXa + RHa @ Xsa + Xsa *
  |MU.remainder| + RXa * abs_mu)`.
- The inflation: +87 `B = B * (1.0 + gamma(w + 6)) * _GUARD * _GUARD + (2 * w + 4) * ULP_MIN`.
- The second changed argument: +88 `Eb = up(1.0) * (Eb + B)`.
- `upper` and `rel`: +92–95 `upper = add_up(R_up, E_up)` (mapping line 553); +96–98 `rel = … * (1 + 4 * U) + 2 *
  ULP_MIN` (mapping line 555).
- `fp.up` (232): +2 `return float(x) * _GUARD + 0.0`.

### Findings

**F8 (resolved, previously a gap). The count of three products and two additions in `_Sum2.result` is correct.** With
the class at lines 255–289 in hand, the line 287 `err = (np.abs(v) * (U * (1.0 + 2.0 * U)) + self.A * coef) * _GUARD +
2.0 * ULP_MIN` is read operation by operation: `np.abs` exact; product `|v| · u(1+2u)`; product `A_c · c_T`; addition;
product `· _GUARD`; the constant `2.0 * ULP_MIN` exact; addition. Three products, two additions, five roundings, as the
changed sentence states. The constant `U * (1.0 + 2.0 * U)` is exact because 1 + 2⁻⁵² ∈ F and multiplication by the
power of two 2⁻⁵³ is exact — so the sentence's "the exact constant u(1 + 2u)" holds. The previous round's gap on this
sentence is closed. Counterexample: none.

**F9 (remark, documentation lag). The docstring of `_Sum2.result` still carries the superseded count.** Lines 282–284
read "`_GUARD` covers the roundings of this line; 2 ULP_MIN the underflow of its two products", i.e. the round-17a
wording of two products, while the statement now says three. Exact instance: the line has the three products
`np.abs(v) * (U * (1.0 + 2.0 * U))`, `self.A * coef` and `(…) * _GUARD`, so "its two products" undercounts by one.
The *value* the code adds, `2.0 * ULP_MIN` = 4u_min, is unchanged and dominates the three products' deficit with its
amplification (3 + 18u + 16u² ≤ 4 − 4u), as derived above, so no bound is affected; only the docstring lags the
statement. Counterexample: none.

**F10 (remark, code mapping). The changed argument is written for `up(1.0) * (·)` but `ozaki_gram` writes `(·) *
_GUARD`.** `ozaki_gram` line 342+36 `E = (E_re + E_im) * _GUARD` and +40 `E = (E + _remainder_gram(...)) * _GUARD`,
against `ozaki_residual`'s `up(1.0) * (e_re + e_im)` and `up(1.0) * (Eb + B)`. Since `up(1.0) = fl(1.0 * _GUARD) + 0.0
= _GUARD` exactly (`fp.up` line 232+2), the two forms are the same computation. Exact instance: with `_GUARD` =
1 + 2⁻⁵⁰, `up(1.0)` returns the binary64 number 1 + 2⁻⁵⁰, bit-identical to `_GUARD`. The changed text argues only the
`up(1.0)` form. Counterexample: none.

**F11 (remark, count not restated). Theorem R's inflation line has five roundings and two guards, where Theorem G's
has four and one; "as for Theorem G" does not transfer the count.** `ozaki_residual` +87 `B = B * (1.0 + gamma(w + 6))
* _GUARD * _GUARD + (2 * w + 4) * ULP_MIN` — the constant's addition, the `(1 + γ_{w+6})` product, two guard products,
the final addition: five roundings, inflation (1 + γ_{w+6})(1 + 8u)². The required inequality is
(1 − γ²_{w+6})(1 + 8u)²(1 − u)⁵ ≥ 1, not Theorem G's. Verified here: (1 − u/2)(1 + 16u)(1 − 5u) ≥ 1 + 10.5u − O(u²) > 1
at u = 2⁻⁵³ with w ≤ 2²⁶. The bound holds; the pointer leaves the stronger inequality unstated. Counterexample: none.

**F12 (remark, scope of the gradual-underflow clause). The clause names units "down to 2⁻¹⁰⁷⁴" but the hypothesis
engages wherever a slice product is subnormal.** Exact instance at the extreme: s = s′ = −537 (both at `MIN_UNIT`,
both permitted by (H4) and by the pair check, s + s′ = −1074 = `MIN_UNIT_SUM`), m = m′ = 1, product 2⁻¹⁰⁷⁴. A second
instance above the floor: s = −500, s′ = −530, m = m′ = 1, product 2⁻¹⁰³⁰, subnormal, with s + s′ = −1030 > −1074, so
the pair check passes with room; under flush-to-zero this product is lost. The hypothesis is needed over a range of
unit sums; the clause names the binding case. Counterexample: none.

**F13 (remark, asymmetry of the recorded units). `split_columns` records clamped units, `split_rows` unclamped ones.**
Exact instance, as derived above: a two-row real H with row exponents t_0 = 0 and t_1 = −500, β = 26 and two slice
levels formed, records `units` containing −552 for row 1's second level although that slice was not formed
(−552 < −537); paired with an X whose minimum recorded unit is −530, `_units_ok` computes −552 + (−530) = −1082 <
−1074 and `ozaki_residual` raises `NotApplicable`, although every formed pair satisfies s + s′ ≥ −1067. This is the
strictness the changed (H4) clause describes, confirmed; the direction is conservative. Counterexample: none.

**F14 (no finding). The exactness of fl(X − R_X) at the boundaries.** Exact instances: (i) e ≥ s_K — a = 1.0 (e =
−52), β = 26, t = 0, s_1 = −26, a_1 = 1.0, r_1 = 0; fl(1.0 − 0.0) = 1.0. (ii) e < s_K — a = 1 + 2⁻⁵² (e = −52),
β = 26, s_1 = −26: a_1 = 1.0, r_1 = 2⁻⁵², s_K = −26 > e; X_s = 1.0, a multiple of 2⁻²⁶ with |X_s|/2⁻²⁶ = 2²⁶ ≤ 2⁵²;
fl((1 + 2⁻⁵²) − 2⁻⁵²) = 1.0 exact. (iii) no slice formed — a_1 = 0, r_1 = a, fl(a − a) = 0 exact. Counterexample: none.

**F15 (no finding). The corrected counts of Theorem G's inflation line.** Four roundings (the constant's addition, two
products, the final addition), matching (1 − u)⁴; the old (1 − u)² undercounted. (1 − γ²_{n+3})(1 + 8u)(1 − u)⁴ ≥ 1
verified for n ≤ 2²⁶ with first-order margin 4u − γ²_{n+3} ≥ 4·2⁻⁵³ − 2⁻⁵⁴ > 0. Exact instance at the edge n = 2²⁶:
γ_{n+3} = (2²⁶+3)2⁻⁵³/(1 − (2²⁶+3)2⁻⁵³), γ²_{n+3} < 2⁻⁵³ < 4u. Counterexample: none.

**F16 (no finding, from the run of the adversarial leg). The Sum2 bound was not tight enough to be separated by the
halving and term-removal controls on random terms.** On the cases generated, |v − Σt| was far below every variant of
the bound, so the controls that remove the guard, remove the additive term or halve the coefficient could not fire on
those cases; they fire only on cases built so that the exact error sits between the broken and the true bound. The
script has been given such cases (terms engineered so that the Sum2 error is within a factor 1 + O(u) of the bound, and
a direct comparison of the broken and true *bound values*, which is what the controls are about). This is a property of
the test generator, not of the package. Counterexample: none.

### Verdict

- **Error model, the gradual-underflow clause (changed): AGREES-WITH-REMARKS.** The hypothesis is genuinely needed by
  Lemma P (a slice product can be subnormal and is then lost under flush-to-zero; exact instance in F12), is not
  checked by any code in the given material, and "an open condition of this document" is the correct label. Remark F12
  (the clause names the extreme unit sum, while the condition engages over a range).
- **(H4), the "stricter than (H4)" clause (changed): AGREES.** Derived from `_slice_values` (the clamp and the
  `active` gate) and `split_rows` (the unclamped recomputation of `units`), with the exact instance of F13 showing an
  input that (H4) allows and `_units_ok` refuses. The refusal direction is conservative; no formed pair can violate
  (H4).
- **Lemma A, the three-products-two-additions count (changed): AGREES.** With `_Sum2` at lines 255–289 the line 287 is
  read operation by operation and has exactly three products and two additions, five roundings; the constant
  u(1 + 2u) is exact; (1 − u)⁵(1 + 8u) ≥ 1 is verified ((1 − 5u)(1 + 8u) = 1 + 3u − 40u² ≥ 1); the additive term
  `2.0 * ULP_MIN` = 4u_min dominates the three products' underflow with its amplification (3 + 18u + 16u² ≤ 4 − 4u,
  and a fortiori the sentence's 3 + 27u < 4 − 4u); `sum2_coefficient` meets its specification with safe-direction
  slack; the class realises the TwoSum chain with T − 1 TwoSum steps, matching γ_{T−1}. The previous round's gap is
  closed (F8). Remark F9 (the docstring of `result` still says "two products"; the computed value is unchanged).
- **Proof of Theorem G, the exactness of fl(X − R_X) (changed): AGREES.** Both cases are re-derived from the slice
  construction (|r_p| ≤ 2^{s_p−1}, each a_p a multiple of 2^{s_K}) and the representability of at most 2⁵² units of
  2^{s_K} with s_K ≥ −537; the "no slice formed" case gives fl(a − a) = 0. Instances in F14.
- **Proof of Theorem G, the count of the inflation line (changed): AGREES.** Four roundings, the corrected (1 − u)⁴,
  and (1 − γ²_{n+3})(1 + 8u)(1 − u)⁴ ≥ 1 for n ≤ 2²⁶ with the stated first-order margin 4u − γ²_{n+3} > 0; the
  additive term 2n·2⁻¹⁰⁷⁴ is twice the deficit n·2⁻¹⁰⁷⁴ and absorbs its amplification (F15).
- **Proof of Theorem R, the complex combinations `up(1.0) * (e_re + e_im)` and `up(1.0) * (Eb + B)` (changed):
  AGREES.** `up(1.0) = _GUARD = 1 + 8u` exactly; the normal case needs (1 − u)²(1 + 8u) ≥ 1, verified; the subnormal
  case is exact in the addition and monotone in the product; the boundary case is covered. Remark F10.
- **Proof of Theorem R, "X_s is formed as in the proof of Theorem G, exactly" (changed): AGREES.** The same
  subtraction, componentwise, on a column block; the code forms exactly the four bracket terms the text states.
- **Theorems G and R as wholes, and the `Consequence` (downstream): AGREES-WITH-REMARKS.** Their conclusions go
  through on the re-derived steps, with `upper = add_up(R_up, E_up)` ≥ ‖R_c‖₂ and `E_norm = E_up` ≥ ‖R̂_c − R_c‖₂
  verified from the entrywise bound. Remark F11 (Theorem R's inflation line needs the stronger inequality with
  (1 + 8u)²(1 − u)⁵, verified here but not restated in the text), and the standing dependence on Lemma P and Lemmas
  S1–S3, cited and not re-derived.

**Verdict: AGREES-WITH-REMARKS — with `_Sum2` (lines 255–289) in hand, every changed passage of round 17b is
established against the code at 24b72fa, including the count of three products and two additions in `_Sum2.result`
that the previous round could not check (F8, now closed); the remarks are the superseded count in that method's
docstring (F9), the unargued `_GUARD` form of the same combination in `ozaki_gram` (F10), the stronger inequality
Theorem R's two-guard inflation line needs and the text does not restate (F11), and the scope of the
gradual-underflow clause (F12).**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived: slices (S1 to S3), exact products (L 2^(2 beta) <= 2^53, units >= -537), Sum2 with the bound solved for |v|, the four remainder terms of the residual and the two of the Gram matrix, signs of the complex parts. Same as section 2; Sum2's Proposition 4.5 is cited, as the document says. Test 159 inputs in exact rationals (1, 2 and 8 slices, real and complex, dense and sparse, columns from 2^-1070 to 2^470): R, E, upper and Gram, 0 violations. No first-round report covers this document; its diff is empty. No finding.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Theorem 2 needs only upper bounds on the residual column norms, which Theorem R gives; the stale references are corrected.

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES-WITH-REMARKS |
| 33c1719 | AGREES |
| d854f86 | AGREES |
