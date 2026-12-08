# Independent re-derivation: Theorem 1-fl (floating-point evaluation of the residual radius)

Written on 2026-10-30 before the original proof was read (not a human check). Sections 1 and 3 of `../thm1_fp-accounting.md` read first; proof written before
section 2 was opened. (`docs/theory.md` §2, read for the notation, carries the code-facing list from which the
original document was written; the derivations below are mine.) Notation as in the original: r = Ax − μx exact,
a_i = (|A||x|)_i, q_i = |μx_i|, Rc the computed residual, E the computed entrywise bound, w = `adapter.width`,
g = `gamma_dot(w + 2)` (γ_{w+2} real, 2γ_{w+6} complex), standard model fl(z) = z(1 + δ), |δ| ≤ u, additive
underflow terms set to zero. Higham (2002): Lemma 3.1, Lemma 3.3, eq. (3.4)–(3.5) (inner products, any order,
with or without FMA), Lemma 3.5 (complex arithmetic: fl(x ± y) relative error ≤ u, fl(xy) relative error ≤ √2γ₂).

## Statement checked

rel ≥ ‖Ax − μx‖/‖x‖ for the stored numbers, with (S2) absHX_up_i ≥ a_i, (S3) E_i ≥ |Rc_i − r_i|, (S4)
norm2_upper(v) ≥ ‖v‖(1 + 3u), norm2_lower(v) ≤ ‖v‖(1 − 3u) for 1 ≤ n ≤ 2²⁶, (S5) upper ≥ ‖Rc‖ + ‖E‖ and
rel ≥ upper/‖x‖. Hypotheses n, w ≤ 2²⁶ (so nu, wu ≤ 2⁻²⁷ and second-order terms are ≤ u/2 relative to first-order).

## My proof

Throughout, "k roundings covered by (1 + cu)" means (1 − u)^k(1 + cu) ≥ 1; (1 − u)³(1 + 4u) = 1 + u − 6u² + … ≥ 1 and
(1 − u)⁴(1 + 4u) = 1 − 2u² + … < 1 (four roundings are *not* covered by (1 + 4u) alone).

### Step 1: entrywise error of the computed residual

HX_i = fl(Σ_j A_ij x_j), a sum of at most w products. Real data: |HX_i − (Ax)_i| ≤ γ_w a_i (Higham (3.5), any
order, with FMA). Complex data: each product carries |θ| ≤ √2γ₂ ≤ γ₃ and the w − 1 additions γ_{w−1}, so
|HX_i − (Ax)_i| ≤ γ_{w+2}a_i (Lemma 3.3). fl(μx_i) = μx_i(1 + δ), |δ| ≤ u (μ real: each component rounds once).
Rc_i = (HX_i − fl(μx_i))(1 + δ′), |δ′| ≤ u (complex subtraction rounds each component once; modulus error ≤ u).
Hence Rc_i − r_i = (HX_i − (Ax)_i − (fl(μx_i) − μx_i))(1 + δ′) + r_iδ′ and, with |r_i| ≤ a_i + q_i,
e_i := |Rc_i − r_i| ≤ (γ_w a_i + u q_i)(1 + u) + u(a_i + q_i) ≤ γ_{w+1}a_i + γ₂q_i ≤ γ_{w+2}(a_i + q_i) (real);
≤ (γ_{w+2}(1 + u) + u)a_i + γ₂q_i ≤ γ_{w+3}(a_i + q_i) ≤ 2γ_{w+6}(a_i + q_i) (complex). So e_i ≤ g(a_i + q_i),
with a relative slack of at least (γ_{w+2} − γ_{w+1})a_i ≥ u a_i and (γ_{w+2} − γ₂)q_i ≥ w u q_i in the real case
(≈ 1/(w + 2) of g(a_i + q_i)), and of about a factor 2 in the complex case.

### Step 2: absHX_up ≥ a_i

absHX_i = fl(Σ_j |A_ij| |x_j|) over at most w terms. Real data: |A_ij|, |x_j| exact, the w products and w − 1
additions give absHX_i ≥ a_i(1 − γ_w). Complex data: |A_ij| and |x_j| are each one rounding (hypot; error ≤ u
relative), so absHX_i ≥ a_i(1 − γ_{w+2}). The code forms `absHX / fl(1 − gw) * (1 + 4u)` with gw = `gamma(w + 1)`,
whose two internal roundings give gw ∈ γ_{w+1}[1 − 2u − 4u², 1 + 2u + 4u²]; fl(1 − gw) ≤ (1 − gw)(1 + u); the
division and the product round once each. Hence
absHX_up_i ≥ a_i (1 − γ_w)(1 − u)³(1 + 4u)/(1 − γ_{w+1}(1 − 2u − 4u²)).
Real data: (1 − γ_w)/(1 − γ_{w+1}(1 − 3u)) ≥ 1 + (γ_{w+1} − γ_w − 3uγ_{w+1}) ≥ 1 + u(1 − 3γ_{w+1}) ≥ 1 + u/2, so
absHX_up_i ≥ a_i(1 + u/2)(1 + u − 6u²) ≥ a_i. ✓
Complex data: (1 − γ_{w+2})/(1 − γ_{w+1}(1 − 3u)) ≤ 1 − (γ_{w+2} − γ_{w+1}) + 3uγ_{w+1} + O(u²) ≈ 1 − u − (2w + 3)u² +
3(w + 1)u² ≈ 1 − u + wu², and (1 − u)³(1 + 4u) = 1 + u − 6u² + O(u³), so the product is 1 − (6 − w)u² + O(u³) and
**the lower bound can fall below 1 by O(wu²)**. The route above therefore does not establish (S2) for complex
data; whether (S2) actually fails needs a worst case in which the hypot and product roundings all go the same
way (searched for in `adversarial_thm1_fp-accounting.py`). This does not affect the radius (Step 3 has a factor
≈ 2 of slack in the complex case), but (S2) as stated is a claim about an intermediate quantity.

### Step 3: E_i ≥ e_i

E_i = fl(fl(fl(absHX_up_i + fl(|x_i||μ|)) · g_c) · (1 + 4u)) with g_c = `gamma_dot(w + 2)` ≥ g(1 − 2u − 4u²) (two
internal roundings; the factor 2 of the complex case is exact). Complex |x_i| adds one rounding. So
E_i ≥ g(1 − 2u − 4u²)(absHX_up_i + q_i)(1 − u)^k(1 + 4u), k = 4 (real) or 5 (complex), i.e.
E_i ≥ g(a_i + q_i)(1 − 2u)(1 − 4u)(1 + 4u) ≥ g(a_i + q_i)(1 − 2u − 16u²) (real), ≥ g(a_i + q_i)(1 − 3u − …)
(complex; here absHX_up_i ≥ a_i(1 − 7u²) from Step 2 is enough). Against Step 1: real,
g(1 − 2u − 16u²)(a_i + q_i) − e_i ≥ (γ_{w+2} − γ_{w+1} − 2uγ_{w+2} − 16u²)a_i + (γ_{w+2} − γ₂ − 2uγ_{w+2})q_i ≥ 0,
since γ_{w+2} − γ_{w+1} ≥ u ≥ 2uγ_{w+2} + 16u² (γ_{w+2} ≤ 1/4 when (w + 2)u ≤ 1/5) and γ_{w+2} − γ₂ ≥ wu ≥ 2uγ_{w+2}
for w ≥ 1 (for w = 0 there is no residual: A = 0 and e_i = uq_i ≤ γ₂q_i(1 − 3u) still). Complex: g(1 − 3u) =
2γ_{w+6}(1 − 3u) ≥ γ_{w+3} trivially. So E_i ≥ e_i. ✓ (S3)

### Step 4: the norm guards

s = fl(‖v‖) = fl(√fl(Σ v_j²)) (numpy: a BLAS dot for real v; for complex v two real dots of the components and one
addition, 2n squares). The sum of N = n (real) or 2n (complex) squares: fl(Σ) = Σ(1 + θ), |θ| ≤ γ_N (Higham (3.5))
— for complex, γ_{n} per dot and one more addition, |θ| ≤ γ_{n+1}. The square root rounds once. So
‖v‖(1 − γ_{n+1})^{1/2}(1 − u) ≤ s ≤ ‖v‖(1 + γ_{n+1})^{1/2}(1 + u).
norm2_upper(v) = fl(fl(fl(s · fl(1 + γ_c)) · (1 + 8u))) + T ≥ s(1 + γ_{n+2}(1 − 2u))(1 + 8u)(1 − u)³
≥ ‖v‖(1 − γ_{n+1}/2)(1 − u)(1 + γ_{n+2} − 2uγ_{n+2})(1 + 5u − 3u²) ≥ ‖v‖(1 + (γ_{n+2} − γ_{n+1}/2 − u) + 5u − O(nu²))
≥ ‖v‖(1 + 3u + (n/2 + 1)u − O(n²u²)) ≥ ‖v‖(1 + 3u) for n ≤ 2²⁶ (n²u² ≤ u/2). ✓
norm2_lower(v) = max(0, fl(fl(fl(s · fl(1 − γ_c)) / (1 + 8u))) − T) ≤ s(1 − γ_{n+2}(1 + 2u))(1 + u)³/(1 + 8u)
≤ ‖v‖(1 + γ_{n+1}/2 + u)(1 − γ_{n+2})(1 − 5u + …) ≤ ‖v‖(1 − (γ_{n+2} − γ_{n+1}/2) − 4u + O(nu²)) ≤ ‖v‖(1 − 3u). ✓ (S4)
(√(1 ± γ) ≤ 1 ± γ/2 upper / ≥ 1 − γ/2 − γ²/8 lower; the γ² terms are O(n²u²).)

### Step 5: upper and rel

upper = fl(fl(R_up + E_up) + A_{n,w}) ≥ (R_up + E_up)(1 − u)² (A ≥ 0; set to 0 here); by Step 4 R_up ≥ ‖Rc‖(1 + 3u),
E_up ≥ ‖E‖(1 + 3u). rel = fl(fl(upper/xl) · (1 + 4u)) + 2·ULP_MIN ≥ upper/xl · (1 − u)²(1 + 4u). With xl ≤ ‖x‖
(Step 4, xl > 0): rel ≥ (‖Rc‖ + ‖E‖)/‖x‖ · (1 + 3u)(1 − u)⁴(1 + 4u) ≥ (‖Rc‖ + ‖E‖)/‖x‖ (since
(1 + 3u)(1 − 2u²) ≥ 1). Finally ‖r‖ ≤ ‖Rc‖ + ‖Rc − r‖ ≤ ‖Rc‖ + ‖E‖ (Step 3, entrywise |Rc_i − r_i| ≤ E_i, so
‖Rc − r‖ ≤ ‖E‖), and Theorem 1 (exact: expand x in an eigenbasis, ‖r‖² = Σ|c_k|²(λ_k − μ)² ≥ min_k(λ_k − μ)²‖x‖²)
gives an eigenvalue within rel of μ. xl = 0 gives rel = ∞ (`np.where`). ✓ (S5)

### Remark 3 (spec operator)

For the matrix-free spec operator each entry of H x is a sum of at most m = n_terms·2^{L_max} monomial
contributions, each a product of the coupling, ≤ L_max local amplitudes (one rounding each where irrational) and
x_j — at most 2L_max + 1 roundings per contribution and m − 1 in the sum: the inner-product bound γ_w holds with
w = m + 2L_max + 2 (two spare units), which is what `OperatorAdapter` sets (enclosure.py 112); `abs_matvec`
sums the |t̂| |x_j| (construct.py 263–265), which is what Step 2 needs.

## Comparison with section 2 of the original (read after the proof above was written)

Step 1: identical (same decomposition, same constants e_i ≤ g(a_i + q_i); the original's complex bound is
γ_{w+4}, mine γ_{w+3}; both ≤ 2γ_{w+6}). Step 3: identical ((Λ6) is my inequality with the roundings counted as
six including `gamma_dot`'s two; same use of the Step 1 slack for real data and of the factor 2 for complex
data). Step 4: identical ((Λ4), N ∈ {n, 2n}; the original also pins the inequalities exactly on a grid in the
verification script). Step 5: identical (four roundings, (1 + 4u) covers three, the 3u slack of Step 4 pays the
fourth). Remarks (3), (4) as mine.

**Step 2 — GAP for complex data.** The original writes: "the moduli |a_ij|, |x_j| of complex data are themselves
rounded once each, a relative u, absorbed below in the complex g", and then concludes absHX_up_i ≥ a_i(1 + u)
"by (Λ5)". (Λ5) is proved from absHX_i ≥ a_i(1 − γ_w), which holds for real data only; for complex data the
hypot roundings give absHX_i ≥ a_i(1 − γ_{w+2}), and (1 − γ_{w+2})(1 − u)³(1 + 4u)/(1 − γ_{w+1}(1 − u)²) is
1 − O(wu²), not ≥ 1 (my Step 2). The statement (S2) is therefore *not established* for complex data, and the
sentence "absorbed below in the complex g" is a correct remark about Step 3 (where the factor 2 of
g = 2γ_{w+6} covers everything) but does not justify (S2) itself. The certified radius is unaffected: (S3) and
(S5) hold for complex data through the Step 3 slack, as the original's own Step 3 argument shows. Whether (S2)
is *false* for complex data I could not decide: the worst case needs six roundings to go the same way, and the
relative rounding error of each product/quotient is bounded by u divided by its mantissa, so the first-order
budget (w + 5)u against (w + 5)u is tight only for mantissas near 1, where the division and multiplication
round almost exactly; a targeted search (150 tuned cases, moduli just below rounding midpoints, mantissas
1.0–2.0) found the smallest margin positive. Closing the gap: either (a) restate (S2) for real data and, for
complex data, state only absHX_up_i ≥ a_i(1 − γ_{w+2})(1 − u)³(1 + 4u)/(1 − γ_{w+1}(1 − u)²) ≥ a_i(1 − 8wu²),
which is what Step 3 needs (no code change), or (b) use `gw = gamma(w + 3)` for complex data in
`_rounding_bound` (a looser bound, allowed without a proof change; it restores (S2) with margin ≥ u). Recorded in
VERDICTS.md under Required corrections (statement-level; no certified bound affected).

**Remark (outside the hypotheses).** When ‖x‖² overflows (‖x‖ > ≈10¹⁵⁴), `np.linalg.norm` returns inf,
`norm2_lower` returns inf and `rel` = inf/inf = NaN; `enclose` marks the group non-distinct and `certify()`
treats a non-finite radius fail-safe (IMP-22, certify.py 1054–1059). No finite too-small bound is produced;
worth a sentence in the document's hypotheses ("every quantity the code forms is a normal number" excludes it).

**Code mapping (current `dev/3.2`).** Step 1: enclosure.py 343, 346; Step 2–3: `_rounding_bound` 286–302 (gw 291,
division 295, (1 + 4u) 296, |x||μ| 297–298, addition 299, g 300, (1 + 4u) 301); Step 4: fp.py 149–162, used at
351–352, 356; Step 5: 368, 375; constants fp.py 29–30, 50–66, 93–95; spec width enclosure.py 112. All as the
table of section 3 states; rounding directions outward.

**Verdict: GAP** (sub-claim (S2) for complex data not justified; the main statement rel ≥ ‖Ax − μx‖/‖x‖ and
(S3)–(S5) hold; closing change given above).

## Runs

- `verify_thm1_fp-accounting.py --cases 2000 --seed 7`: scalar lemmas 20000 grid points + 12 adversarial,
  rel ≥ exact radius 2000 random + 246 adversarial, stage inequalities 4000 + 480; 0 violations.
- `adversarial_thm1_fp-accounting.py --cases 600 --seed 19`: (S2) real 50 random + 350 adversarial (50 subnormal-x
  cases skipped: outside the standard model, INT-05's domain), (S2) complex 150 tuned cases (no violation found),
  (S3) 50 + 500 (50 skipped), (S4) 100 + 1075, (S5) + Theorem 1 50 + 475 (includes the subnormal-x cases, where
  the INT-05 terms carry the bound), overflow controls 100 (inf/NaN, never a finite too-small bound);
  0 violations.

## Re-derivation of the completion (2026-12-08)

Not a human check. Written from the current statement and the code of branch docs/d62-proofs only; the author's
completed proof not read; the comparison follows below once written.

### Proofs

**(S2) `absHX_up_i` ≥ a_i, real data.** a_i = (|A||x|)_i = Σ_j |a_ij||x_j| over the w_i ≤ w stored entries of
row i. For real data `abs_up` and `modulus_up` are `np.abs`, which is exact (fp.py 268–273, 370–372): the
stored moduli m_ij = |a_ij| and m_j = |x_j| exactly. The code forms `absA @ aX` (enclosure.py 230) =
fl(Σ_j m_ij m_j) with w_i products and w_i − 1 additions, each rounded once. By the corollary of
fp_modulus-up.md (with the no-underflow hypothesis of this document, whose η terms are carried by INT-05 and set
to zero here),

    fl(Σ_j m_ij m_j) ≥ (1 − γ_{w_i}) Σ_j |a_ij||x_j| ≥ (1 − γ_w) a_i.

Line 422 then divides by (1 − gw) with gw = γ_{w+1} ≥ γ_w, so E after line 422 is ≥ a_i, and line 423 multiplies
by (1 + 4u) > 1. Hence `absHX_up_i` ≥ a_i. **Hypotheses:** w ≤ 2²⁶ (checked at line 407), (w+1)u < 1/2, real
stored data, no underflow of the products m_ij m_j (else the corollary's w·2⁻¹⁰⁷⁵, carried by INT-05 as the
document states). AGREES.

**(S2), complex data — the point of the earlier finding.** Previously the moduli came from `np.abs`, whose
complex result is not exact: the earlier re-derivation measured up to 1.88u relative error on one host, so
m_ij ≥ |a_ij| was **not** guaranteed and the two hypot roundings cost two further counts, turning (1 − γ_w)
into (1 − γ_{w+2}) *and* losing the upper-modulus property. The current code takes the moduli from
`fp.abs_up` / `fp.modulus_up` (enclosure.py 223–224, 232; fp.py 267–285, 370–379), for which Lemma M (i) gives
m ≥ |z| unconditionally for finite components. That is the decisive change: with m_ij ≥ |a_ij| and m_j ≥ |x_j|
*as upper bounds*, the corollary applies verbatim and counts **only** the w products and w − 1 additions — the
roundings inside each modulus do not enter, because the corollary never needs m to be close to |z|, only
m ≥ |z|. So

    fl(Σ_j m_ij m_j) ≥ (1 − γ_w) Σ_j m_ij m_j ≥ (1 − γ_w) Σ_j |a_ij||x_j| = (1 − γ_w) a_i,

for complex data as well, where the first inequality is the corollary applied to the non-negative stored moduli
and the second is Lemma M (i) entrywise (both m_ij ≥ |a_ij| ≥ 0 and m_j ≥ |x_j| ≥ 0, so the product is
monotone). The code divides by (1 − γ_{w+3}) ≤ (1 − γ_w) for complex data (line 414, `gamma(width + 3)`), two
counts of slack beyond what the corollary needs. **The earlier finding is answered not by widening the count
but by the moduli becoming upper bounds**: the route (1 − γ_{w+2}) that failed to reach ≥ 1 is replaced by
(1 − γ_w) with the division by (1 − γ_{w+3}). **Hypotheses:** finite components (Lemma M), w ≤ 2²⁶,
(w+3)u < 1/2, no underflow of m_ij m_j (else INT-05's η). AGREES.

**The remaining case: `modulus_up` returns ∞.** Lemma M (iii): m = ∞ only if |z|(1 + 12u) > Ω. Then
`absHX_up_i` = ∞ (or nan where an ∞ meets a 0 factor — the corollary's warning), and E_i = ∞ or nan. Line 496
`norm2_upper` of an ∞ column is ∞; line 509 upper = ∞; line 516 rel = ∞ (or nan); lines 520–521 map nan to ∞.
So a non-finite modulus never yields a finite too-small bound — it yields no bound, which is the fail-safe the
statement needs. **(S2) as an inequality is vacuous there (∞ ≥ a_i) and does not need a hypothesis.**

**The multiplicative chain of `_rounding_bound`.** Lines 422–427 compute
E = g·((absHX/(1−gw))(1+4u) + |x||μ|)(1+4u) with g = γ̇_{w+2}. Each of the five operations is one rounding, each
with the factor (1+4u) applied twice covering four of them; the `aX *= |μ|` (424) and `E += aX` (425) are two
more. (1+4u)² ≥ (1+u)⁵ for u = 2⁻⁵³ (5u + 10u² ≤ 8u + 16u²), so the five roundings of the chain are covered.
Each operand is non-negative, so no cancellation can make a rounded result smaller than the exact one by more
than u relative. AGREES.

### Code

| step | code | check |
|---|---|---|
| guard range | enclosure.py 407 | n, w ≤ 2²⁶ (Λ4, Λ5), else GuardRangeError |
| complex flag | 408 | adapter.complex **or** iscomplexobj(X): a real A with complex x takes the complex γ̇ |
| g = γ̇_{w+2} | 409 | `gamma_dot(width + 2, cplx)` |
| gw | 414 | γ_{w+3} complex, γ_{w+1} real — both ≥ γ_w of the corollary |
| upper moduli of x | 415 | `modulus_up(X)` — Lemma M (i), m_j ≥ |x_j| |
| upper moduli of A | 223 (`abs_up(self.A)`), 118 | Lemma M (i) entrywise, formed once in `__init__` |
| the product | 230 (`absA @ aX`), 232 (spec) | the corollary's w products, w − 1 additions |
| undo the shortfall | 422 (`E /= (1.0 - gw)`) | divides by ≤ (1 − γ_w): E ≥ a_i after this line |
| the chain | 423–427 | (1+4u) twice, `*= g`, `+= |x||μ|` — all in the upward direction |
| non-finite handling | 496, 509, 516, 520–521 | ∞/nan propagate to rel = ∞, never to a finite small radius |

### Comparison with section 2 (read after the above)

The author's Step 2 and my (S2) paragraphs agree line for line on the decisive point: the moduli come from
`fp.modulus_up`/`fp.abs_up`, they are upper bounds by Lemma M (i), and **the corollary charges no rounding for
them**, so the count is the w products and w − 1 additions only, giving absHX_i ≥ a_i(1 − γ_w) for real and
complex data alike. The author states this in the same words ("no rounding is counted for them, by the corollary
there") and records the same history: before 2026-12-03 the moduli came from `numpy.abs`, one rounding was
charged per complex modulus, and that step was the GAP of the independent re-derivation. The author adds a
measurement I gave as 1.88u on one host and the author gives as 2.47u on the reference host — both exceed u, so
`numpy.abs` is not an upper modulus, which is the substance of the earlier finding. Resolution identical.

Where the author is more complete. I treated the division and the multiplication as "two counts of slack" and
stopped. The author closes the inequality explicitly through named scalar lemmas: (Λ3) `gamma(k)` = γ_k(1 + θ₂),
so gw ≥ γ_k(1 − u)²; three roundings on the line (1 − gw, the division, the product with (1 + 4u)) each lose at
most (1 − u); and then (Λ5) for real data with k = w + 1,

    (1 − γ_w)(1 − u)³(1 + 4u) / (1 − γ_{w+1}(1 − u)²) ≥ 1 + u,

and (Λ5′) for complex data with k = w + 3, by monotonicity of the left side in k. My account asserted the
direction without checking that the *computed* `gamma` value is itself large enough; (Λ3) is the step I omitted
and it is needed, because `gamma(k)` could in principle round below γ_k. I adopt (Λ3), (Λ5), (Λ5′). Note that
(Λ5) delivers a *margin* 1 + u, not merely ≥ 1: that margin is what D-02's real case consumes.

Steps 1, 3, 4, 5 are outside my (S2) scope. On Step 3 my "(1+4u)² ≥ (1+u)⁵ covers the five roundings" is the
same accounting the author makes with (Λ6) and the slack E*_i ≥ e_i(1 + u/γ_{w+2}); the author's version carries
the explicit closing condition and is the one to rely on. The author's **erratum of 10 Nov 2026** is a point I
did not have: (Λ6)'s stated closing condition (w + 2)u ≤ 1/3 fails at exactly one integer, w + 2 = ⌊2⁵³/3⌋, and
the correct condition is (w + 2)u ≤ (1 − 5u)/3; likewise (Λ4) with N = 2n fails from n = 84886744. Both are far
outside w, n ≤ 2²⁶, which the code checks at line 407 — so the guard that my Finding 2 called "not stated" is
precisely what makes the lemmas hold, and the author names the same gap in the opposite direction (the author
writes that `enclosure.py`/`fp.py` do *not* check the range; the code at 8a60887+ does check it at line 407, and
that check is what Λ4/Λ6 need).

Non-finite moduli. The author's Theorem U5 text (int05) handles the ∞/nan routes; my (S2) paragraph on
`modulus_up` returning ∞ is consistent with it and the author does not contradict it. Nothing to reconcile.

### Runs

thm1 (S2), `absHX_up_i ≥ (|A||x|)_i` through `abs_matvec`/`_rounding_bound`: checked 26684, observations 1231,
violations 0, exceptions 0. All 1231 observations are cases with a product or a row sum below 2⁻¹⁰²², i.e.
**outside the stated no-underflow hypothesis**; the printed shortfalls are all 0.0 against a tolerance of order
10⁻⁴⁵⁰ (e.g. case 5 row 3: shortfall 0.0 < 1.18979803951e-452), so in every one of them the computed bound still
held — the observation records only that the case left the hypotheses, not that a bound failed. This matches my
Finding 4: no single-entry instance inside the no-underflow hypothesis produces a shortfall, and the underflow
additive term is carried by INT-05.

Negative controls.

- `s2_no_division` (the `E /= (1 − gw)` at line 422 removed): detected 3464 of 3464, tightest true/bound = 1.
  The division is load-bearing exactly as the proof says: without it the bound is attained and then violated.
- `s2_gw_minus_one` (γ_{w+1} lowered to γ_w, real data): detected 0 of 0. **Ill-posed as a detector at this
  resolution, informational as a record.** With the divisor at γ_w the inequality to close becomes (Λ5⁰) of the
  author's D-02 text, (1 − γ_w)(1 − u)³(1 + 4u)/(1 − γ_w(1 − u)²) ≥ 1, which the author proves — so the lowered
  variant is **still a valid bound**, with margin 1 instead of 1 + u. A control that produces a true bound cannot
  be detected by any input; "0 of 0" (no case constructed) understates this: the right description is that the
  control is not a broken variant at all. The author's (Λ5) vs (Λ5⁰) distinction makes this explicit and I take
  it as the resolution of the "expectation not met" for this control.
- There is no control that removes (Λ3)'s (1 − u)² margin; that step is unexercised by the run.

### Findings

1. **(S2) for complex data — RESOLVED.** Upper-bound moduli (Lemma M (i)) plus the corollary charge nothing for
   the modulus roundings; the code's γ_{w+3} is two counts looser than needed. Author and re-derivation agree.
   Counterexample: none.
2. **(Λ3) is needed and I omitted it.** `gamma(k)` is itself computed in binary64; the proof must use
   gw ≥ γ_k(1 − u)² before dividing. The author supplies it. Not a defect of the statement or the code; a defect
   of my earlier paragraph, now corrected. none.
3. **The author's erratum (10 Nov 2026) on (Λ6) and (Λ4).** (Λ6)'s closing condition (w + 2)u ≤ 1/3 fails at the
   single integer w + 2 = 3002399751580330; (Λ4) with N = 2n fails from n = 84886744. Exact counterexamples, both
   outside the guard w, n ≤ 2²⁶ enforced at enclosure.py 407. Inside the hypotheses: none.
4. **Underflow.** 1231 run observations, all below 2⁻¹⁰²² and all with shortfall 0.0; no instance inside the
   no-underflow hypothesis. Observation. none.
5. **`s2_gw_minus_one` detected nothing because the lowered variant is still true** ((Λ5⁰)), not because the
   check is weak. The control should be retired or replaced by one that removes the `(1 + 4u)` of line 423,
   which (Λ5⁰) does need. none.

### Verdict

- **(S2) `absHX_up_i` ≥ a_i, real data:** AGREES — with (Λ3) and (Λ5) added to my account.
- **(S2) `absHX_up_i` ≥ a_i, complex data:** AGREES — the earlier GAP is **RESOLVED** (upper-bound moduli; the
  code's γ_{w+3} keeps two counts of slack, as the author also states).
- **(S2) with a non-finite modulus:** AGREES-WITH-REMARKS — vacuous as an inequality; the fail-safe to rel = ∞
  is in the code (520–521) and not in the statement.

**Verdict: (S2) AGREES for real and complex data; the earlier finding is RESOLVED.** UNVERIFIED (D-12)
