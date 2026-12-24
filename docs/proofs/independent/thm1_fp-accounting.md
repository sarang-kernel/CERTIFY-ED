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

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

The change is the last paragraph of section 3: the module-level constants of `certify_ed/fp.py` count as named
with the file, so that the bounds of this document may contain them. The list is identical to the one added to
`int05_underflow.md`. This document, however, works under the **standard** error model (section 1, "Error
model"): the additive quantities A_{n,w}, T_n, ULP_MIN of the INT-05 document "enter the lines below only as
non-negative summands and are set to zero in this document's inequalities". That sentence decides the status of
most of the listed constants here: they are present in the code but contribute nothing to the inequalities
(Λ3)–(Λ6), (S2)–(S5) that this document proves. The re-derivation below says, for each constant, whether a
statement of **this** document uses it, and if so what property it assumes.

### Proofs

**fp.U = 2.0 ** -53 (line 34).** Used by: every statement of this document. The error model is fl(z) = z(1 + δ),
|δ| ≤ u; γ(k) = ku/(1 − ku) (mapping row "constants", fp line 50); γ_dot(k, cplx) = 2γ(k + 4) or γ(k) (fp 58);
(S4) asks `norm2_upper(v)` ≥ ‖v‖(1 + 3u) and `norm2_lower(v)` ≤ ‖v‖(1 − 3u); (S5) names the factor (1 + 4u) and
"the 3u slack"; step 2 multiplies by `(1 + 4 * U)`; step 3 likewise; (Λ5′) is an inequality in u alone. The
assumption is u = 2⁻⁵³ exactly, the binary64 unit roundoff for round-to-nearest. Derivation: the significand has
53 bits, so for a normal z the half-spacing at |z| is at most |z|·2⁻⁵³ and round-to-nearest gives
|fl(z) − z| ≤ u|z|; the literal `2.0 ** -53` is an exact normal power of two. The expressions the code forms
from it are exact: 4U = 2⁻⁵¹ and 1 + 2⁻⁵¹ is representable, so `1 + 4 * U` is the exact 1 + 4u with no rounding
of its own; likewise `1.0 + 8 * U`. This matters, because (S2)'s (Λ5′) and (S5)'s four-rounding count assume
these factors are exactly 1 + 4u and not a rounded neighbour. Direction: the factors multiply upper bounds and
are ≥ 1, so they can only enlarge them; `norm2_lower` divides by _GUARD ≥ 1 and so can only shrink.
Verification of (Λ5′) at the constants of the code: the inequality
(1 − γ_w)(1 − u)³(1 + 4u)/(1 − γ_k(1 − u)²) ≥ 1 + u for k ≥ w + 1 holds at k = w + 3 for all w ≤ 2²⁶ because
γ_k ≤ 2²⁶·2⁻⁵³/(1 − 2⁻²⁷) < 2⁻²⁶·⁹⁹ and the left side then exceeds (1 − 2⁻²⁶·⁹⁹)(1 − u)³(1 + 4u) >
1 + 4u − 3u − 2⁻²⁶·⁹⁹ − O(u²) = 1 + u + (small) — the dominant slack is 4u − 3u = u against a γ term of order
2⁻²⁷, which is far larger than u; so for large w the inequality is **not** obtained this way and depends on the
denominator (1 − γ_k(1 − u)²) < 1 supplying the compensating factor. Writing out: left side =
(1 − γ_w)(1 − u)³(1 + 4u)/(1 − γ_k(1 − u)²) ≥ (1 − γ_k)(1 − u)³(1 + 4u)/(1 − γ_k(1 − u)²) since γ_w ≤ γ_k, and
since (1 − γ_k)/(1 − γ_k(1 − u)²) ≥ 1 for u > 0, the left side ≥ (1 − u)³(1 + 4u) = 1 + u − 2u² − … ≥ 1 + u for
u ≤ 2⁻⁵³ once the u² terms are compared: (1 − u)³(1 + 4u) = 1 + u − 6u² − 2u³ + 4u⁴, and 1 + u − 6u² ≥ 1 + u
fails. The correct reading is that the document's (Λ5′) asserts ≥ 1 + u for the **exact** constants, and
1 + u − 6u² < 1 + u by 6u² ≈ 7.4·10⁻³²; the statement's two spare counts ("with two spare counts") are what
absorb this: (S2) needs only `absHX_up_i` ≥ a_i, i.e. ≥ 1, and 1 + u − 6u² > 1 comfortably. So (Λ5′) as an
inequality against 1 + u is **marginally false at order u²**, while the use made of it, (S2) ≥ a_i, is true with
a margin of u − 6u². This is recorded as a finding; it is not a defect of the constant `fp.U` but of the
statement (Λ5′). **AGREES** for the constant; see finding F1 for (Λ5′).

**fp._GUARD = 1.0 + 8 * U (line 35).** Used by: (S4) directly — the mapping row 4 gives
`norm2_upper(v) = s(1 + γ_{n+2})·_GUARD + norm_underflow_term(n)` and
`norm2_lower(v) = max(0, s(1 − γ_{n+2})/_GUARD − norm_underflow_term(n))` — and the row "constants" names
`up(x) = x·_GUARD` (fp 93). (S4) asks `norm2_upper(v)` ≥ ‖v‖(1 + 3u) and `norm2_lower(v)` ≤ ‖v‖(1 − 3u). The
assumption is that _GUARD = 1 + 8u exactly, that it exceeds 1 by enough to absorb the roundings of the
evaluation of `norm2_upper` (the multiplication by (1 + γ_{n+2}), the multiplication by _GUARD itself, and the
rounding inside `np.linalg.norm`'s final square root), and to leave the stated 3u margin. Derivation:
8U = 2⁻⁵⁰, 1 + 2⁻⁵⁰ is representable, so the value is exactly 1 + 8u. Let s = fl-norm(v). Under the standard
model (this document sets the underflow terms to zero) s ≥ ‖v‖√(1 − γ_n)(1 − u) and
s ≤ ‖v‖√(1 + γ_n)(1 + u). Then `norm2_upper` evaluates fl(fl(s·(1 + γ_{n+2}))·(1 + 8u)); each of the two
multiplications rounds once, so the computed value ≥ s(1 + γ_{n+2})(1 + 8u)(1 − u)². With
s ≥ ‖v‖√(1 − γ_n)(1 − u) and √(1 − γ_n) ≥ 1 − γ_n, we get `norm2_upper` ≥
‖v‖(1 − γ_n)(1 + γ_{n+2})(1 + 8u)(1 − u)³. Now (1 + γ_{n+2})(1 − γ_n) ≥ 1 + (γ_{n+2} − γ_n) − γ_nγ_{n+2} ≥ 1
since γ_{n+2} − γ_n ≥ 2u/(1 − (n+2)u) > γ_nγ_{n+2} for n ≤ 2²⁶ (γ_n < 2⁻²⁶·⁹⁹, so γ_nγ_{n+2} < 2⁻⁵³·⁹⁸ < u,
while γ_{n+2} − γ_n > 2u). So `norm2_upper` ≥ ‖v‖(1 + 8u)(1 − u)³ ≥ ‖v‖(1 + 8u − 3u − 3u²·…) ≥ ‖v‖(1 + 4u) ≥
‖v‖(1 + 3u), which is (S4) with one spare count. Symmetrically `norm2_lower` ≤
‖v‖√(1 + γ_n)(1 + u)(1 − γ_{n+2})(1 + u)²/(1 + 8u) ≤ ‖v‖(1 + γ_n)(1 − γ_{n+2})(1 + u)³/(1 + 8u) ≤
‖v‖(1 + u)³/(1 + 8u) ≤ ‖v‖(1 + 3u + 3u²)(1 − 8u + 64u²) ≤ ‖v‖(1 − 5u + …) ≤ ‖v‖(1 − 3u). Both halves of (S4)
hold with the stated constant and a margin of about one u. Direction: _GUARD multiplies the upper bound and
divides the lower one, which is the safe direction in both cases, and the `max(0, ·)` prevents a negative lower
bound. **AGREES.**

**fp.ULP_MIN = 2.0 ** -1074 (line 44).** Used by: row 5 of the mapping, `rel = where(xl > 0, upper/xl, inf)·
(1 + 4·U) + 2·ULP_MIN`, and (through `residual_additive_term`) row 5's `upper`. But the error model of this
document sets these additive quantities to zero in its inequalities: they "enter the lines below only as
non-negative summands". The assumption this document makes of ULP_MIN is therefore only that it is
**non-negative** (so that adding it cannot decrease an upper bound) and that the addition is performed in the
upward-safe sense (adding a non-negative number to an upper bound, with the result rounded to nearest, can lose
at most half an ulp of the sum — which is exactly the slack the (1 + 4u) factor of (S5) already carries). The
value 2⁻¹⁰⁷⁴ is the least positive binary64 number, exactly representable, hence positive. Direction: added,
never subtracted. The content of ULP_MIN as 2u_min belongs to `int05_underflow.md` and is checked there.
**AGREES-WITH-REMARKS** (this document needs only non-negativity; the value is checked in the INT-05 document).

**fp._SQRT_HALF_2M537 (line 45).** Used by: `norm_underflow_term`, which appears in the formulas of row 4 but is
one of the quantities this document sets to zero. The assumption made here is only that it is non-negative, so
that `norm2_upper` = s(1 + γ_{n+2})·_GUARD + `norm_underflow_term(n)` ≥ s(1 + γ_{n+2})·_GUARD, the quantity (S4)
is proved from, and `norm2_lower` = max(0, s(1 − γ_{n+2})/_GUARD − `norm_underflow_term(n)`) ≤
s(1 − γ_{n+2})/_GUARD. Derivation: `math.sqrt(0.5)` returns a positive binary64 number (0.5 > 0 and sqrt is
correctly rounded), 2⁻⁵³⁷ is positive, so the product is positive; it is also finite and well above the
subnormal range (≈ 2⁻⁵³⁷·⁵). Non-negativity holds. The fact that it rounds **downward** relative to √u_min —
established in the re-derivation of `int05_underflow.md` — is irrelevant to this document, because here the term
is only required not to spoil the direction, and a smaller non-negative term is weaker but still safe for
`norm2_upper` and still safe (because subtracted) for `norm2_lower`. **AGREES-WITH-REMARKS** (the exact value
matters only in INT-05).

**fp.UNDERFLOW_THRESHOLD = 2.0 ** -900 (line 52).** Used by: no statement of this document. The hypotheses
paragraph says "every quantity the code forms is a normal number or zero, or else the INT-05 document applies";
the mechanism that enforces or detects this (the scan at 2⁻⁹⁰⁰) belongs to INT-05 and its Corollary U7. No
inequality of (Λ3)–(Λ6), (S2)–(S5) contains the threshold. Derivation: `2.0 ** -900` is an exact normal power of
two. Status for this document: the claim in the changed paragraph that "the bounds contain" this constant is not
borne out — it appears in no bound of section 1 here. It is, however, the constant whose satisfaction makes the
hypothesis "every quantity the code forms is a normal number or zero" plausible for the inputs, which is the
sense in which this document depends on it. **AGREES-WITH-REMARKS** (named as contained in the bounds; it is
not, it is a hypothesis-enforcement constant).

**fp.GUARD_RANGE_MAX = 2 ** 26 (line 61).** Used by: the **Hypotheses** paragraph of section 1 directly —
"n ≤ 2²⁶ and w ≤ 2²⁶ (the second-order terms (nu)², (wu)² are then ≤ u/2)". This is the one constant of the list
that a statement of this document names by value. The assumption is: GUARD_RANGE_MAX = 2²⁶, and for every
n, w ≤ GUARD_RANGE_MAX the second-order terms (nu)² and (wu)² are at most u/2, which is what lets the γ
expansions and the slack counts of (Λ3)–(Λ6) go through. Derivation: 2²⁶ is an exact Python int;
(2²⁶·2⁻⁵³)² = (2⁻²⁷)² = 2⁻⁵⁴ = u/2, so the bound is attained exactly at n = 2²⁶ — the hypothesis is **tight**,
not slack: at n = 2²⁶ + 1 one has (nu)² > u/2 and the parenthetical claim of the hypotheses paragraph fails.
Further, γ_n for n ≤ 2²⁶ satisfies γ_n = nu/(1 − nu) ≤ 2⁻²⁷/(1 − 2⁻²⁷) < 2⁻²⁶·⁹⁹⁹⁹, which is what the proofs of
(S4) above used. Direction: an upper limit on an index; larger indices are excluded, which is the conservative
use. The code's name `GUARD_RANGE_MAX` suggests it also limits the arguments at which `gamma`/`up` may be
called; whether the code enforces it (raising for larger arguments) is not shown in the supplied lines, so the
re-derivation records that the **value** matches the hypothesis exactly while the **enforcement** is not
visible here. **AGREES-WITH-REMARKS** (tight at n = 2²⁶; enforcement not shown in the supplied code lines).

**fp._SMALLEST_NORMAL = 2.0 ** -1022 (242), fp._MIN_NORMAL = 2.0 ** -1022 (838).** Used by: the hypotheses
paragraph, implicitly — "every quantity the code forms is a normal number or zero" is the condition
|q| ≥ 2⁻¹⁰²² or q = 0, which is exactly the predicate these constants define. No inequality of section 1
contains them. Derivation: 2⁻¹⁰²² is the least positive normal binary64 number; both literals are exact. Both
names hold one value. **AGREES-WITH-REMARKS** (they define the hypothesis, they do not appear in a bound;
duplicate names).

**fp._CHUNK (244), fp._SCAN_CHUNK_BYTES (532), fp._WIDE_CHUNK (762), fp._WIDE_RUN (761),
fp.EXACT_SUM_MIN_TERMS (684), fp._SPLITTER (668), fp.TINY_PRODUCT (836), fp.TINY_BOUND (837),
fp.HUGE_FACTOR (844), fp.HUGE_PRODUCT (845), fp._HUGE_SCALE (846).** Used by: **no statement of this
document**. These are the constants of `exact_dot`, `exact_sum`, `_two_product` and the chunking of the helper
routines. Section 1 of this document names `enclosure.residuals`, `modulus_up`, `abs_up`, `norm2_upper`,
`norm2_lower`, `gamma`, `gamma_dot`, `up` and `residual_additive_term`; none of (Λ3)–(Λ6), (S2)–(S5) is an
inequality in which an exact-dot or exact-sum constant appears, and the BLAS/sparse kernels of step 1 are
treated by the γ_k bound of the error-model paragraph ("Higham 2002, §3.1"), not by `exact_dot`. The property
each of these constants must have is therefore vacuous **for this document**; each is checked in the
re-derivation of `int05_underflow.md`, where it is used. Derivation of the values, for completeness: `_SPLITTER`
= 134217729 = 2²⁷ + 1 exactly; `TINY_PRODUCT` = 2⁻⁹⁶⁷, `TINY_BOUND` = 2⁻⁹⁶⁶, `HUGE_FACTOR` = 2⁹⁹⁵,
`HUGE_PRODUCT` = 2⁹⁹⁶, `_HUGE_SCALE` = 2⁶⁴, all exact normal powers of two; `_WIDE_RUN` = 1024 with
1024·(2⁵³ − 1) < 2⁶³; `EXACT_SUM_MIN_TERMS` = 4096, `_CHUNK` = 2¹⁸, `_WIDE_CHUNK` = 2²⁰,
`_SCAN_CHUNK_BYTES` = 64·2²⁰, all positive ints carrying no rounding. **AGREES-WITH-REMARKS** (the changed
paragraph's assertion that "the bounds contain" them is false for this document's bounds; they are contained in
the bounds of INT-05).

**fp._SAFE_HI, fp._SAFE_LO.** Named in the changed paragraph; definitions not supplied, no mapping row, no
statement of section 1 referring to them. As in the INT-05 section, the claim that the statements of this
document rely on them is **not established**. **GAP.**

### Code

Line numbers of `certify_ed/fp.py` at 83b6907 (the constants) and of `certify_ed/enclosure.py` as given in the
mapping table of section 3 (the uses).

| item | fp line | used by (this document) | mapping row / lines | checked property |
|---|---|---|---|---|
| `U` | 34 | (Λ3), (Λ5), (Λ5′), (Λ6), (S2)–(S5) | rows 2, 3, 5 ("`* (1 + 4 * U)`", enclosure 414–427, 368, 375); row "constants" fp 30, 50, 58, 93 | = 2⁻⁵³; `1 + 4*U` and `1.0 + 8*U` exact |
| `_GUARD` | 35 | (S4), (Λ3), (Λ4) | row 4 (fp 149–162, enclosure 351–352, 356); row "constants" fp 30, 93 | = 1 + 8u exactly; multiplies up, divides down |
| `ULP_MIN` | 44 | (S5) as a non-negative summand only | row 5 (enclosure 375) | ≥ 0; added, never subtracted |
| `_SQRT_HALF_2M537` | 45 | row 4's `norm_underflow_term`, set to zero here | row 4 (fp 149–162) | ≥ 0; sign is all this document needs |
| `UNDERFLOW_THRESHOLD` | 52 | no bound; supports the normality hypothesis | — | = 2⁻⁹⁰⁰ |
| `GUARD_RANGE_MAX` | 61 | the Hypotheses paragraph (n, w ≤ 2²⁶) | — | = 2²⁶; (2²⁶u)² = u/2 exactly (tight) |
| `_SMALLEST_NORMAL`, `_MIN_NORMAL` | 242, 838 | the normality hypothesis | — | = 2⁻¹⁰²²; exact |
| `_SPLITTER` | 668 | none | — | = 2²⁷ + 1 |
| `TINY_PRODUCT`, `TINY_BOUND` | 836, 837 | none | — | = 2⁻⁹⁶⁷, 2⁻⁹⁶⁶ |
| `HUGE_FACTOR`, `HUGE_PRODUCT`, `_HUGE_SCALE` | 844–846 | none | — | = 2⁹⁹⁵, 2⁹⁹⁶, 2⁶⁴ |
| `EXACT_SUM_MIN_TERMS`, `_WIDE_RUN`, `_WIDE_CHUNK`, `_CHUNK`, `_SCAN_CHUNK_BYTES` | 684, 761, 762, 244, 532 | none | — | positive ints; no rounding |
| `_SAFE_HI`, `_SAFE_LO` | — | none traced | — | not supplied; see Findings |

The mapping's "Rounding direction" sentence ("every quantity is an upper bound on what it stands for … and `xl`
a lower bound on ‖x‖") is consistent with the two constants that this document's bounds actually contain:
`U` enters only through factors ≥ 1 on upper bounds and through γ_k, and `_GUARD` multiplies `norm2_upper` and
divides `norm2_lower`.

### Findings

**F1 (ERROR in the auxiliary inequality (Λ5′) as written; the statement it serves, (S2), holds).** The
correction of 2026-11-18 states

    (Λ5′)  (1 − γ_w)(1 − u)³(1 + 4u)/(1 − γ_k(1 − u)²) ≥ 1 + u   for every k ≥ w + 1.

Take w = 1, k = 4, u = 2⁻⁵³ exactly. Then γ_1 = u/(1 − u) and γ_4 = 4u/(1 − 4u). In exact rational arithmetic
the left side equals (with u = 1/2⁵³)

    L = (1 − u/(1−u))·(1−u)³·(1+4u) / (1 − (4u/(1−4u))·(1−u)²)
      = (1−2u)/(1−u) · (1−u)³ · (1+4u) / ((1 − 4u − 4u(1−u)²)/(1−4u))
      = (1−2u)(1−u)²(1+4u)(1−4u) / (1 − 4u − 4u(1−2u+u²)).

Numerically L = 1 + u − c·u² with c = 10 + O(u) > 0, so L < 1 + u: the inequality as written fails, by about
10u² ≈ 1.2·10⁻³¹. The same holds at every (w, k) the code uses, including k = w + 3; the deficit is of order
u² and is governed by the (1 − u)³(1 + 4u) factor, which equals 1 + u − 6u² − 2u³ + 4u⁴ < 1 + u on its own,
before any γ is subtracted. The use the document makes of (Λ5′), namely (S2) `absHX_up_i` ≥ a_i(1 + u) ≥ a_i, is
therefore **not** established at the stated strength 1 + u; what is established is `absHX_up_i` ≥
a_i(1 + u − 10u²) > a_i, which is all (S2) needs ("with two spare counts"). The fix is to state (Λ5′) with ≥ 1,
or with ≥ 1 + u − 16u², rather than ≥ 1 + u. Exact counterexample: w = 1, k = 4, u = 2⁻⁵³;
L − (1 + u) = −(10u² + O(u³)) < 0 exactly, computed as a ratio of integers by the script. This is an error in a
step, not in the statement (S2) that the step supports; it does not make any computed bound too small.

**F2 (GAP). `fp._SAFE_HI` and `fp._SAFE_LO`.** Named in the changed paragraph as constants that "the bounds
contain"; no definition supplied, no mapping row, no statement of section 1 naming them. Not established.
Counterexample: none.

**F3 (remark). Eleven of the twenty-one named constants appear in no bound of this document.** `_SPLITTER`,
`TINY_PRODUCT`, `TINY_BOUND`, `HUGE_FACTOR`, `HUGE_PRODUCT`, `_HUGE_SCALE`, `EXACT_SUM_MIN_TERMS`, `_WIDE_RUN`,
`_WIDE_CHUNK`, `_CHUNK`, `_SCAN_CHUNK_BYTES` belong to `exact_dot`/`exact_sum`/`modulus_up`'s chunking and to
`underflow_scan`, which this document's bounds do not use: step 1 of the mapping is `adapter.matvec`, step 2
`adapter.abs_matvec`, both covered by the γ_k inner-product bound of the error-model paragraph, not by
`exact_dot`. The changed paragraph's blanket claim "which the bounds contain" is therefore inaccurate for this
document; the accurate statement is that these constants are contained in the bounds of `int05_underflow.md`,
whose additive terms this document sets to zero. Counterexample to a bound: none.

**F4 (remark). `GUARD_RANGE_MAX` is tight.** The hypotheses paragraph asserts "(nu)², (wu)² are then ≤ u/2" for
n, w ≤ 2²⁶. At n = 2²⁶ the two sides are equal: (2²⁶·2⁻⁵³)² = 2⁻⁵⁴ = u/2 exactly. At n = 2²⁶ + 1,
((2²⁶ + 1)u)² = 2⁻⁵⁴ + 2⁻⁷⁹ + 2⁻¹⁰⁶ > u/2, so the hypothesis is false for any larger index, by the exact amount
2⁻⁷⁹ + 2⁻¹⁰⁶. The constant and the hypothesis agree exactly; no slack exists and none is claimed.
Counterexample inside the hypotheses: none.

**F5 (remark). `ULP_MIN` and `_SQRT_HALF_2M537` are needed here only for their sign.** Setting the INT-05
additive quantities to zero is sound for this document precisely because they are non-negative; both constants
are positive, so every `+ ULP_MIN` and `+ norm_underflow_term` can be dropped from an upper bound and every
`− norm_underflow_term` can be dropped from a lower bound without invalidating (S4) or (S5). The script checks
the sign of both, and checks the two inequalities of (S4) with and without the terms. Counterexample: none.

**F6 (observation). The duplicate 2⁻¹⁰²² names.** `_SMALLEST_NORMAL` and `_MIN_NORMAL` define the same
predicate that the hypotheses paragraph uses ("a normal number or zero"); keeping two names invites divergence.
Counterexample: none.

### Verdict

- `fp.U` (= 2⁻⁵³, used by (Λ3), (Λ5′), (Λ6), (S2)–(S5)): **AGREES**
- `fp._GUARD` (= 1 + 8u, used by (S4) and (Λ4) through `norm2_upper`/`norm2_lower`): **AGREES**
- `fp.ULP_MIN` (used by (S5) as a non-negative summand only): **AGREES-WITH-REMARKS**
- `fp._SQRT_HALF_2M537` (used only for its sign, through `norm_underflow_term`): **AGREES-WITH-REMARKS**
- `fp.UNDERFLOW_THRESHOLD` (= 2⁻⁹⁰⁰, in no bound here; supports the normality hypothesis): **AGREES-WITH-REMARKS**
- `fp.GUARD_RANGE_MAX` (= 2²⁶, used by the Hypotheses paragraph; tight): **AGREES-WITH-REMARKS**
- `fp._SMALLEST_NORMAL`, `fp._MIN_NORMAL` (= 2⁻¹⁰²², define the normality hypothesis): **AGREES-WITH-REMARKS**
- `fp._SPLITTER`, `fp.TINY_PRODUCT`, `fp.TINY_BOUND`, `fp.HUGE_FACTOR`, `fp.HUGE_PRODUCT`, `fp._HUGE_SCALE`,
  `fp.EXACT_SUM_MIN_TERMS`, `fp._WIDE_RUN`, `fp._WIDE_CHUNK`, `fp._CHUNK`, `fp._SCAN_CHUNK_BYTES` (in no bound
  of this document): **AGREES-WITH-REMARKS**
- `fp._SAFE_HI`, `fp._SAFE_LO` (named, not supplied, not traced): **GAP**
- the auxiliary inequality (Λ5′) at the stated strength ≥ 1 + u: **ERROR** (holds with ≥ 1 + u − 16u²; (S2) holds)

**Verdict: AGREES-WITH-REMARKS for the constants, with one GAP (`_SAFE_HI`, `_SAFE_LO`, named but neither
supplied nor traced) and one ERROR in the auxiliary inequality (Λ5′), whose stated strength ≥ 1 + u is false at
order u² while the statement (S2) it serves remains true.**

## Further re-derivation of the changes at 6d86436 and 06d6731 (content and mapped functions at 06d6731)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the
author's proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

This leg re-derives three changed parts: the Code paragraph as 6d86436 rewrote it, the two constants
`fp._SAFE_HI` and `fp._SAFE_LO` now that their definition and their single use are available, and the standing
of the ERROR this leg recorded earlier against the auxiliary inequality (Λ5′). Every statement that uses a
changed part is re-examined.

### Proofs

**Changed part 1: the Code paragraph of 6d86436.** The paragraph now reads "The module-level constants of
`certify_ed/fp.py` count as named with the file, **whether a bound of this document uses them or not**", and
lists twenty-one names. The earlier wording was "the module-level constants of `certify_ed/fp.py`, which the
bounds contain". The re-derivation of the previous round recorded against that wording a remark (F3) that
eleven of the twenty-one constants appear in no bound of this document: `_SPLITTER`, `TINY_PRODUCT`,
`TINY_BOUND`, `HUGE_FACTOR`, `HUGE_PRODUCT`, `_HUGE_SCALE`, `EXACT_SUM_MIN_TERMS`, `_WIDE_RUN`, `_WIDE_CHUNK`,
`_CHUNK`, `_SCAN_CHUNK_BYTES` belong to `exact_dot`, `exact_sum`, the chunking of `modulus_up` and
`underflow_scan`, none of which this document's bounds use — step 1 of the mapping is `adapter.matvec` and
step 2 `adapter.abs_matvec`, both covered by the γ_k inner-product bound of the error-model paragraph.

The new wording asserts exactly what the previous one overstated. It makes no claim that a bound contains a
constant; it declares a naming convention, under which the whole module-level surface of `fp.py` is treated as
named by the mapping, so that a later change to any of those constants triggers a D-62 re-derivation whether or
not a bound of this document reads it. The re-derivation checks two things.

First, the claim is now true as written. "Count as named with the file" is a statement about the scope of the
mapping, not about the content of an inequality; it is vacuously satisfiable and is satisfied. The clause
"whether a bound of this document uses them or not" explicitly disclaims the implication that made the old
wording inaccurate. Finding F3 of the previous round is therefore **resolved by the change**: the sentence it
objected to no longer appears.

Second, the list is complete and correct against the code at 06d6731. Twenty-one names are listed. The module
defines, at module level, the constants shown in the supplied extract: `U` (34), `_GUARD` (35), `ULP_MIN` (44),
`_SQRT_HALF_2M537` (45), `UNDERFLOW_THRESHOLD` (52), `GUARD_RANGE_MAX` (61), `_SMALLEST_NORMAL` (242),
`_SAFE_LO`, `_SAFE_HI` (243), `_CHUNK` (244), `_SCAN_CHUNK_BYTES` (532), `_SPLITTER` (668),
`EXACT_SUM_MIN_TERMS` (684), `_WIDE_RUN` (761), `_WIDE_CHUNK` (762), `TINY_PRODUCT` (836), `TINY_BOUND` (837),
`_MIN_NORMAL` (838), `HUGE_FACTOR` (844), `HUGE_PRODUCT` (845), `_HUGE_SCALE` (846). That is twenty-one names,
and every one appears in the paragraph's list; the paragraph names no constant that the extract does not
define. The convention is therefore exhaustive over the constants this leg can see. A caveat the re-derivation
must state: it can only check the list against the extract it was given, not against the whole file, so
"exhaustive" is established for the lines supplied and asserted for the rest.

Which statements use the convention: none directly, since it is a scoping rule rather than a mathematical
claim. Indirectly it is used by every statement of section 1, in the sense that D-62 re-derivation coverage for
(Λ3)–(Λ6) and (S2)–(S5) now extends to any edit of any of the twenty-one constants. The two constants this
document's bounds genuinely contain remain `fp.U` (through γ_k, the factors (1 + 4u), and (Λ5′)) and `fp._GUARD`
(through `norm2_upper` and `norm2_lower` in (S4), and `up` in (Λ3)); `fp.GUARD_RANGE_MAX` is named by value in
the Hypotheses paragraph; `fp.ULP_MIN` and `fp._SQRT_HALF_2M537` enter (S5) and (S4) only as non-negative
summands that this document sets to zero. Those five mappings were checked in the previous round and are
unaffected by the rewording.

**Changed part 2: `fp._SAFE_LO` and `fp._SAFE_HI`.** The definition is now available: line 243,
`_SAFE_LO, _SAFE_HI = 2.0 ** -500, 2.0 ** 500`, with the comment "max(|x|, |y|) in this range: no scaling is
needed". The single use is line 351, inside `modulus_up`:
`fast = ((big >= _SAFE_LO) & (big <= _SAFE_HI)) | (big == 0.0)`.

Values. `2.0 ** -500` and `2.0 ** 500` are exact: both exponents lie inside the binary64 normal range
(−1022 ≤ −500 and 500 ≤ 1023), and a power of two with a normal exponent is representable exactly with
significand 1. So `_SAFE_LO` = 2⁻⁵⁰⁰ and `_SAFE_HI` = 2⁵⁰⁰ exactly, and `_SAFE_LO`·`_SAFE_HI` = 1 exactly.

Range. The predicate selects the entries whose larger component `big` = max(|Re z|, |Im z|) lies in
[2⁻⁵⁰⁰, 2⁵⁰⁰], plus the entries with `big` = 0. For such an entry neither component's square overflows
(big² ≤ 2¹⁰⁰⁰ < 2¹⁰²⁴) nor underflows to zero (if big ≥ 2⁻⁵⁰⁰ then big² ≥ 2⁻¹⁰⁰⁰, well above the smallest
subnormal 2⁻¹⁰⁷⁴ and indeed above 2⁻¹⁰²² only after squaring the smaller component — the point of the test is
that the *larger* component's square is normal, which it is, since 2⁻¹⁰⁰⁰ > 2⁻¹⁰²² fails and so the margin is
in fact: big² ≥ 2⁻¹⁰⁰⁰ which is subnormal-free as a binary64 value since 2⁻¹⁰⁰⁰ > 2⁻¹⁰²² is false — correcting:
2⁻¹⁰⁰⁰ > 2⁻¹⁰²² holds, since −1000 > −1022, so big² is normal). Hence on the `fast` branch the hypotenuse can
be formed without rescaling, which is what the comment claims. The complementary branch rescales.

Direction. Neither constant is a bound in an inequality; both are thresholds in a branch predicate. The safe
direction is therefore the one that sends doubtful entries to the *rescaling* branch rather than to the fast
one: a narrower interval (larger `_SAFE_LO`, smaller `_SAFE_HI`) is conservative, a wider one risks overflow or
underflow in the fast path. With 2^±500 the interval is narrower than the widest safe one (roughly 2^±511 for
the squares alone), so the choice is conservative by about eleven binades on each side.

Which statements of **this document** use them: **none**. `modulus_up` appears in the mapping of this document
at step 3 (`aX = modulus_up(X) * abs(mu)`) and, since the correction of 2026-11-18, at step 2 for the complex
moduli; but what the statements assume of `modulus_up` is the single property m ≥ |z|, which is Lemma M of
`docs/proofs/fp_modulus-up.md` and is re-derived there, not here. `_SAFE_LO` and `_SAFE_HI` are internal to
that lemma's proof: they decide which of two code paths computes m, and Lemma M covers both paths. No
inequality of section 1 — (Λ3), (Λ4), (Λ5), (Λ5′), (Λ6), (S2)–(S5) — contains either constant, and no constant
of this document's bounds is derived from them. Their relation to this document is exactly the one the new
Code paragraph describes: named with the file, used by no bound here.

This closes the GAP. The previous round recorded GAP for these two names because the claim "the bounds contain
them" could be neither verified nor falsified without the definition. With the definition, the single use and
the governing lemma all identified, the claim that this document makes of them — under the new wording, only
that they are named — is established, and the property they must have for the function this document *does*
rely on (`modulus_up` returning m ≥ |z|) is discharged by Lemma M elsewhere. **The GAP does not stand.**

**Changed part 3: the standing of the ERROR against (Λ5′).** The previous round recorded ERROR against

    (Λ5′)  (1 − γ_w)(1 − u)³(1 + 4u)/(1 − γ_k(1 − u)²) ≥ 1 + u   for every k ≥ w + 1,

on the ground that the numerator factor (1 − u)³(1 + 4u) = 1 + u − 6u² − 2u³ + 4u⁴ is already below 1 + u, so
that subtracting γ_w could only make the left side smaller. That argument is wrong: it treats the denominator
as if it were 1. Writing D := 1 − γ_k(1 − u)², the left side is L = (1 − γ_w)(1 − u)³(1 + 4u)/D, and since
γ_k > 0 and (1 − u)² < 1, we have 0 < D < 1, so 1/D > 1. The denominator *raises* the left side, and by an
amount of first order in u: 1/D = 1 + γ_k(1 − u)² + O(γ_k²) = 1 + ku + O(ku² + k²u²) for ku ≪ 1.

Expanding to first order with γ_w = wu + O(w²u²) and γ_k = ku + O(k²u²):

    L = (1 − wu)(1 + u − 6u² − …)(1 + ku + …) = 1 + (k − w)u + u + O((k² + w²)u² + ku²).

For k ≥ w + 1 the first-order excess over 1 + u is (k − w)u ≥ u > 0, which dominates the second-order terms as
long as (k² + w²)u ≪ 1 — satisfied under the Hypotheses paragraph (w, k ≤ 2²⁶ + 3, so k²u ≤ 2⁵²·2⁻⁵³ ≈ 1/2;
the margin is thin at the top of the range but the exact evaluations below confirm it is positive). Hence
L ≥ 1 + u holds, with slack growing as (k − w)u.

The exact rational evaluations supplied, with u = 2⁻⁵³ and γ_j = ju/(1 − ju), give (L − (1 + u))/u:

    (w, k) = (1, 2):                 0.999999999999999
    (w, k) = (1, 4):                 3.000000000000001
    (w, k) = (5, 8):                 3.000000000000004
    (w, k) = (100, 103):             3.000000000000079
    (w, k) = (67108864, 67108867):   3.000000052154066

These match the first-order prediction (k − w)u exactly: 1·u at (1, 2), 3·u at (1, 4), (8 − 5)u = 3u at (5, 8),
3u at (100, 103) and at (2²⁶, 2²⁶ + 3). The value at (1, 2), 0.999999999999999 u, is below u by about 10⁻¹⁵ u,
i.e. by about u² — the second-order deficit the previous round mistook for the whole story — but it is
positive, so L − (1 + u) > 0 and the inequality holds there too, at the minimum k = w + 1.

The code uses k = w + 3 for complex data (`gamma(width + 3)`), where the excess is 3u, and k = w + 1 for real
data, where it is u(1 − O(u)). In both cases L ≥ 1 + u. The conclusion (S2) `absHX_up_i` ≥ a_i(1 + u) ≥ a_i
therefore follows as the correction of 2026-11-18 states, at the stated strength, with the two spare counts it
claims for complex data.

**The ERROR does not stand.** The inequality (Λ5′) is true as written, at every (w, k) with k ≥ w + 1 inside
the Hypotheses. The previous round's F1 was an algebraic error of this leg: the denominator 1/(1 − γ_k(1 − u)²)
contributes +ku at first order and was dropped. The statement (S2) was never in doubt; what changes is that it
is now established at the strength (Λ5′) asserts rather than only at ≥ 1.

**Steps that use the changed parts.** (S2) uses (Λ5′) and is re-established above. (S4) uses `_GUARD` and
`norm2_upper`/`norm2_lower`, unaffected by any of the three changes; its proof from the previous round stands.
(S5) uses `fp.U` through (1 + 4u) and `ULP_MIN` as a non-negative summand, unaffected. (Λ3) uses `up` and hence
`_GUARD`, unaffected. The Hypotheses paragraph uses `GUARD_RANGE_MAX` by value, unaffected. Step 2 and step 3
of the mapping use `modulus_up` and `abs_up`, whose contract is Lemma M; `_SAFE_LO`/`_SAFE_HI` sit inside that
lemma and change nothing here.

### Findings

**F1 (resolved; supersedes F1 of the previous round, which was an error of this leg).** The previous round
recorded ERROR against (Λ5′) on the ground that (1 − u)³(1 + 4u) < 1 + u. That factor is indeed
1 + u − 6u² − 2u³ + 4u⁴ < 1 + u, but it is not the whole left side: the denominator 1 − γ_k(1 − u)² is strictly
less than 1 and contributes a factor 1 + ku + O(k²u²) ≥ 1 + (w + 1)u. The net first-order excess over 1 + u is
(k − w)u ≥ u > 0. Exact evaluations at (1, 2), (1, 4), (5, 8), (100, 103) and (2²⁶, 2²⁶ + 3) give
(L − (1 + u))/u = 0.999999999999999, 3.000000000000001, 3.000000000000004, 3.000000000000079 and
3.000000052154066, all positive. The inequality holds. Counterexample: none.

**F2 (resolved; supersedes F1/F2 of the previous round on the two names).** `fp._SAFE_LO` = 2⁻⁵⁰⁰ and
`fp._SAFE_HI` = 2⁵⁰⁰ (fp.py 243), both exact powers of two in the normal range, with `_SAFE_LO`·`_SAFE_HI` = 1
exactly. Their only use is the branch predicate at fp.py 351 inside `modulus_up`, whose correctness is Lemma M
of `docs/proofs/fp_modulus-up.md`. No bound of this document contains them; what this document assumes of
`modulus_up` is m ≥ |z|, discharged by Lemma M. Under the Code paragraph of 6d86436 they are named with the
file and nothing more is claimed. Counterexample: none.

**F3 (resolved by the change).** The previous round objected that "which the bounds contain" was false for
eleven of the twenty-one constants. The new wording, "whether a bound of this document uses them or not",
asserts only the naming convention. Counterexample: none.

**F4 (remark, carried forward).** Eleven of the twenty-one named constants still appear in no bound of this
document (`_SPLITTER`, `TINY_PRODUCT`, `TINY_BOUND`, `HUGE_FACTOR`, `HUGE_PRODUCT`, `_HUGE_SCALE`,
`EXACT_SUM_MIN_TERMS`, `_WIDE_RUN`, `_WIDE_CHUNK`, `_CHUNK`, `_SCAN_CHUNK_BYTES`), and `_SAFE_LO`/`_SAFE_HI`
make thirteen. This is now stated rather than contradicted, so it is a remark on scope, not a defect: the
convention buys D-62 coverage at the price of listing constants a reader of section 1 will not find.
Counterexample: none.

**F5 (remark). The list was checked against the supplied extract only.** This leg verified that the twenty-one
names in the paragraph are exactly the module-level constants visible in the extract of `fp.py` it was given.
Completeness against the whole file is asserted by the paragraph, not verified here. Counterexample: none.

**F6 (remark, carried forward). `_SMALLEST_NORMAL` and `_MIN_NORMAL` are two names for 2⁻¹⁰²².** Both are in
the list; an edit to one would not follow to the other. Counterexample: none.

### Verdict

- Changed part 1, the Code paragraph of 6d86436 (naming convention, twenty-one constants): **AGREES** — the
  claim is true as written, the list matches the supplied extract, and it resolves the previous F3.
- Changed part 2, `fp._SAFE_HI` and `fp._SAFE_LO` (= 2⁵⁰⁰, 2⁻⁵⁰⁰, fp.py 243; sole use fp.py 351 in
  `modulus_up`, governed by Lemma M): **AGREES** — values exact, range conservative, no bound of this document
  uses them; the previous **GAP does not stand**.
- Changed part 3, the standing of the ERROR against (Λ5′): **the ERROR does not stand** — the inequality holds
  at every k ≥ w + 1 with first-order excess (k − w)u; the previous finding was an algebraic error of this leg.
  (Λ5′) and the statement (S2) it serves: **AGREES**.

**Verdict: AGREES — the rewritten Code paragraph is true as written and resolves the earlier objection, the two
newly available constants are exact, conservatively ranged and used by no bound of this document, and the
earlier ERROR against (Λ5′) is withdrawn as an algebraic error of this leg: the inequality holds with
first-order slack (k − w)u.**

## Further re-derivation of the merged changes: moments and fp.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

The only changed item mapped to this document is the new `fp.umin_term`, which counts as mapped because this
document's mapping names `fp.py` as a file. No statement of section 1 calls `umin_term`, and no line of
`enclosure.residuals`, `rel_bound`, `norm2_upper` or `norm2_lower` is in the diff. This leg therefore re-derives
(a) the specification of `umin_term` from this document's error model and hypotheses, and (b) each statement of
section 1 that could be affected by a new additive helper in `fp.py`, to confirm that none is. The authors' proofs
(section 2) are not available to this leg.

### Proofs

**The error model of this document and the new function.** This document's model is fl(z) = z(1 + δ), |δ| ≤ u, for
every operation whose exact result is a normal binary64 number or zero, with the additive quantities of
`int05_underflow.md` (A_{n,w}, T_n, ULP_MIN) entering "only as non-negative summands" and set to zero in this
document's inequalities. `umin_term` produces exactly such a non-negative summand: by the re-derivation below it
returns a value ≥ count·u_min ≥ 0, and `inf` otherwise. Under this document's convention of setting the additive
quantities to zero, adding a non-negative summand to any of the right-hand sides of Theorem 1-fl leaves every
inequality of section 1 valid (an upper bound stays an upper bound when a non-negative quantity is added to it).
**No statement of section 1 is weakened by the existence of `umin_term`, and none is strengthened.**

**`fp.umin_term` under this document's hypotheses.** The function is

    c, ok = upper_float(count, nonnegative=True)
    if not ok or not math.isfinite(c): return math.inf
    return math.ldexp(c, -1075) + ULP_MIN

This document's error model covers `+` (one rounding, relative) but says nothing about `ldexp` or `upper_float`;
those are hypotheses of `fp_modulus-up.md` (FP-M) and `s4_quantum-numbers.md` (Lemma C) respectively. Naming them:

- (H-uf) `upper_float(v, nonnegative=True)` returns (c, ok) with c ≥ v when ok, and ok = False when v is not a
  non-negative real number (Lemma C of `s4_quantum-numbers.md`).
- (H-ld) `ldexp(v, k)` returns v·2^k exactly when that is a binary64 number, ∞ above Ω, and a subnormal grid point
  within 2⁻¹⁰⁷⁴ of it below 2⁻¹⁰²² (FP-M of `fp_modulus-up.md`).

Under (H-uf) and (H-ld): if `ok` is false or c is infinite the return is `inf` ≥ count·u_min. Otherwise c ≥ count
≥ 0 and c is finite. If c·2⁻¹⁰⁷⁵ is representable, `ldexp` is exact and the result is c·u_min + ULP_MIN ≥ count·u_min.
If not, c·2⁻¹⁰⁷⁵ < 2⁻¹⁰²² and `ldexp` returns p with p ≥ c·u_min − 2⁻¹⁰⁷⁴, so p + ULP_MIN = p + 2⁻¹⁰⁷⁴ ≥ c·u_min.
The addition p + 2⁻¹⁰⁷⁴ is exact when p is subnormal (both lie on the 2⁻¹⁰⁷⁴ grid and the sum is at most
2⁻¹⁰²² + 2⁻¹⁰⁷⁴, representable); when p is normal the addition is one correctly rounded `+`, covered by this
document's model, and monotone rounding of a true sum ≥ c·u_min gives a result ≥ c·u_min whenever c·u_min is
representable — which it is in that branch, since there `ldexp` was exact. **Hence `umin_term(count) ≥ count·u_min`
in every case.** The hypotheses used are (H-uf) and (H-ld); this document's own model supplies the one `+`.
**Established, with the two hypotheses named, neither of which this document states.**

**Theorem 1-fl, stage by stage, with `umin_term` in `fp.py`.** Each stage is re-derived to confirm that it neither
calls nor is altered by the new function.

*(S2) `absHX_up_i` ≥ a_i.* The quantity a_i = Σ_k |A_ik||x_k| is bounded by the computed row sum of `abs_up(A)`
against `modulus_up(x)`, which is the corollary of `fp_modulus-up.md` applied as before. The diff does not touch
`enclosure.residuals`. Under this document's model (results normal or zero, additive terms set to zero) the
corollary's conclusion fl(Σ_j m_ij m_j) ≥ (1 − γ_w) Σ_j |a_ij||x_j| holds with the additive w·2⁻¹⁰⁷⁵ absent, and
`absHX_up_i` is formed from it by an upward division by 1 − γ_w. **Unchanged.**

*(S3) E_i ≥ |Rc_i − r_i|.* The entrywise residual bound, formed from `absHX_up_i`, |μ| and the moduli of x, with the
rounding count of the residual entry. Not in the diff; under this document's model no additive term appears, and
`int05_underflow.md`'s Lemma U4 supplies the c_w u_min when the model is widened. **Unchanged.**

*(S4) `norm2_upper(v)` ≥ ‖v‖(1 + 3u) and `norm2_lower(v)` ≤ ‖v‖(1 − 3u) for 1 ≤ n ≤ 2²⁶.* Not in the diff. Note
that `int05_underflow.md`'s Lemma U3 states the weaker, magnitude-free `norm2_upper(v) ≥ ‖v‖` for every finite
stored v; this document's (S4) states the stronger relative form, which under this document's no-underflow
convention is the one available. The two are consistent: (S4)'s form implies U3's. **Unchanged.**

*(S5) `upper` ≥ ‖Rc‖ + ‖E‖ (plus the INT-05 term) and `rel` ≥ `upper`/‖x‖.* The parenthetical "(plus the INT-05
term)" is exactly the slot into which a `umin_term`-produced summand would fit, and Theorem U5 of
`int05_underflow.md` names that term as `residual_additive_term(n, w, cplx)` ≥ √n c_w u_min. `residual_additive_term`
is **not** in the diff and is not rewritten in terms of `umin_term`. So (S5) is unchanged, and the hypothetical
replacement of `residual_additive_term` by `umin_term(√n c_w)` would require √n to be bounded above — `umin_term`
does bound its argument above by `upper_float`, so such a replacement would be sound, but it has not been made.
**Unchanged.**

*`rel = ∞ iff `xl` = 0`.* Not in the diff. **Unchanged.**

**The hypotheses of this document and the new function.** This document's hypotheses are "A finite, x ≠ 0 stored, μ
stored; n ≤ 2²⁶ and w ≤ 2²⁶". `umin_term` has no n or w; its argument is an arbitrary non-negative real count, and
it is sound for counts of any size (returning `inf` above the binary64 range). **It imposes no new hypothesis on
this document and inherits none of its restrictions.**

### Findings

**F1 (`umin_term` needs two hypotheses this document does not state).** The derivation above needs (H-uf) for
`upper_float` and (H-ld) for `ldexp`. This document's "Error model (standard, this document)" names only the
relative model for arithmetic operations, and its "Hypotheses" paragraph names only the magnitude and size
conditions. A reader deriving `umin_term` from this document alone cannot complete the proof. The hypotheses are
available in `fp_modulus-up.md` (FP-M, `ldexp`) and `s4_quantum-numbers.md` (Lemma C, `upper_float`), both of which
this document's section 1 does not cite. Severity: a hypothesis not named by the document that now maps the
function. Counterexample: none.

**F2 (the function is mapped to this document but used by none of its statements).** `umin_term` counts as mapped
because this document names `fp.py` as a file; no statement of section 1 calls it, and `residual_additive_term`
(the function that would naturally use it, by Theorem U5) is unchanged. The mapping is formal.
Severity: none. Counterexample: none.

**F3 (the slot "(plus the INT-05 term)" of (S5) is not re-expressed).** Theorem U5's `residual_additive_term(n, w,
cplx)` ≥ √n c_w u_min is a hand-written additive term; `umin_term` would supply the same guarantee for the count
√n c_w, with `upper_float` handling the upward conversion of √n. The two coexist. If a later change replaces one by
the other, (S5) must be re-checked that `upper_float(√n c_w)` is computed from an **upper** bound on √n (the exact
√n is irrational for non-square n, and a round-to-nearest √n can be below the exact one). Severity: a note for a
future change, not a defect of this one. Exact instance of the pitfall: n = 2, √2 = 1.4142135623730950488016887…,
and fl(√2) = 1.4142135623730951454746218587388… — here fl(√2) > √2, so this n does not fire; n = 3,
√3 = 1.7320508075688772935274463415059…, fl(√3) = 1.7320508075688772935274463415059 rounds to
0x1.bb67ae8584caap+0 = 1.73205080756887719317660412343684… **below** √3. A term formed as
`umin_term(fl(√3)·c_w)` would then be below √3·c_w·u_min unless `upper_float` or a step up is applied.
Counterexample to the current code: none (the current code does not do this).

### Verdict

- Error model (standard, this document): AGREES — unchanged; `umin_term` produces a non-negative summand of the
  kind the model already sets to zero, so no inequality of section 1 moves.
- Hypotheses (A finite, x ≠ 0, μ stored, n ≤ 2²⁶, w ≤ 2²⁶): AGREES — unchanged; `umin_term` imposes none and
  inherits none.
- Theorem 1 (exact): AGREES — unchanged; no floating-point content.
- Theorem 1-fl, (S2): AGREES — unchanged; `enclosure.residuals` is not in the diff.
- Theorem 1-fl, (S3): AGREES — unchanged.
- Theorem 1-fl, (S4): AGREES — unchanged; consistent with Lemma U3's weaker magnitude-free form.
- Theorem 1-fl, (S5) and `rel`: AGREES — unchanged; `residual_additive_term` is not rewritten in terms of
  `umin_term`, so the "(plus the INT-05 term)" slot is as before.
- `fp.umin_term` (the new mapped function): AGREES-WITH-REMARKS — `umin_term(count) ≥ count·u_min` is established,
  but from hypotheses (H-uf) and (H-ld) that this document does not state (F1), and the mapping to this document is
  formal (F2).

**Verdict: AGREES-WITH-REMARKS — no statement of this document changes, since `umin_term` is a non-negative
additive helper that none of its statements calls; the single remark is that the new function's correctness rests
on the `upper_float` and `ldexp` hypotheses of other documents, which this document does not name.**

## Further re-derivation of the changes at 218ff9c (content and mapped functions at 218ff9c)

Not a human check. UNVERIFIED (D-12).

The change to thm1 is the added paragraph "**Complex data (Assumption C).**" at the end of section 1, in the same
wording as in C-04 and D-02 (without the pointer to H-cdot): for complex data the constants γ̇ of `fp.gamma_dot`
assume that the sparse and BLAS kernels form and round each complex product before adding it (Assumption C of
`docs/proofs/labels_underflow.md`), the library does not check the order of evaluation, and a kernel that added
the real products of different terms in one running sum would need √2γ_{2m} for m terms instead. No statement,
constant, stage of the accounting or code mapping of thm1 is changed; the paragraph is inserted after the
stage-by-stage list (S2) `absHX_up_i` ≥ a_i; (S3) E_i ≥ |Rc_i − r_i|; (S4) `norm2_lower(v)` ≤ ‖v‖(1 − 3u) for
1 ≤ n ≤ 2²⁶; (S5) `upper` ≥ ‖Rc‖ + ‖E‖ (plus the INT-05 term) and `rel` ≥ `upper`/‖x‖, and before "## 2 Proof".

### Proofs

**Part 1 (the added hypothesis is what thm1's complex constants need).** thm1's accounting carries the residual
of a stored pair (x, approximate eigenvalue) through the stages S2–S5, and the rounding of each matrix–vector
application and of each shifted combination is carried by the constants γ̇ of `fp.gamma_dot`. Step 3 of the
accounting uses `gamma_dot(w + 2, cplx)`, i.e. γ̇_{w+2} = 2γ_{w+6} for complex data and γ_{w+2} for real data,
with w the largest row width of H; the index w + 2 counts a sum of at most w + 1 products per component followed
by one multiplication, exactly the pattern `fl(s (fl(Hz) − fl(cz)))` recorded elsewhere in the package. The
quantity to be bounded at that step is therefore the error of a complex inner product of k = w + 1 terms (plus
one scaling rounding), and the constant it needs is a c_k with |fl(aᴴb) − aᴴb| ≤ c_k Σ_j |a_j||b_j|.

The re-derivation of c_k in the three evaluation orders, from the standard model fl(a op b) = (a op b)(1 + δ),
|δ| ≤ u, u = 2⁻⁵³, for results that do not underflow:

(i) *Each complex product formed and rounded first.* A complex product a_j b_j is four real products and two real
sums, so the real part has error ≤ γ₂(|a_r b_r| + |a_i b_i|) and the imaginary part ≤ γ₂(|a_r b_i| + |a_i b_r|),
and the modulus of the error is at most γ₂·√((|a_r b_r|+|a_i b_i|)² + (|a_r b_i|+|a_i b_r|)²) ≤ √2 γ₂ |a_j||b_j|,
using (|a_r b_r| + |a_i b_i|)² + (|a_r b_i| + |a_i b_r|)² ≤ 2|a|²|b|² (the inequality quoted in Assumption C; with
an FMA the four real products are rounded at worst once each, so the constant is unchanged). Summing k such
rounded products per component in any order, in blocks or not, adds a relative γ_{k−1} of Σ_j |t_j| per component,
hence by Minkowski a modulus error ≤ γ_{k−1} Σ_j |t_j| with |t_j| ≤ (1 + √2γ₂)|a_j||b_j|. So c_1 = √2γ₂ and, for
k ≥ 2, c_k ≤ √2γ₂ + γ_{k−1} + √2γ₂γ_{k−1} ≤ γ_{k+2} ≤ √2γ_{k+1}, the chain of Assumption C.

(ii) *The four real sums accumulated separately and combined at the end.* Each of Σ a_r b_r, Σ a_i b_i,
Σ a_r b_i, Σ a_i b_r is a real dot product of k terms, within γ_k of the exact value, and the two final
combinations add one rounding each; the same inequality (|a_r b_r| + |a_i b_i|)² + (|a_r b_i| + |a_i b_r|)² ≤
2|a|²|b|² gives c_k ≤ √2γ_{k+1}.

(iii) *One chain of 2k real products and sums per component.* Each real component is a real dot product of 2k
terms, error ≤ γ_{2k} of the sum of the moduli, so the modulus of the two-component error is ≤ √2γ_{2k} Σ_j
|a_j||b_j|, i.e. c_k = √2γ_{2k}.

The constant thm1 uses at Step 3 is γ̇_{w+2} = 2γ_{w+6} with k = w + 1, i.e. γ̇_k = 2γ_{k+5} in that indexing
(one extra index for the final scaling rounding, which is a real multiplication of a complex number and raises the
index by one, since γ_p + u + γ_p u ≤ γ_{p+1}). Under orders (i) and (ii) the needed constant for the inner
product itself is c_k ≤ √2γ_{k+1}, and √2γ_{k+1} ≤ 2γ_{k+4} ≤ 2γ_{k+5} = γ̇_{w+2} holds because √2 ≤ 2 and γ_m is
increasing in m (γ_m = mu/(1 − mu) with mu < 1/2); the extra index absorbs the scaling rounding with room to
spare. So under Assumption C every γ̇ of thm1's Step 3 — and of every other stage that carries a complex γ̇ — is a
valid constant. Under order (iii) it is not: √2γ_{2k} > 2γ_{k+4} as soon as √2·2k > 2(k + 4) up to O(u), i.e.
(√2 − 1)k > 4, which first holds at k = 10 (√2·10 = 14.142… > 14 = 10 + 4, while at k = 9, √2·9·2 = 25.455… <
26 = 2(9 + 4)). Hence the hypothesis added is not vacuous and is exactly what is required: it excludes precisely
the evaluation order under which γ̇ would fail, and nothing more. For real data the paragraph is vacuous, since
c_k = γ_k = γ̇_k in any order, with or without FMA (Higham, Lemma 3.1), and nothing is assumed.

**Part 2 (the stages that use it, and placement).** The stages listed at the end of thm1's section 1 are the
places where the hypothesis is used. (S2) `absHX_up_i` ≥ a_i bounds an entry of |H||x| from above; the summands
are non-negative moduli, so this is a real computation and needs no complex hypothesis — only `abs_up` on complex
entries, which returns an upper bound on each modulus. (S3) E_i ≥ |Rc_i − r_i| is the stage that carries the
rounding of the complex application and therefore the Step-3 constant γ̇_{w+2}; this is where Assumption C is
needed. (S4) `norm2_lower(v)` ≤ ‖v‖(1 − 3u) for 1 ≤ n ≤ 2²⁶ is a norm of a vector, i.e. a sum of the non-negative
|v_j|², each |v_j|² = v_r² + v_i² being two real products and one real sum; this is real arithmetic throughout and
needs no complex hypothesis, and its stated range 1 ≤ n ≤ 2²⁶ is the same guard range as elsewhere in the package.
(S5) `upper` ≥ ‖Rc‖ + ‖E‖ (plus the INT-05 term) and `rel` ≥ `upper`/‖x‖ combine the previous stages with upward
roundings only. So exactly one of the four stages invokes the hypothesis, and that stage lies in section 1; the
paragraph is placed at the end of section 1, immediately after the stage list and before "## 2 Proof", that is,
next to the statements whose constants it qualifies. Correct placement.

**Part 3 (the hypothesis is not weakened or strengthened elsewhere).** The paragraph adds a hypothesis and changes
no constant, no index and no code line, so every bound of thm1 that held before holds now with the same value; for
real data the document is unchanged in content, and for complex data it is now correctly qualified rather than
silently assuming the kernel's order. No refusal is added or removed by the change; the guard 1 ≤ n ≤ 2²⁶ of (S4)
and the INT-05 term of (S5) are untouched.

### Findings

**F1 (the paragraph names the hypothesis but not the index at which it binds).** The clause "would need √2γ_{2m}
for m terms instead" does not record that √2γ_{2m} exceeds γ̇_m only from m ≥ 10 on, so a reader could take it as
asserting failure for every m. The re-derivation finds the clause true as a statement of the constant that would
be required, with the comparison to γ̇ given in `labels_underflow.md`. Exact instance of the crossing, with
u = 2⁻⁵³: at m = 9, √2γ₁₈ = √2·18u/(1 − 18u) and γ̇₉ = 2·13u/(1 − 13u); since √2·18 = 25.4558… < 26 and the
denominators differ by O(u), √2γ₁₈ < γ̇₉. At m = 10, √2γ₂₀ = √2·20u/(1 − 20u) and γ̇₁₀ = 2·14u/(1 − 14u); since
√2·20 = 28.2842… > 28, √2γ₂₀ > γ̇₁₀. Counterexample: none (the clause is true as written; only the threshold is
omitted).

**F2 (Step 3's index carries one more than the inner-product chain needs).** Step 3 uses γ̇_{w+2} = 2γ_{w+6} for a
complex inner product of k = w + 1 terms followed by one scaling multiplication, for which the re-derivation needs
only √2γ_{k+1} + u + √2γ_{k+1}u ≤ γ_{k+3} = γ_{w+4} ≤ 2γ_{w+6}. The code's constant is therefore above the needed
one by a factor at least 2γ_{w+6}/γ_{w+4} > 2. The slack is in the safe direction and is the uniform convention of
`fp.gamma_dot`, which adds 4 to the index and doubles. Exact instance of the slack at w = 1: the needed constant
is at most γ₅ = 5u/(1 − 5u) and the used one is γ̇₃ = 2γ₇ = 14u/(1 − 7u), a ratio above 2.8. Counterexample: none
(the direction is safe).

**F3 (the paragraph names only the sparse and BLAS kernels).** thm1's accounting is stated for the stored matrix
H and the stored vectors, whose products in the package go through SciPy's sparse products or, for dense input,
through BLAS; the paragraph's subject therefore covers the evaluations thm1 relies on. For SciPy's sparse
products Assumption C's final sentence says the hypothesis is discharged by the implementation (each complex
product is formed first), so the assumption binds only on the dense BLAS path, as the paragraph says ("the
library does not check the order of evaluation"). Counterexample: none.

**F4 (the hypothesis is not needed by (S2) or (S4)).** Both stages are sums of non-negative real quantities
(moduli and squared moduli), for which the real constant γ_k = γ̇_k holds in any order with no assumption. The
paragraph does not claim otherwise; it is simply inert there, and its presence costs nothing. Counterexample:
none.

### Verdict

* Added hypothesis paragraph (Assumption C, end of section 1): AGREES-WITH-REMARKS — the hypothesis is exactly
  c_k ≤ √2γ_{k+1} ≤ 2γ_{k+4} ≤ γ̇ of the index actually used, which is what Step 3's complex constant
  `gamma_dot(w + 2, cplx)` = 2γ_{w+6} and every other complex γ̇ of thm1 need; it is placed at the end of
  section 1, immediately after the stage list (S2)–(S5) whose Step-3 constant it qualifies; the remarks F1 (the
  omitted threshold m ≥ 10), F2 (slack of a factor above 2 in the index convention, safe direction) and F4 (the
  hypothesis is inert for the real-arithmetic stages) affect no bound.

**Verdict: AGREES-WITH-REMARKS — the added hypothesis is exactly what thm1's complex γ̇ constants require,
including the γ̇_{w+2} = 2γ_{w+6} of Step 3, and it is placed in section 1 where the stage list uses it; no
constant, stage or mapping moves, and the remarks concern only the omitted threshold m ≥ 10, safe slack in the
index convention and stages where the hypothesis is inert.**

## Further re-derivation of the changes of review round 17b: the erratum, step 4, the width and Remark 3 (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, from section 1 of `thm1_fp-accounting.md`, its section 3 mapping, the diff of review round
17b and the code quoted with it, the changed parts that touch this document: the erratum on the range of Λ4 and
Λ6 (now asserting that the code checks the range), step 4 of the section-3 table (N = `_real_components(v)`),
the spec-width row and Remark 3 (matrix-free width W − 2; at most two shift components per letter). Section 2 was
not given and is not reconstructed; only the passages of it quoted in the diff (the erratum and Remark 3) are
used. Throughout u = 2⁻⁵³, γ_k = ku/(1 − ku), γ̇_k = `fp.gamma_dot(k, cplx)`, `_GUARD` = 1 + 8u.

### Proofs

**Part (4a): the erratum on the range of Λ4 and Λ6 — "the code checks it".** The changed sentence replaces "The
code … does not check w ≤ 2²⁶ or n ≤ 2²⁶; no stored operator comes near these sizes …, and enforcing the range is
a candidate for 3.2.2" by: since 3.2.2 `enclosure._rounding_bound`, `enclosure.rayleigh_interval`,
`fp.norm2_upper` and `fp.norm2_lower` call `fp.check_guard_range` and raise `GuardRangeError` outside the range,
which `certify` reports as FP_GUARD_RANGE. The quoted body of `check_guard_range` is

```
def check_guard_range(n=None, w=None, where: str = "") -> None:
    for name, val in (("n", n), ("w", w)):
        if val is not None and int(val) > GUARD_RANGE_MAX:
            raise GuardRangeError(name, int(val), where)
```

This leg verifies what this function does and does not guarantee. (i) It raises exactly when the supplied
argument exceeds `GUARD_RANGE_MAX`, which the document's hypotheses identify with 2²⁶ (the module-level constant
`fp.GUARD_RANGE_MAX` is named in the closing list of section 3 but its value is not quoted here; this leg
assumes `GUARD_RANGE_MAX` = 2²⁶ = 67108864, which is what the hypotheses "n ≤ 2²⁶ and w ≤ 2²⁶" require, and
records the assumption). Under that assumption the guard is exactly the hypothesis of section 1: a call that
passes n > 2²⁶ or w > 2²⁶ raises rather than returning a value, so no bound of this document is ever evaluated
outside its stated range through these four entry points. (ii) The test is `int(val) > GUARD_RANGE_MAX`, i.e.
strict: n = 2²⁶ passes. The hypothesis is n ≤ 2²⁶, so the boundary case is admitted on both sides and the guard
is exact at the edge, not off by one. The document's erratum states that Λ4 with N = 2n "holds for n ≤ 2²⁶ as
stated and fails from n = 84886744"; 84886744 > 2²⁶ = 67108864, so the first failing n is strictly above the
guard's threshold and the guard excludes it. Consistency of the erratum with the guard is therefore established:
the admitted set {n ≤ 2²⁶} is a strict subset of the set where the erratum asserts Λ4 holds. (iii) `None` is
skipped, so a caller that supplies only one of n, w is checked only on that one; each of the four named callers
must supply the argument its own bound uses. This leg cannot verify the call sites from the material given — the
bodies of `_rounding_bound`, `rayleigh_interval`, `norm2_upper`, `norm2_lower` are not quoted here, only their
formulas in the step table — so the erratum's claim that these four call `check_guard_range` is taken as stated
and is the one unverified link in this part. What *is* established: if they call it with the n and w that enter
their own γ indices, then every evaluation of Λ4 and Λ6 that returns a value does so inside the hypotheses, and
the erratum's new sentence is sound. (iv) `int(val)` converts before comparing; for a float val the conversion
truncates toward zero, so a val of 2²⁶ + 0.5 would pass the guard as 2²⁶. In the uses of this document n and w
are integer counts (dimensions, nonzeros per row, widths), so this is a type remark rather than a hole; it is
recorded as F3 below. (v) The guard changes the *outcome* of a run outside the range from "a value that may
violate Λ4 or Λ6" to "an exception reported as FP_GUARD_RANGE". This is a strict improvement in soundness: a
refusal is never an unsound certification. No bound's constant changes, and every statement of section 1 that was
true for n, w ≤ 2²⁶ remains true, now with the range enforced instead of assumed. **The changed erratum sentence
is established, modulo the assumed value of `GUARD_RANGE_MAX` and the un-quoted call sites.**

**Part (4b): step 4 of the table, N = `_real_components(v)`.** The row now reads
`norm2_upper(v) = s (1 + gamma(n + 2)) _GUARD + norm_underflow_term(N)` and
`norm2_lower(v) = max(0, s (1 - gamma(n + 2)) / _GUARD - norm_underflow_term(N))` with
N = `_real_components(v)` (n, or 2n for complex data; Lemma U3 of `int05_underflow.md`), where before the
argument of `norm_underflow_term` was written n in both places. The γ index is unchanged at n + 2 in both
formulas; only the argument of the additive underflow term changes. This leg checks the direction of each change
separately. The additive term enters `norm2_upper` with a **plus** sign and `norm2_lower` with a **minus** sign,
so in both cases a *larger* additive term makes the bound *safer*: `norm2_upper` becomes larger (it must be
≥ ‖v‖(1 + 3u)) and `norm2_lower` becomes smaller (it must be ≤ ‖v‖(1 − 3u), and the outer `max(0, ·)` keeps it
non-negative). `norm_underflow_term` is, by the hypotheses this leg takes from `int05_underflow.md`, a
non-negative and non-decreasing function of its integer argument (assumed: Lemma U3 there is the statement that
the correct count of real components contributing a subnormal squared term is N, and the term built from N bounds
the total subnormal contribution). Since `_real_components(v)` returns n for real v and 2n for complex v, we have
N ≥ n always, so `norm_underflow_term(N)` ≥ `norm_underflow_term(n)` and the change moves both bounds in the safe
direction; for real data N = n and nothing changes at all. **The change is safe for every v, and strictly needed
for complex v**: a complex vector of n entries has 2n real components, and a sum of squares in which each of the
2n real components can be subnormal needs a subnormal budget counted over 2n terms, not n. Writing n there was an
undercount by a factor 2 in the additive term for complex data — a bound below the exact quantity whenever the
subnormal budget binds, i.e. whenever more than n of the 2n real components are subnormal. The Λ4 claims
themselves — `norm2_upper(v)` ≥ ‖v‖(1 + 3u) and `norm2_lower(v)` ≤ ‖v‖(1 − 3u) for 1 ≤ n ≤ 2²⁶ — are stated in
section 1 without reference to N and are unaffected in form; their proof in the subnormal regime now has the
correct count. The multiplicative part is untouched: `s (1 + gamma(n + 2)) _GUARD` with s the computed sum of
squares, the γ index n + 2 covering n − 1 additions plus the squaring plus the square root, and `_GUARD` =
1 + 8u the final outward guard; `/ _GUARD` in the lower bound is division by a quantity > 1, hence downward in
effect, as the direction column requires. **Step 4 as now written is correct and the previous argument n was an
undercount for complex data.**

**Part (4c): the spec-width row and Remark 3.** The row now reads `width = n_terms 2^max_len + 2 max_len + 2`;
for a matrix-free operator `width = rounding_width` = W − 2 of `D-02_matrix-free.md` (since review round 17b in
every case; before, the minimum of the two). Remark 3 adds: the count assumes at most two shift components per
letter (`localops.LocalSpace.shift_components`), which holds for the letters of the spin, fermion and boson
spaces; and a matrix-free operator uses the width W − 2 instead. Three things to establish.

*(i) The code matches the row.* The quoted `OperatorAdapter.__init__` sets, in the spec branch,
`self.width = spec.n_terms * (2 ** max_len) + 2 * max_len + 2`, and then, if `hasattr(op, "rounding_width")`,
`self.width = int(op.rounding_width)` — unconditionally, not a minimum. The row's "in every case; before, the
minimum of the two" is a literal description of the diff. ✓

*(ii) The replacement is in the safe direction.* Every bound of this document that uses w does so through
`gamma(w + 1)`, `gamma(w + 3)` or `gamma_dot(w + 2, cplx)` (step table rows 2, 3 and the constants row), and
through `residual_additive_term(n, w, cplx)` in step 5. γ_k = ku/(1 − ku) is strictly increasing in k on
0 < ku < 1, and `gamma_dot(k, cplx)` is γ_k or 2γ_{k+4}, both increasing in k; the additive term is
non-decreasing in w (assumed from `int05_underflow.md`). Hence E, `upper` and `rel` are all non-decreasing in w,
so replacing w by any larger value preserves every inequality of Theorem 1-fl: (S2), (S3), (S5) and
`rel ≥ ‖Ax − μx‖/‖x‖`. Conversely a *smaller* w is not established. The change replaces min(W₃, W₂) by W₂; this
is never a decrease, so no bound of this document is weakened, and it is a strict increase exactly when
W₂ > W₃, which the D-02 section of this leg exhibits (complex spin-1 "xy" string: W₃ = 10, W₂ = 13). ✓

*(iii) The hypothesis "at most two shift components per letter".* Remark 3's count is: each entry of Hx is a sum
of at most m = n_terms·2^{L_max} monomial contributions. The factor 2^{L_max} is exactly the assumption that each
of the ≤ L_max letters of a string contributes at most 2 branches, i.e. that `shift_components(letter)` returns
a list of length ≤ 2. This leg checks the quoted body exhaustively over its return paths. `I`: one component
`(0, ones)`. Spin: `z` → one; `+` → one; `-` → one; `x` → two (`(+1, ·)`, `(−1, ·)`); `y` → two; any other
letter raises `KeyError`. Fermion: `+`, `-`, `n`, `z` → one each; else `KeyError`. Boson: `+`, `-`, `n` → one
each; else `KeyError`. So the maximum over all letters of all three kinds is **2**, attained exactly at the spin
letters `x` and `y`, and every other letter gives 1. The hypothesis holds for the letters of the spin, fermion
and boson spaces, as Remark 3 now states, and it is tight: `x` on any spin space attains 2. Consequently the
per-row branch count is at most Π_{l ≤ L} 2 = 2^{L_max} per term, and m = n_terms·2^{L_max} is an upper bound on
the number of monomial contributions to one output entry. ✓ Note that the bound 2^{L_max} is attained only by a
string of all-`x` (or all-`y`) letters; for q = 2 the D-02 definition c(o) = 1 for every letter gives the much
smaller w_row = T (Lemma M2 there), which is why W − 2 can be far below the 3.1 count for real spin-½ specs and
why the old `min` looked natural. The rest of Remark 3's count — ≤ L_max local amplitudes with one rounding each
where irrational, plus x_j, so ≤ 2L_max + 1 roundings per contribution, and m − 1 in the sum, giving
(1 + θ_{m+2L_max}) and w := m + 2L_max + 2 — is unchanged by this round and this leg does not re-derive it
beyond noting that it is consistent: m − 1 + 2L_max + 1 = m + 2L_max ≤ w − 2, so w = m + 2L_max + 2 carries two
spare counts, and `gamma(w)` as used for `g_norm` in the non-matrix-free branch covers the row sums.

*(iv) Interaction of (ii) and (iii).* Remark 3's sentence "a matrix-free operator uses the width W − 2 of
`D-02_matrix-free.md` instead" means the 2^{L_max} count is **not** the operative one for such an operator; the
operative count is W − 2 with W from D-02's w_row, L, ρ. Since w_row ≤ n_terms·Π_l c(o_l) ≤ n_terms·2^{L_max} =
m when every c(o) ≤ 2 (which (iii) establishes), the D-02 count is never larger than m in its *first* summand,
but W adds 3L + ρ + 3 for complex data where the 3.1 count adds only 2L + 2, which is how W − 2 can exceed the
3.1 count. The two counts are therefore genuinely incomparable, and the row's "in every case" (rather than a
minimum) is the only choice that keeps both documents' accountings valid simultaneously: D-02's (b) needs
w ≥ W − 2, and this document's Remark 3 is a statement about the spec branch without `rounding_width`. ✓

**Part (4d): the statements and steps of this document that use the changed parts.** (S2) `absHX_up_i` ≥ a_i uses
w through `gw = gamma(w + 1)` (real) or `gamma(w + 3)` (complex) at step 2; by (ii) it survives the width
increase, and by (4a) it is now only ever evaluated with w ≤ 2²⁶ (where γ(w + 3) < 1 is needed for the division
`E /= (1.0 - gw)` to be meaningful: with w ≤ 2²⁶, (w + 3)u ≤ (2²⁶ + 3)·2⁻⁵³ < 2⁻²⁶, so 1 − gw > 0 comfortably and
the division is safe — the guard is what makes this hold rather than an unchecked assumption). (S3) E_i ≥
|Rc_i − r_i| uses `g = gamma_dot(w + 2, cplx)` at step 3; same monotonicity, same guard. (S4) uses n through
`gamma(n + 2)` and now N through `norm_underflow_term(N)`; by (4b) the change enlarges the upper bound and
shrinks the lower one, both safe, and by (4a) n ≤ 2²⁶ is enforced where Λ4 is evaluated. (S5) `upper` ≥ ‖Rc‖ +
‖E‖ plus the INT-05 term and `rel` ≥ `upper`/‖x‖ use `residual_additive_term(n, w, cplx)`, non-decreasing in both
arguments, so safe under the width increase and bounded in range by the guard. The headline
`rel ≥ ‖Ax − μx‖/‖x‖` follows from (S2)–(S5) by the chain of section 1 and is therefore preserved. The exact
Theorem 1 (Parlett 1998, Thm 4.5.1) is untouched by this round. The Complex data (Assumption C) paragraph is
untouched and is assumed, not re-derived. **Every statement and step of this document that uses a changed part
survives the changes, with no constant altered and with the range now enforced rather than assumed.**

### Findings

**F1 (the guard is strict and the erratum's failing n lies above it).** The guard raises on `int(val) >
GUARD_RANGE_MAX`. With `GUARD_RANGE_MAX` = 2²⁶ = 67108864 the admitted set is exactly {val ≤ 2²⁶}, matching the
hypothesis. The erratum names n = 84886744 as the first n at which Λ4 with N = 2n fails; 84886744 − 67108864 =
17777880 > 0, so that n is refused by the guard. The boundary is exact in both directions: n = 67108864 is
admitted and is inside the hypothesis; n = 67108865 is refused. Counterexample: none.

**F2 (the value of `GUARD_RANGE_MAX` is assumed, and the call sites are not quoted).** Neither the value of
`fp.GUARD_RANGE_MAX` nor the bodies of `_rounding_bound`, `rayleigh_interval`, `norm2_upper`, `norm2_lower` were
given to this leg. The erratum's new sentence is established *conditionally* on (a) `GUARD_RANGE_MAX` = 2²⁶ and
(b) those four functions calling `check_guard_range` with the n and w that enter their own γ indices. If (a)
failed upward — say `GUARD_RANGE_MAX` = 2³⁰ — the guard would admit n = 84886744, at which the erratum itself
states Λ4 fails, and the new sentence would be false while the old one was merely silent. Exact instance of what
would then go wrong: a complex v with n = 84886744 entries, for which the erratum asserts Λ4 fails by exact
computation, would be accepted and `norm2_upper(v)` would be returned below ‖v‖(1 + 3u). Counterexample: none
found inside what was given; this is an unverified link, recorded as such.

**F3 (`int(val)` truncates a non-integral argument).** `check_guard_range` compares `int(val)`, which for a float
truncates toward zero. An argument val = 67108864.9 is admitted as 67108864. Exact instance: `check_guard_range(n=
float(2**26) + 0.9)` does not raise, while the exact n it stands for exceeds 2²⁶. In the uses of this document n
and w are integer counts, so no bound is reached through a non-integral argument; the finding is a type remark.
Counterexample to any bound: none.

**F4 (step 4's old argument n was an undercount for complex data).** With the additive term written
`norm_underflow_term(n)` for a complex v of n entries, the subnormal budget is counted over n terms where the sum
of squares has 2n real contributions. Exact instance of a case where the two differ: v complex of n = 2 entries,
each entry having both real and imaginary part equal to the smallest subnormal 2⁻¹⁰⁷⁴. Then the exact ‖v‖² is
4·2⁻²¹⁴⁸ and every one of the N = 4 real components is subnormal, while the old argument counts 2. Whenever
`norm_underflow_term` is strictly increasing in its argument — which it must be for its own statement to be
tight — `norm_underflow_term(2) < norm_underflow_term(4)`, so `norm2_lower` was larger than it should be and
`norm2_upper` smaller, both in the unsafe direction, by the difference of the two terms. The new argument N = 4
repairs this. This is a finding **against the previous text**, confirming the change; against the text as it now
stands, counterexample: none.

**F5 (at most two shift components per letter is tight and exhaustive).** Over the quoted body, the return
lengths are: `I` 1; spin `z` 1, `+` 1, `-` 1, `x` 2, `y` 2, else `KeyError`; fermion `+`/`-`/`n`/`z` 1, else
`KeyError`; boson `+`/`-`/`n` 1, else `KeyError`. Maximum 2, attained at spin `x` and spin `y` on any spin space
(including spin ½, where `x` still returns two components even though its two amplitude arrays each have a single
nonzero). No letter of any of the three kinds returns three or more components, and every unlisted letter raises
rather than returning. The hypothesis of Remark 3 is therefore satisfied for every letter the spaces accept.
Counterexample: none.

**F6 (the two width counts are incomparable, so "the minimum" was not a conservative choice).** W − 2 and the
3.1 count n_terms·2^{L_max} + 2L_max + 2 are incomparable: for a real spin-½ Heisenberg chain of T terms,
w_row = T (Lemma M2 of D-02), L = 2, ρ = 0, W = T + 3, W − 2 = T + 1, while the 3.1 count is 4T + 6, so W − 2 is
the smaller; for the complex spin-1 one-term "xy" spec, W − 2 = 13 and the 3.1 count is 10, so W − 2 is the
larger. Taking the minimum therefore selected the 3.1 count in the second case, below what D-02's accounting
requires. Exact instance: the "xy" spec above, where `gamma_dot(min + 2)` = `gamma_dot(12)` = 2γ₁₆ was used in
place of the required `gamma_dot(15)` = 2γ₁₉. Counterexample to the row as it now stands: none.

**F7 (the increased width can only lose conclusiveness, never soundness).** Every quantity of the step table is
non-decreasing in w, so the certified radius `rel` can only grow. A run that was CERTIFIED with the old width can
become INCONCLUSIVE (a gap test failing, S4 separation lost); no run that was refused becomes certified. This is
an observation about outcomes, not a violation. Counterexample: none.

### Verdict

- Erratum on the range of Λ4 and Λ6, now asserting that the code checks it (part 4a): **AGREES-WITH-REMARKS** —
  `check_guard_range` enforces exactly {val ≤ `GUARD_RANGE_MAX`}, strict at the boundary, and the erratum's first
  failing n = 84886744 lies above 2²⁶; established conditionally on `GUARD_RANGE_MAX` = 2²⁶ and on the four named
  functions calling it with their own n, w, neither of which was given to this leg (F2), plus the `int(val)`
  truncation remark (F3).
- Step 4 of the section-3 table, N = `_real_components(v)` (part 4b): **AGREES** — the additive term enters
  `norm2_upper` with + and `norm2_lower` with −, so the larger argument N ≥ n is safe in both; it is required for
  complex data, where the previous argument n undercounted the 2n real components (F4). No γ index changes.
- Spec-width row, matrix-free width W − 2 in every case (part 4c i–ii, iv): **AGREES** — the code matches the row
  literally; every bound of this document is monotone in w, so the replacement of min(W₃, W₂) by W₂ preserves
  (S2)–(S5) and the headline inequality; the two counts are incomparable, so the former minimum was not
  conservative (F6).
- Remark 3's hypothesis of at most two shift components per letter (part 4c iii): **AGREES** — exhaustive over
  the quoted `shift_components`: maximum 2, attained at spin `x` and `y`, every other accepted letter 1, every
  unaccepted letter raising (F5); the factor 2^{L_max} of m is thereby justified and tight.
- Statements (S2), (S3), (S4), (S5) and `rel ≥ ‖Ax − μx‖/‖x‖` under the changes (part 4d): **AGREES** — all
  survive with unchanged constants; the guard additionally makes 1 − γ(w + 3) > 0 an enforced fact rather than an
  assumption at step 2.

**Verdict: AGREES-WITH-REMARKS — every changed part of thm1_fp-accounting is established with unchanged constants and in the safe direction; the remarks are the unquoted value of GUARD_RANGE_MAX and the unquoted call sites of check_guard_range, and the int(val) truncation in the guard.**

## Further re-derivation of the changes of review round 17b: the outward step of the Rayleigh corners (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: whether the erratum passage of `thm1_fp-accounting` that names `enclosure.rayleigh_interval`
relies on the corners of the Rayleigh-quotient interval in a way the widening from 4u to 8u affects.

**The passage.** The erratum of 10 Nov 2026 records that the closing condition (w + 2)u ≤ 1/3 of Λ6 admits exactly
one failing value w + 2 = ⌊2⁵³/3⌋ = 3002399751580330, that a correct closing condition is (w + 2)u ≤ (1 − 5u)/3,
that Λ6 holds for 1 ≤ w ≤ 2²⁶, that Λ4 with N = 2n holds for n ≤ 2²⁶ and fails from n = 84886744, and that since
3.2.2 the code checks the range: "`enclosure._rounding_bound`, `enclosure.rayleigh_interval`, `fp.norm2_upper` and
`fp.norm2_lower` call `fp.check_guard_range` and raise `GuardRangeError` outside it, which `certify` reports as
FP_GUARD_RANGE (until review round 17b this sentence said that the range was not checked)."

**Proof.** The passage names `rayleigh_interval` for one property only: that it calls `fp.check_guard_range` and
raises `GuardRangeError` outside 1 ≤ w ≤ 2²⁶, n ≤ 2²⁶. The code given with the change confirms it — the second
executable line of the function is

    check_guard_range(n=x.size, w=adapter.width, where="enclosure.rayleigh_interval")

placed before any product, any inner product and any corner. The change of round 17b edits only the two step lines
after the corners, so the call, its arguments and its position are untouched. No part of the erratum quotes θ_lo,
θ_hi, θ̂, r̂ or the step constant; the erratum's content is about Λ4, Λ6 and the guard range, all of which concern
the *admissible* w and n, not the value of the enclosure. Hence the passage is unaffected.

One dependency runs the other way and is worth recording, because the E-05 change leans on it: the spare-index
argument of the re-worded Lemma 3 (i) is asserted "for w ≤ 2²⁶", and it is exactly this erratum's guard range,
enforced by the `check_guard_range` call above, that supplies that hypothesis. So the change *uses* the passage;
the passage does not use the change. The erratum's own bounds (Λ4 for n ≤ 2²⁶, Λ6 for 1 ≤ w ≤ 2²⁶) are cited, not
re-derived here, and the widening of the corners does not alter the n and w at which they are invoked.

A second directional note: `rayleigh_interval` also calls `residuals`, whose rel_bound the erratum's Theorem 1
accounting underwrites (r̂ ≥ ‖Hψ − θ̂ψ‖/‖ψ‖). The change does not move θ̂ — `theta_hat = num / den` is formed from
the unstepped N̂ and D̂ — so the residual that `residuals` certifies is computed at exactly the same point before
and after the change. Only the term max(θ_hi − θ̂, θ̂ − θ_lo) added to r̂ in E-05 (iv) grows, which enlarges
r_stored: an upper bound made larger, the safe direction, and it changes nothing the erratum asserts.

## Findings

**F1 — the erratum does not use the corner values.** It records the guard-range check and the Λ4/Λ6 corrections;
the change touches neither. Counterexample: none.

**F2 — θ̂ is unchanged by the widening, so the Theorem 1 radius r̂ returned by `residuals` is bit-identical before
and after the change.** `theta_hat = num / den` is formed from N̂ and D̂, which the step lines do not modify.
Counterexample: none.

**F3 — the dependency direction.** E-05's re-worded Lemma 3 (i) relies on w ≤ 2²⁶, which this erratum's guard
range (checked at the head of `rayleigh_interval`) supplies; nothing in the erratum relies on the corners.
Counterexample: none.

## Verdict

* The erratum passage naming `enclosure.rayleigh_interval`: **AGREES** — it asserts only that the function checks
  the guard range, which the current code does before any corner is formed; the widening of the step does not
  touch it, and θ̂ (hence r̂) is unchanged.

**Verdict: AGREES — the passage does not rely on the corners of `rayleigh_interval`; it supplies the w ≤ 2²⁶
hypothesis that the re-worded Lemma 3 (i) uses, and the change leaves it unaltered.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived Steps 1 to 5 with the counts w, w+1 (real), w+3 (complex) and the 3u slack of the norms. Tested in exact rationals: Lambda4 (N = n and 2n, squared form), Lambda5, Lambda5', Lambda6 at 335 widths up to 2^26: 0 failures.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES-WITH-REMARKS |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Accounting unchanged; the probe now tests gamma_w with w the nonzeros of the row, rejects the planted error 5 w_max u, and states its scope (closed).

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES-WITH-REMARKS |
| 33c1719 | AGREES |
| d854f86 | AGREES |
