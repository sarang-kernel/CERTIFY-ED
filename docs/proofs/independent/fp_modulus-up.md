# Independent re-derivation: fp_modulus-up (Lemma M, upper bounds on complex moduli, and its corollary)

Written on 2026-11-18 (not a human check); the third leg of rule D-12 (a derivation, a machine check, an independent
re-derivation written before the original proof was read). Written from section 1 of `docs/proofs/fp_modulus-up.md` as it stood on
2026-11-18 (statement-only extract, SHA-256 d79c905c...f6ed) and the code excerpt of `certify_ed/fp.py` at branch
`fix/complex-moduli` (`modulus_up`, `_modulus_up_scaled`, `abs_up`, `_GUARD`; SHA-256 915a39cc...5ead). The author's
proof (section 2 there) was not read and not asked for. The script of section 5 is
`docs/proofs/independent/adversarial_fp_modulus-up.py`.
**UNVERIFIED (D-12):** this document is the independent leg only. It is not checked by Sarang, and nothing below says
it is.

Notation: as in the statement, u = 2⁻⁵³, γ_k = ku/(1 − ku), Ω the largest binary64 number. In addition T := 2⁻¹⁰⁷⁴,
the spacing of the subnormal grid, and fl(t) is the binary64 number nearest to the real number t, ties to even. For
z = x′ + iy′ the code works with x := |x′| and y := |y′| (exact), M := max(x, y), N := min(x, y); |z| = √(M² + N²).
δ with an index is a relative rounding error, |δ| ≤ u.

## 1 Result

**Verdicts.** AGREE = I reach the same statement by my own proof and the exact check finds no violation. GAP = true
in substance, but the statement needs a hypothesis or a restriction it does not state. DISAGREE = false. No claim is
filed as DISAGREE. The inequality of the corollary is false as literally written when a product underflows (or when
an infinite bound meets a zero one); I file it under GAP because the missing hypothesis is the usual one of such
rounding counts and because what the corollary is there for, no count for the moduli, is right.

| Claim | Verdict | Evidence |
|---|---|---|
| Lemma M (i): m ≥ \|z\| | AGREE | Sections 2.2 to 2.6; in fact m ≥ \|z\|(1 + 4u) whenever both components are nonzero. 0 violations of (i) in 1,009,411 exact cases, and 0 of the stronger bound in 963,014. |
| Lemma M (ii): m ≤ \|z\|(1 + 12u) + 2⁻¹⁰⁷³ for finite m; no additive term when \|z\| ≥ 2⁻¹⁰²² | AGREE | Section 2.6. 12 is the least integer the rounding count gives (the count gives 1 + 11u + 27u² + ...); 2⁻¹⁰⁷³ is right for the ldexp clause of FP-M as stated. 0 violations in 1,009,411 cases (907,125 with \|z\| ≥ 2⁻¹⁰²²). Largest ratio seen 1 + 10.513u. |
| Lemma M (iii): m = ∞ only if \|z\|(1 + 12u) > Ω | AGREE | Section 2.6; in fact only if \|z\|(1 + 12u) ≥ 2¹⁰²⁴. 0 violations in 6,027 infinite results. |
| Lemma M (iv): a zero component gives m = \|z\| | AGREE | Section 2.5. 0 violations in 40,370 cases (+0 and −0), and 272 more in the special-input test. |
| Corollary: fl(Σ_j m_ij m_j) ≥ (1 − γ_w) Σ_j \|a_ij\|\|x_j\|, nothing counted for the moduli | GAP | Section 2.7. True when no product m_ij m_j underflows and all moduli are finite (0 violations in 6,784 sums). As stated, with FP-M only, it fails for a = x = 2⁻⁶⁰⁰ (the product is 0) and gives nan for m_ij = ∞, m_j = 0. Fix: add the hypothesis, or the term − w·2⁻¹⁰⁷⁵. |
| Corollary, last sentence (other expressions built by sums and products) | GAP | Same proof and the same two provisos. |
| FP-M is sufficient for Lemma M | AGREE | Section 3: each hypothesis is used; none is missing for Lemma M itself. Some are stronger than (i) needs. |
| Statement: "for real input np.abs(z), which is exact" | GAP (small) | Exact for floating dtypes. np.abs wraps at the most negative integer, and an object-dtype array of complex numbers also takes this path and is not bounded from above (Section 4). |
| Statement, "Why": the np.abs errors −2.466u, −2.462u, +2.269u and np.abs(2⁻¹⁰⁷⁴(1 + i)) = 2⁻¹⁰⁷⁴ | AGREE | Reproduced on this host: −2.4661u, −2.4617u, +2.2687u, and 1·2⁻¹⁰⁷⁴. |
| Code = "the computation" of the statement | AGREE | Read line by line (Section 4); bit-identical with an exact model written from the statement in 1,009,411 cases. |

**What the statement should add.** (1) In the corollary: "no product underflows and the moduli are finite", or the
additive term. (2) For real input: "floating dtypes". (3) Either a guard in the code or a sentence in the statement
for inputs whose components are not binary64 numbers (object arrays; `np.clongdouble` where it is wider than binary64).

## 2 Derivation

**2.1 Rounding facts.** (F1) If the real t satisfies 2⁻¹⁰²² ≤ t ≤ Ω, then fl(t) = t(1 + δ), |δ| ≤ u. (F2) If
0 ≤ t < 2⁻¹⁰²², then |fl(t) − t| ≤ T/2 = 2⁻¹⁰⁷⁵. (F3) fl is monotone and leaves binary64 numbers unchanged; so
c ≤ t ≤ d with binary64 c, d gives c ≤ fl(t) ≤ d. (F4) A number k·2^j with integers 0 ≤ k < 2⁵³, j ≥ −1074, below
2¹⁰²⁴, is a binary64 number. F1 and F2 are "correctly rounded, to nearest" for one operation; F2 is the place where
gradual underflow enters. The operations |·|, max, the comparisons, negation of the integer exponent and the widening
of binary32 to binary64 are exact.

**2.2 The five roundings.** Let α > 0 be a binary64 number with 2⁻¹⁰⁰⁰ ≤ α² ≤ 2¹⁰⁰⁰, let β be real with 0 ≤ β ≤ α,
ζ := √(α² + β²), and let β̂ be a binary64 number in [0, 2⁵⁰⁰]. Both branches compute

    p = fl(α·α),   q = fl(β̂·β̂),   s = fl(p + q),   r = fl(√s),   g = fl(r·(1 + 8u)),

five roundings; 1 + 8u = 1 + 2⁻⁵⁰ is a binary64 number, so the guard itself is exact. Suppose

    (H_θ)   |q − β²| ≤ uβ² + θα²   for some θ with 0 ≤ θ ≤ 2⁻⁷⁰.

*Claim.* ζ(1 + 4u) ≤ g ≤ ζ(1 + 12u), and p, s, r, g are finite and at least 2⁻¹⁰⁰⁰, 2⁻¹⁰⁰⁰, 2⁻⁵⁰⁰, 2⁻⁵⁰⁰.

*Proof.* Ranges first. By F3, p ∈ [2⁻¹⁰⁰⁰, 2¹⁰⁰⁰] and q ∈ [0, 2¹⁰⁰⁰]; so p + q and, by F3, s lie in [2⁻¹⁰⁰⁰, 2¹⁰⁰¹];
r ∈ [2⁻⁵⁰⁰, 2⁵⁰¹]; r(1 + 8u) < 2⁵⁰². So F1 applies to four of the five roundings: p = α²(1 + δ₁), s = (p + q)(1 + δ₃),
r = √s (1 + δ₄), g = r(1 + 8u)(1 + δ₅). The fifth, q, is covered by (H_θ). Then |p + q − ζ²| ≤ uα² + uβ² + θα² ≤
(u + θ)ζ², so

    ζ²(1 − u − θ)(1 − u) ≤ s ≤ ζ²(1 + u + θ)(1 + u),   hence   ζ(1 − u − θ) ≤ √s ≤ ζ(1 + u + θ),

because (1 − u − θ)² ≤ (1 − u − θ)(1 − u) and (1 + u + θ)(1 + u) ≤ (1 + u + θ)². Two more roundings give

    g ≥ ζ(1 − u − θ)(1 − u)²(1 + 8u) ≥ ζ[(1 − u)³(1 + 8u) − θ(1 + 8u)] = ζ[1 + 5u − 21u² + 23u³ − 8u⁴ − θ(1 + 8u)],
    g ≤ ζ(1 + u + θ)(1 + u)²(1 + 8u) = ζ[1 + 11u + 27u² + 25u³ + 8u⁴ + θ(1 + u)²(1 + 8u)].

For θ ≤ 2⁻⁷⁰ = 2⁻¹⁷u, 21u² + θ(1 + 8u) < u and 27u² + 25u³ + 8u⁴ + 2θ < u. This is the claim. ∎

*Count.* The roundings of p and q share one level (their relative errors are averaged with weights α²/ζ² and β²/ζ²),
s is a second level, and the root halves both: to first order they cost u/2 + u/2. The root and the guard product
cost u each. So g/ζ lies in 1 + 8u ± 3u to first order. The guard therefore has to exceed 3u (plus second-order terms)
for a lower bound, and the upper constant is 8 + 3 = 11 plus second-order terms; 12 is the next integer.

**2.3 The unscaled branch** (2⁻⁵⁰⁰ ≤ M ≤ 2⁵⁰⁰, x, y > 0). Here α = M and β = β̂ = N. If N² ≥ 2⁻¹⁰²², F1 gives
q = N²(1 + δ₂), which is (H_θ) with θ = 0. If N² < 2⁻¹⁰²² (N small or subnormal; the square is subnormal or rounds to
0), F2 gives |q − N²| ≤ 2⁻¹⁰⁷⁵ ≤ 2⁻⁷⁵M², because M² ≥ 2⁻¹⁰⁰⁰: (H_θ) with θ = 2⁻⁷⁵. So

    |z|(1 + 4u) ≤ m ≤ |z|(1 + 12u),   m finite,   |z| ≥ M ≥ 2⁻⁵⁰⁰.

Both ends of the interval are safe, with room. At the low end the argument needs M² in the normal range and
2⁻¹⁰⁷⁵/M² small against u; it still goes through at M = 2⁻⁵¹⁰, with θ = 2⁻⁵⁵ = u/4 in place of 2⁻⁷⁵ (both bounds of 2.2 survive a θ of u/4). At
the high end it needs s < 2¹⁰²⁴, which holds up to M = 2⁵¹¹. The limits 2^±500 leave a factor 2¹⁰ and 2¹¹.

**2.4 The scaled branch** (M < 2⁻⁵⁰⁰ or M > 2⁵⁰⁰, M finite, x, y > 0).

*Scaling.* By the frexp hypothesis M = f·2^e with f ∈ [1/2, 1); e ∈ [−1073, 1024]. a := ldexp(M, −e) equals f, a
binary64 number, so it is exact. Let b := N·2⁻ᵉ ∈ (0, f] (real) and b̂ := ldexp(N, −e). Write N = n·2^t with an integer
n < 2⁵³ and t ≥ −1074. If t − e ≥ −1074, b = n·2^(t−e) is a binary64 number (F4) and b̂ = b; this is always the case
when M < 2⁻⁵⁰⁰, where the scaling is upward. If t − e < −1074, which needs M > 2⁵⁰⁰, then b < 2⁵³·2⁻¹⁰⁷⁵ = 2⁻¹⁰²² and
by the ldexp hypothesis b̂ is a point of the subnormal grid within T of b, so 0 ≤ b̂ ≤ 2⁻¹⁰²². Hence: b̂ ≠ b only if
b < 2⁻¹⁰²², and then b̂ ≤ 2⁻¹⁰²².

*(H_θ) for α = a, β = b, β̂ = b̂* (a² ∈ [1/4, 1), b̂ < 1). Three cases. (α) b ≥ 2⁻⁵¹¹: b̂ = b, b² ≥ 2⁻¹⁰²², q =
b²(1 + δ₂). (β) 2⁻¹⁰²² ≤ b < 2⁻⁵¹¹: b̂ = b, and F2 gives |q − b²| ≤ 2⁻¹⁰⁷⁵ ≤ 2⁻¹⁰⁷³a². (γ) b < 2⁻¹⁰²²: b̂ ≤ 2⁻¹⁰²²,
b̂² ≤ 2⁻²⁰⁴⁴ < 2⁻¹⁰⁷⁵, so q = 0, and |q − b²| = b² < 2⁻²⁰⁴⁴ ≤ 2⁻²⁰⁴²a². So (H_θ) holds with θ = 2⁻¹⁰⁷³, and by 2.2

    ζ(1 + 4u) ≤ m_s ≤ ζ(1 + 12u),   ζ = √(a² + b²) = |z|·2⁻ᵉ ∈ [1/2, √2).

The rounding of the scaled smaller component to the subnormal grid (case γ) costs nothing that can be measured: it
happens only where b²/a² < 2⁻²⁰⁴². The guard does not have to pay for it.

*Rescaling.* Let v := m_s·2^e (real); |z|(1 + 4u) ≤ v ≤ |z|(1 + 12u). m_s is a binary64 number in [1/2, 2), so
v = k·2^j with an integer k < 2⁵³, and v cannot lie strictly between Ω and 2¹⁰²⁴.
(a) v ≥ 2¹⁰²⁴: ldexp returns ∞, and m = ∞.
(b) 2⁻¹⁰²² ≤ v < 2¹⁰²⁴: v is a binary64 number (F4; j ≥ −1074 follows from v ≥ 2⁻¹⁰²² and k < 2⁵³), so m′ = v, the test
m′ < 2⁻¹⁰²² is false, and m = v.
(c) v < 2⁻¹⁰²²: by the ldexp hypothesis m′ is a grid point with |m′ − v| < T; so m′ ≤ 2⁻¹⁰²². If m′ = 2⁻¹⁰²² no step is
taken and m = m′ > v. If m′ < 2⁻¹⁰²², the nextafter hypothesis gives m = m′ + T > v. In both cases v < m < v + 2T.
Since v ≥ |z|, case (c) needs |z| < 2⁻¹⁰²².

**2.5 Zero, infinite and nan components.** The code evaluates the unscaled formula for every entry, with the
floating-point warnings off, and overwrites the entries whose M is not in [2⁻⁵⁰⁰, 2⁵⁰⁰] with the scaled result; for
M = 0, ∞ or nan both comparisons of `fast` are false, so these entries are among them. Then every entry with an
infinite component is set to ∞. Then, entries with x = 0 get y, and entries with y = 0 get x. For finite z this is
(iv): x = 0 gives m = y = |z| and y = 0 gives m = x = |z|, exactly, since |Re z| and |Im z| are exact. It holds for
−0 as well (−0 = 0 is true and |−0| = +0), in both branches, and for 0 + 0i (m = +0). The scaled results that are
overwritten are harmless: frexp(0) = (0, 0) gives 0, one step up gives T, and the zero override replaces it.
frexp(∞) and frexp(nan) return an exponent that C leaves unspecified (−1 on the reference host), but ldexp(∞, k) = ∞
and ldexp(nan, k) = nan for every k; so an entry with a nan component is nan after the scaled formula whatever the
exponent was (p + q is nan), it stays nan through the step (nan < 2⁻¹⁰²² is false), and the ∞ override then acts if
the other component is infinite. The ∞ override and the zero overrides commute: on (0, ∞) both give ∞; on (0, nan)
the zero override gives nan; on (∞, nan) only the ∞ override acts. So the result is ∞ if a component is infinite,
otherwise nan if a component is nan, as the statement says.

**2.6 Lemma M.** Let z have finite components.
(i) With a zero component m = |z|. Unscaled branch: m ≥ |z|(1 + 4u). Scaled branch: (a) m = ∞; (b) m = v ≥
|z|(1 + 4u); (c) m > v ≥ |z|(1 + 4u). So m ≥ |z|, and more: m ≥ |z|(1 + 4u) whenever both components are nonzero,
which the statement does not claim.
(ii) Let m be finite. With a zero component m = |z|. Unscaled branch: m ≤ |z|(1 + 12u). Scaled branch, (b): m = v ≤
|z|(1 + 12u); (c): m < v + 2T ≤ |z|(1 + 12u) + 2⁻¹⁰⁷³. If |z| ≥ 2⁻¹⁰²², case (c) cannot occur, and in the unscaled
branch |z| ≥ 2⁻⁵⁰⁰ anyway; so then m ≤ |z|(1 + 12u).
(iii) m = ∞ occurs only in (a), where |z|(1 + 12u) ≥ v ≥ 2¹⁰²⁴ > Ω.
(iv) Section 2.5. ∎

*Remarks.* (1) Since m ≥ |z|(1 + 4u) for two nonzero components, the bound is never exact there;
`modulus_up(3 + 4i)` is 5 + 5 ulp, not 5.
(2) (iii) can be read in both directions: m = ∞ only if |z|(1 + 12u) ≥ 2¹⁰²⁴, and m = ∞ whenever both components are
nonzero and |z|(1 + 4u) ≥ 2¹⁰²⁴. Example: x + i·2⁻¹⁰⁷⁴ gives ∞ for every x ≥ Ω − 7 ulp, while x + 0i gives x. This is
allowed by (iii), but a caller should know that a nonzero imaginary part of any size makes the bound infinite just
below Ω. (3) With a correctly rounded ldexp, case (c) gives m ≤ v + 3T/2; with a truncating one, m ≤ v + T. The term
2⁻¹⁰⁷³ = 2T covers every rounding direction, which is what FP-M allows. (4) (ii) is also a lower bound on |z| in terms
of m; it could serve where a lower bound on a modulus is needed (the open question of the statement). Not pursued here.

**2.7 The corollary.** Let P_j := m_ij·m_j (real). Then P_j ≥ |a_ij||x_j| ≥ 0, by Lemma M (i) or exactness. Two
hypotheses are needed that the statement does not list: (C-a) every modulus bound is finite; (C-b) no product
underflows, that is, P_j = 0 or P_j ≥ 2⁻¹⁰²². Then fl(P_j) = P_j(1 + δ_j) by F1 (an overflow gives ∞, which only
helps). A sum of two non-negative binary64 numbers c, d satisfies fl(c + d) = (c + d)(1 + δ) without exception at the
bottom: below 2⁻¹⁰²² the sum of two multiples of T is a binary64 number and is exact (and an overflow at the top
gives ∞, which again only helps). Any order of summation is a
binary tree with w leaves, and a leaf has at most w − 1 additions above it. By induction over the tree the computed
sum is Σ_j P_j·Π(1 + δ) with at most w factors for each term (one product, at most w − 1 additions), so

    fl(Σ_j m_ij m_j) ≥ (1 − u)^w Σ_j P_j ≥ (1 − wu) Σ_j P_j ≥ (1 − γ_w) Σ_j |a_ij||x_j|,

the last step because γ_w ≥ wu. Nothing is counted for the moduli: they enter only through P_j ≥ |a_ij||x_j|. A
fused multiply-add in the summation removes roundings and the bound stays.

Without (C-b) the inequality is false. a = x = 2⁻⁶⁰⁰ (real, or with a zero imaginary part): the moduli are exact,
fl(2⁻⁶⁰⁰·2⁻⁶⁰⁰) = 0, and |a||x| = 2⁻¹²⁰⁰ > 0. With gradual underflow, F2 gives fl(P_j) ≥ P_j(1 − u) − 2⁻¹⁰⁷⁵ for every
product, and the same induction gives the statement that is true without (C-b):

    fl(Σ_j m_ij m_j) ≥ (1 − γ_w) Σ_j |a_ij||x_j| − w·2⁻¹⁰⁷⁵.

Without (C-a): Lemma M (iii) allows m_ij = ∞ for finite a_ij; if then m_j = 0, the product ∞·0 is nan and the sum is
nan. A bound that is nan must be treated as a failure by the caller; the inequality itself is not true for nan.
If the analyses that use the corollary already carry a no-underflow hypothesis or an underflow term, the corollary
inherits it and should say so.

*Other expressions.* Let E be built from non-negative arguments by sums and products along a fixed tree in which
every path from the root to a leaf passes at most d operations. Under (C-a) and (C-b) for every product in the tree,
the same induction gives Ê(m) ≥ (1 − u)^d E(m) ≥ (1 − γ_d)E(m), and E is non-decreasing in each argument, so
E(m) ≥ E(|a|). The count d holds the sums and products and nothing for the moduli. So the last sentence of the
corollary is right with the same two provisos.

## 3 The hypotheses FP-M: where each is used, what is stronger than needed, what is missing

**Round to nearest, correctly rounded ×, +, √.** Used in F1 for δ₁, δ₃, δ₄, δ₅ and for δ₂ when the square is normal;
in F2 for the square that underflows (cases N² < 2⁻¹⁰²², β and γ). "For subnormal results too" is needed for the
multiplication only: every sum here is at least 2⁻¹⁰⁰⁰ and every root at least 2⁻⁵⁰⁰. Round to nearest is stronger
than (i) needs: with any rounding direction (|δ| < 2u, absolute error below T) the same steps give
g ≥ ζ[(1 − 2u)³(1 + 8u) − ...] = ζ(1 + 2u − 36u² + ...) > ζ, and the rescaling argument (c) does not depend on the
direction. The constants of (ii) and (iii) do need it: with directed rounding the count gives 1 + 14u + ..., not 12u.

**Gradual underflow.** Used at one place that matters: the unscaled branch with N² < 2⁻¹⁰²² (θ = 2⁻⁷⁵). With products
flushed to zero, M = 2⁻⁴⁹⁹ and N = 2⁻⁵¹² give q = 0 in place of 2⁻¹⁰²⁴, a relative loss of 2⁻²⁷ in |z|, far above
the guard; (i) is then false (control NC_flush_to_zero_products, Section 5). It is also what gives subnormal inputs
and results a meaning. In the scaled branch a flushed square would be harmless (θ ≤ 2⁻¹⁰²⁰).

**np.frexp.** The exact exponent places a in [1/2, 1), which gives a² ∈ [1/4, 1) and m_s ∈ [1/2, 2). It is used for
subnormal M (e down to −1073). On this host it is exact on 200,000 samples that include subnormal numbers.

**np.ldexp.** Three clauses, three uses. Exact when the result is a binary64 number: a always, b̂ when b is on the
grid, m′ in case (b). ∞ above Ω: case (a). A neighbour on the subnormal grid, error below T: for b̂ in case (γ), where
any value in [0, 2⁻¹⁰²²] would do, and for m′ in case (c), where this clause is exactly what the one step up
compensates. The clause is weaker than C99 Annex F, as the statement says, and it is all the proof uses. On this host
np.ldexp returned the correctly rounded value in all 197,010 inexact subnormal results sampled, never anything
further than a neighbour. The exact model of the code passes (i) to (iii) with a truncating and with an upward ldexp
as well.

**np.nextafter.** t + T for 0 ≤ t < 2⁻¹⁰²²: case (c).

**One rounding per ufunc call.** Identifies the five roundings. A fused operation would round less often; agreed.
Evidence on this host: the code is bit-identical with a model that rounds each operation once, in 1,009,411 cases
evaluated by array calls (the SIMD loops).

**The thresholds 2^±500.** Conservative by 2¹⁰ and 2¹¹ (Section 2.3).

**The guard 1 + 8u.** Stronger than needed: by the count of 2.2, 1 + 4u already gives (i) ((1 − u)³(1 + 4u) =
1 + u − 9u² + ... > 1), and (ii) would then hold with 1 + 8u in place of 1 + 12u. 1 + 2u does not give (i)
((1 − u)³(1 + 2u) < 1; the control finds violations). The extra 4u is harmless and buys margin.

**The constant 1 + 12u.** Right, and not sharp. The count gives 1 + 11u + 27u² + 25u³ + 8u⁴ + θ-terms, which is above
1 + 11u, so 12 is the least integer this proof yields. The largest ratio found is 1 + 10.513u; no case above 1 + 11u.

**The term 2⁻¹⁰⁷³.** Right for FP-M as stated: an ldexp error below T plus the step T. It cannot be dropped (z =
2⁻¹⁰⁷⁴(1 + i) gives m = 2T against |z| = 1.414T) and T alone is not enough when ldexp rounds to nearest or upward
(largest excess found on this host: 1.5000T; with round to nearest the bound is m ≤ v + 3T/2).

**Missing, small.** (1) The excerpt does not define U; the proof and the check assume U = 2⁻⁵³, so that _GUARD is
1 + 2⁻⁵⁰ exactly. (2) The lemma is for binary64 (or binary32) components; the code does not enforce this (Section 4).
(3) The corollary needs (C-a) and (C-b).

## 4 The code against the statement

Read line by line, the code does what "the computation" says, operation by operation, one ufunc call each: the
branch test is inclusive at both ends as in the statement; the scaled function applies ldexp to x and y rather than
to M and N, which is the same pair; the step up is taken exactly when m′ < 2⁻¹⁰²². The points below are the inputs
on which the code does something the statement does not describe, or describes only in part.

1. *Entries that are overwritten.* The scaled function also receives entries with M = 0, ∞, nan; their results are
   replaced (Section 2.5). Nothing depends on the unspecified exponent that frexp returns for ∞ and nan.
2. *Negative zero.* Treated as zero; the result is +0 or the exact other component (272 checks).
3. *Order of the overrides.* ∞ first, zero second. The order is immaterial, as the two rules never disagree
   (Section 2.5). nan with ∞ gives ∞; 0 with ∞ gives ∞; 0 with nan gives nan. This is also what np.abs returns (51
   checks, and no floating-point error is raised under `np.errstate(all="raise")`).
4. *complex64.* The components are widened to float64 exactly; the result is float64 and equals the complex128 call
   bit for bit; Lemma M applies (50,025 checks). This is about the modulus only: a bound formed in single precision
   is not covered (the author's document, Risks and limits).
5. *Scalars.* A Python complex, a NumPy complex scalar and a 0-d array give a Python float equal to the array result.
6. *Shapes and layouts.* Fortran order, strided views, read-only, big-endian and empty arrays give the same values,
   and the input is not modified.
7. *Large arrays.* No chunking; about five float64 temporaries of the size of the input. The values do not depend on
   the position in the array (2,000,003 entries; offsets, reversal, strides, and 20,000 one-entry calls agree bit for
   bit). Arrays near the memory limit were not run.
8. *Not covered by the statement: object arrays.* An array of dtype object that holds complex numbers has kind "O",
   not "c", and is sent to np.abs, which calls abs() of each element. The result is not an upper bound: m < |z| in
   49,842 of 100,000 random entries, and in 1 of the 3 NumPy counterexamples. The code should reject or convert it.
9. *Not covered: integers.* For integer input np.abs wraps at the most negative value (−2⁶³ stays −2⁶³). "Exact"
   holds for floating dtypes.
10. *Not covered: np.clongdouble wider than binary64.* `astype(np.float64)` then rounds the components to nearest.
    On this host long double is binary64, so this could not be run; by reasoning only: with a zero component the
    override returns the rounded other component, which can be below the true one, so (i) fails there; with two
    nonzero components in the normal range the margin m ≥ |z′|(1 + 4u) absorbs the rounding (|z′| ≥ |z|(1 − u)).
11. *abs_up, sparse input.* The duplicates of the argument are summed in place (a COO matrix with 600 stored entries
    had 495 afterwards), as the docstring says. The moduli bounded are those of the summed, rounded entries. The
    pattern is kept, the result is real, and every entry is ≥ the modulus of the stored entry, exactly, for coo, csr,
    csc, bsr, dia, lil, dok, matrices and arrays (16 checks).
12. *The step up is also taken when the rescaling was exact* (a subnormal m′ that is a grid point). This is
    harmless for (i) and is inside the term 2⁻¹⁰⁷³ of (ii).

## 5 Machine check

Script `docs/proofs/independent/adversarial_fp_modulus-up.py` (first written as `adversarial_modulus_up.py`,
SHA-256 641df231...75f4; in the repository it tests `certify_ed.fp` itself, or an excerpt given with `--code`). Host:
Python 3.11.17, NumPy 2.4.4, SciPy 1.17.1, Windows (build 26200), AVX512F; run of 18 Nov 2026 on the excerpt, 620 s.
The run was made twice (the second after the lower-margin count below was added); every other count was identical in
both. The code under test was the excerpt itself (executed with U = 2⁻⁵³). Every pass/fail decision on Lemma M is a
comparison of rational numbers (`fractions.Fraction` on the binary64 values): m² ≥ x² + y² for (i);
(m − 2⁻¹⁰⁷³)² ≤ (x² + y²)(1 + 12u)² and, for x² + y² ≥ 2⁻²⁰⁴⁴, m² ≤ (x² + y²)(1 + 12u)² for (ii);
(x² + y²)(1 + 12u)² > Ω² for (iii); equality for (iv).

**Cases.** 1,009,411 in 17 sets: A, all ordered pairs of 183 boundary magnitudes (2⁻¹⁰⁷⁴ to 5·2⁻¹⁰⁷⁴, 2⁻¹⁰²² ± 3 ulp,
2⁻⁵³⁷, 2⁻⁵¹¹, 2⁻⁵⁰⁰ ± 3 ulp, 2⁵⁰⁰ ± 3 ulp, 2⁵¹¹, 2¹⁰²³, Ω − 0..3 ulp, and others), 33,489; B, component
ratios 2^±k for k = 0..1100 from 33 bases, 97,880; C, equal components at every exponent,
16,668; D, the three NumPy counterexamples with all signs and orders and scaled by 2^j, 12,596;
F, Pythagorean triples scaled by 2^j, 16,782; G, the border of the subnormal step, 9,626; Z,
one component zero, 40,370; E1 to E8b, random, 770,000 in nine families aimed at the two branches, the
thresholds, the subnormal range, overflow, and underflow of the smaller square; E9, 12,000 cases picked from
5,000,000 random z by a double-double screen (the screen is a selector, not exact; the picked cases are checked
exactly).

**Lemma M on the code.** Violations: (i) 0 of 1,009,411; (ii) with the term 2⁻¹⁰⁷³, 0 of 1,009,411; (ii) without it
for |z| ≥ 2⁻¹⁰²², 0 of 907,125; (iii) 0 of 6,027 infinite results; (iv) 0 of
40,370. 96,113 results were below 2⁻¹⁰²² and 96,259 cases had
|z| < 2⁻¹⁰²². Every case of the proof was reached: unscaled with a normal square 326,967, with an
underflowing square 128,102; scaled, with b̂ = b and a normal square (case α) 393,248, with
b̂ = b and an underflowing square (case β, and case γ when b is on the grid) 72,553, with b̂ ≠ b (case γ) 48,171;
rescaling to ∞ 6,027, to a subnormal value inexactly 90,953, exactly
4,118, and rounded up to 2⁻¹⁰²² 4.
The lower margin of Section 2.6, which the statement does not claim: m < |z|(1 + 4u) in 0 of 963,014 cases with a
finite m and two nonzero components; m < |z|(1 + 5u) in 0; m < |z|(1 + 6u) in 4,157 (a control).

**Exact model.** A model of "the computation", written from the statement with integer arithmetic (each rounding
done on integers, no libm), agrees with the code bit for bit in 1,009,411 of 1,009,411 cases. Run with a truncating
ldexp (differs from the code in 13,639 cases) and with an upward ldexp
(77,314 cases) it has 0 violations of (i), (ii), (iii).

**Negative controls** (violations of (i) unless said otherwise; all on the same cases, so the checks can fail):
guard 1 + 2u, 169 (127 of them in E9); no guard, 661,951; no subnormal
step, 74,728 (ldexp to nearest) and 86,824
(truncating); no scaling, 192,055, and ∞ against (iii) in 213,912; products
flushed to zero, 21,279; numpy.abs itself, below |z| in 769,984 cases
(any to-nearest modulus is below |z| about half the time; this control shows that the check sees values that do not
come from the model). For (ii): m > |z|(1 + 8u) in 382,140 of 907,125 cases, > 1 + 9u in
31,248, > 1 + 10u in 2,602, > 1 + 11u in 0; with no
additive term, 90,279 of 96,259 cases with |z| < 2⁻¹⁰²² violate; with T in
place of 2T, 11,320 (code, ldexp to nearest), 87,618
(model, upward ldexp), 0 (model, truncating ldexp). For information: guard 1 + 4u, 0
violations of (i); guard 1 + 6u, 0.

**Extremes** (floats evaluated from the exact rationals, not pass/fail). (m/|z| − 1)/u lies between 5.4586 and
10.5130 over the cases with |z| ≥ 2⁻¹⁰²² and two nonzero components. The largest m − |z|(1 + 12u) for |z| < 2⁻¹⁰²² is
1.5000 T.

**FP-M on this host** (200,000 samples each, compared with integer reference arithmetic): np.multiply (1,332
subnormal results among them), np.add, np.sqrt, np.frexp (subnormal arguments included), np.ldexp with a normal
result, np.ldexp above Ω, np.nextafter below 2⁻¹⁰²²: 0 deviations each. np.ldexp with a subnormal result: 197,010
inexact, all equal to the correctly rounded value, 0 further than a neighbour; 2,990 exact.

**Corollary.** With moduli from `modulus_up`, w ∈ {1, 2, 3, 5, 10, 100, 1000}, four orders (left to right, random,
np.sum, np.dot), and a rational upper bound for Σ|a_ij||x_j|: 0 violations in 6,784 sums without underflow.
Controls: with products that underflow, 432 of 1,696 sums violate the inequality as stated; with numpy.abs
in place of `modulus_up`, 51 of 1,696 sums violate it (so the moduli would need a rounding count there, as
the statement says); the three explicit cases of Section 2.7 behave as described.

**Limits of this check.** Not run: `np.clongdouble` wider than binary64 (not available on this host; item 10 is
reasoning), arrays larger than 2,000,003 entries, hosts other than this one (for other ldexp roundings the exact
model stands in). The excerpt does not show the definition of U. The double-double screen and the extremes are not
exact; everything else is.

## 6 Suggested edits (for the author; none changes Lemma M)

1. Corollary: add "if no product underflows and the moduli are finite", or state it with the term − w·2⁻¹⁰⁷⁵ and say
   that a nan bound counts as a failure.
2. Statement, first sentence of "the computation": "for real floating input".
3. Code: raise for object arrays and for complex types wider than complex128 (or round their components upward), so
   that every accepted input is covered by Lemma M.
4. Optional, for the record: m ≥ |z|(1 + 4u) when both components are nonzero; ∞ is returned from
   |z| ≈ Ω(1 − 7u) on when both components are nonzero; "for subnormal results too" is needed for the multiplication
   only.

## 7 Runs and resolution (added in the repository)

* Run of 18 Nov 2026, on the excerpt: the counts of section 5 (1,009,411 exact cases, 620 s).
* `python docs/proofs/independent/adversarial_fp_modulus-up.py --workers 6`, on `certify_ed.fp` at commit 249b8ae of
  `fix/upper-moduli` (after two review rounds; the second added passes
  without a copy of the input, 0 + 0i on the unscaled branch, a float for every scalar, integer sparse data stepped
  up; output in `docs/proofs/runs/adversarial_fp_modulus-up.txt`): the same 1,009,411 exact cases; (i) 0 violations,
  (ii) 0 (907,125 with |z| ≥ 2⁻¹⁰²²), (iii) 0 in 6,027 infinite results, (iv) 0 in 40,370; lower margin 1 + 4u: 0
  violations in 963,014; code bit-identical with the exact model; all negative controls detected; corollary 0
  violations in 6,784 sums without underflow, controls 432 of 1,696 (products that underflow) and 51 of 1,696
  (`numpy.abs`); special inputs 0 failures (integer input returns [2⁶³ stepped up, 5]; an object array is rejected
  with TypeError); expectations not met: 0 (454 s).
* Resolution by the author of `docs/proofs/fp_modulus-up.md` (2026-11-18): the corollary is stated for finite moduli
  with the term w·2⁻¹⁰⁷⁵, absent when no product underflows, and its general form with the same provisos (suggested
  edit 1); "for real input" reads "real floating input", and integers are converted to float64 and stepped up from 2⁵³
  (edit 2); object arrays, sparse input and complex types wider than complex128 are rejected with TypeError (edit 3);
  the lower margin m ≥ |z|(1 + 4u) is recorded as a remark (edit 4). A non-finite bound makes the records that rest on
  it INCONCLUSIVE (S2, S3, S1 on a sector isometry, the variational and moment records; `tests/test_nonfinite_bounds.py`
  and, with an infinite upper modulus, `tests/test_nonfinite_moduli.py`), as edit 1 asks for a nan bound. Lemma M is
  unchanged.

## Re-derivation of the resolution (2026-12-08)

Not a human check. Written from the current section 1 and the code of branch docs/d62-proofs only; the author's proof
of the resolution not read; the comparison follows below once written.

### Proofs

**Corollary (no rounding count for moduli), first sentence.** Hypotheses as stated: a_ij, x_j stored entries, w the
number of stored entries of row i, m_ij ≥ |a_ij| and m_j ≥ |x_j| **finite** binary64 numbers. All m are ≥ 0 (a
modulus bound that is finite and ≥ an absolute value is non-negative). Under (M-U) of `int05_underflow.md` each
product satisfies fl(m_ij m_j) = m_ij m_j(1 + δ) + η with |δ| ≤ u, |η| ≤ 2⁻¹⁰⁷⁵, δη = 0; the operands are finite and
non-negative, so the exact product is ≥ 0 and fl of it is ≥ m_ij m_j(1 − u) − 2⁻¹⁰⁷⁵ ≥ |a_ij||x_j|(1 − u) − 2⁻¹⁰⁷⁵.
A sum of non-negative finite binary64 numbers never underflows (the exact sum of two non-negative numbers of the
grid is ≥ the larger, hence its rounding is exact or above the larger; in particular no η term arises for additions
with non-negative operands): fl(p + q) ≥ (p + q)(1 − u) for p, q ≥ 0 finite. Summing the w products in any order
uses w − 1 additions; each value on a path from a leaf to the root meets at most 1 product and at most w − 1
additions, so by the standard product-of-(1 − u) estimate (Higham, Lemma 3.1, applied downward) the computed sum is
at least (1 − u)^w Σ_j m_ij m_j − (number of products)·2⁻¹⁰⁷⁵·(1 − u)^{w−1}. Since (1 − u)^w ≥ 1 − γ_w and
(1 − u)^{w−1} ≤ 1, the computed sum is ≥ (1 − γ_w) Σ_j |a_ij||x_j| − w·2⁻¹⁰⁷⁵. The hypothesis wu < 1 (needed for
γ_w = wu/(1 − wu) to be defined and for 1 − γ_w ≤ (1 − u)^w) is **not stated**; for w ≥ 2⁵³ the inequality is
vacuous or γ_w undefined. This is a wording gap, not a false bound. With the hypothesis "no exact product
m_ij m_j is a nonzero number below 2⁻¹⁰²²" every η is 0 (a product that is exactly representable or normal is
rounded with relative error only, under (M-U) δη = 0 and η ≠ 0 only in the subnormal range), so the additive term
is absent, as the statement says. One subtlety: a product may be exactly 0 (m_ij = 0), which is "not a nonzero
number below 2⁻¹⁰²²"; then η = 0 as well. Correct.

The earlier finding is met: finiteness of every m is now a hypothesis of the sentence, and the additive term
w·2⁻¹⁰⁷⁵ makes the inequality true at a = x = 2⁻⁶⁰⁰ (m m rounds to 0, right-hand side (1 − γ₁)2⁻¹²⁰⁰ − 2⁻¹⁰⁷⁵ < 0).

**Corollary, general sentence (trees).** Hypotheses: arguments finite, non-negative, no product in the tree
underflows, every root-to-leaf path passes at most d operations, (d)u < 1 (again not stated, needed for γ_d).
By induction on the tree: each node value v̂ satisfies v̂ ≥ (1 − u)^{k} v with k the number of operations on the
longest path below it, since sums of non-negative numbers lose at most (1 − u) per addition and products at most
(1 − u) per product with no η (no-underflow hypothesis), and (1 − u)^d ≥ 1 − γ_d. Also needed: no intermediate
value overflows — if a node overflows to +∞ the claim still holds (∞ ≥ anything), so overflow is harmless here as
long as no ∞ meets a 0 factor; with all arguments finite and non-negative, a product ∞·0 can only arise if a
subtree overflowed and a sibling argument is 0, and then the node is nan, which is **not** ≥ anything. The
statement does not exclude this. It is covered in substance by the last sentence ("If a modulus bound is ∞ …"),
which however speaks of an infinite *modulus bound*, not of an infinite *intermediate*. GAP (small, wording): the
general sentence needs "no intermediate value is infinite", or the reader must read the ∞·0 sentence as covering
internal overflow too.

**Refusals.** The statement now rejects object arrays, scipy sparse, and complex types wider than complex128 with
TypeError, and treats integers by `np.abs(z.astype(float64))` with one step up from 2⁵³ (never `np.abs` on the
integer type, so the most negative integer does not wrap). I re-derive: for |z| < 2⁵³ the conversion int → float64
is exact and `np.abs` exact, so m = |z|; for |z| ≥ 2⁵³ the conversion rounds to nearest, so the result is within
one ulp, and one `nextafter` upward gives m ≥ |z| (equality when the conversion was exact). Correct, and the three
earlier code findings are now stated hypotheses or refusals.

### Code

- Refusal of sparse: `fp.py:292-293`. Real floating branch (exact `np.abs`): `296-298`; the NumPy scalar for a type
  wider than binary64 is returned unrounded (`298`, test `nmant <= 52`).
- Integer/boolean branch: `299-304`; `300` converts before `np.abs` (no wrap), `301-303` step up from 2⁵³.
- Refusal of object and other dtypes: `305-306`; refusal of complex wider than complex128: `307-308`.
- Scalar complex: `309-313`; array: `314-316`, blocked by `_modulus_up_into` `319-343`.
- The five roundings and the guard: `_modulus_up_block` `353-358` (squares `353-354`, sum `355`, sqrt `357`, guard
  `358`); the scaled branch `_modulus_up_scaled` `247-264` with the final upward step for subnormal results `261-263`.
- Zero components exactly: `363-367`; infinite components forced to ∞ **before** the zero overwrite, `362` — note
  the order: `362` sets ∞ where a component is infinite, then `363-367` can overwrite with the other component. For
  x = 0, y = ∞ this writes m = y = ∞ (fine); for x = ∞, y = 0 it writes m = x = ∞ (fine). No case turns an ∞ into a
  finite value, since the overwrite copies the *other* component and that component is the one left.
- The corollary itself is not code; it is used by callers that form Σ m_ij m_j. The hypotheses "finite" and "no
  product underflows" must be discharged at each call site; `fp.py:593-599` (`underflow_scan`) is the mechanism the
  S4/C-12 paths use.

### Comparison with section 2 (read after the above)

The author's proof of the corollary matches mine step for step and with the same constants. Both use P_j = m_ij m_j
≥ |a_ij||x_j| ≥ 0, the model fl(P_j) ≥ P_j(1 − u) − 2⁻¹⁰⁷⁵ of FP-M (my (M-U) of `int05_underflow.md`), and the
remark that an addition of two non-negative binary64 numbers carries no additive term. The author's justification of
that remark is sharper than mine and is the better one: when the exact sum of two non-negative binary64 numbers is
below 2⁻¹⁰²², the sum is itself a binary64 number and is exact. My argument ("the exact sum is ≥ the larger operand,
hence its rounding is exact or above") gives the same conclusion for the no-underflow case but is not the clean
reason; I adopt the author's.

Two differences of bookkeeping, neither affecting the constant. (i) The author factors the estimate as
(1 − u)^(w−1) Σ_j fl(P_j), i.e. the w − 1 additions first and the w products afterwards; I counted along a
root-to-leaf path. Both give (1 − u)^w Σ_j P_j − w·2⁻¹⁰⁷⁵ and both use (1 − u)^(w−1) ≤ 1 to carry the additive term
across the additions. (ii) The author passes from (1 − u)^w to 1 − γ_w through 1 − wu: "(1 − u)^w ≥ 1 − wu ≥ 1 − γ_w".
The first inequality is Bernoulli and needs nothing; the second needs γ_w ≥ wu, i.e. γ_w = wu/(1 − wu) with
wu < 1. So the author's chain exhibits the same unstated hypothesis I flagged (Finding 1): at wu = 1 the middle term
1 − wu = 0 is still a true lower bound, but γ_w is undefined and the final inequality has no meaning. The gap is one
of wording in both the statement and the proof, and the route through 1 − wu makes the missing hypothesis plain.

The author's counterexample for the form without the additive term is mine: a = x = 2⁻⁶⁰⁰, fl(2⁻¹²⁰⁰) = 0 <
(1 − γ₁)2⁻¹²⁰⁰. The author cites it to the re-derivation's own section 2.7, so the two agree on the need for the
term.

The general (tree) form is dispatched in one sentence — "the same induction over the tree, since E is non-decreasing
in each argument". My induction is the same. The sentence does not address the case an internal node overflows to ∞
and meets a zero sibling factor, which is Finding 2; monotonicity of E in each argument is a statement about the
exact expression and does not cover a computed nan. The author's proof therefore does not close that gap, and my
verdict on the general sentence stands.

The author's proof says nothing about the refusals and the integer path; those are section 3 material and my
re-derivation of them is unchanged.

### Runs

Scale 1, seed 20261208, certify_ed 3.3.1.dev0, wall time 21.8 s. Section A: checked 11474, observations 2288,
violations 0, exceptions of the code under test 0, script errors 0. The observations are of two kinds, both outside
the hypotheses of the no-underflow variant: rows in which a product underflows (so the additive term w·2⁻¹⁰⁷⁵ is the
one that carries the bound, w = 3, 6, 7 among those printed) and rows whose moduli or sum are not finite (w = 4, 8).
No case inside the hypotheses was below the bound.

Negative controls for this section. NC-A1 (the term w·2⁻¹⁰⁷⁵ removed, on rows with an underflowing product) detected
600 of 600 — the strongest control here, and the one that pins the term. NC-A3 (relative slack removed, γ_w → 0)
detected 305 of 600: the misses are cases where the sum happens to round upward or is exact, so the inequality has
genuine slack there and the control is informational for those inputs, not ill-posed. NC-A2 (modulus without the
(1 + 8u) guard) detected 2842 of 4000 and NC-A4 (integer conversion without the step up from 2⁵³) detected 723 of
1500: in both, the misses are the inputs where the deleted correction was not needed (an exactly representable
modulus; an integer below 2⁵³ or one whose conversion happens to be exact), so again slack rather than ill-posedness.
Every control here detected something, so none is vacuous.

### Findings

1. **No hypothesis wu < 1 (resp. du < 1) in the corollary.** Unchanged, and confirmed by section 2: the author's
   chain (1 − u)^w ≥ 1 − wu ≥ 1 − γ_w uses γ_w ≥ wu, which holds exactly when wu < 1. Exact instance: w = 2⁵³ gives
   wu = 1 and γ_w undefined. Wording gap in statement and proof; add (w)u < 1/2 as elsewhere.
2. **Internal overflow in the general (tree) sentence.** Unchanged. Exact instance: d = 2, tree (a·b)·c with
   a = b = 2¹⁰²³, c = 0. No product underflows; the computed value is ∞·0 = nan and "nan ≥ (1 − γ₂)·0" is false.
   Section 2 dispatches the tree form by monotonicity of the exact expression E, which does not reach a computed
   nan, so the gap is not closed by the author's proof. Fix: add "and no intermediate value is infinite".
3. **Earlier finding (a = x = 2⁻⁶⁰⁰, ∞·0 = nan, non-finite moduli):** resolved; section 2 uses the same
   counterexample for the additive term.
4. **Object arrays, integer wrap, np.clongdouble:** resolved by the refusals (`fp.py:292-293, 305-308`) and the
   integer path (`fp.py:300`). None.
5. Lemma M itself (unchanged) re-verified as before, and untouched by section 2: none.
6. Runs: no violation inside the hypotheses; one control (NC-A3) with partial detection explained by slack. None.

### Verdict

- Corollary, first sentence (sum over a row, with w·2⁻¹⁰⁷⁵): **AGREES-WITH-REMARKS** — the author's proof is my
  proof with the same constants, and its better reason for "no additive term in an addition of non-negatives" is
  adopted; remark: the hypothesis wu < 1 is used in both and stated in neither. Earlier finding **RESOLVED**.
- Corollary, general sentence (tree of depth d): **GAP** — an internal overflow meeting a zero factor gives nan
  inside the stated hypotheses (Finding 2); section 2's one-sentence induction does not cover it. Earlier finding
  **PARTLY RESOLVED**.
- Refusals and inputs (object arrays, integers, wider complex): **AGREES**. Earlier finding **RESOLVED**.

**Verdict: AGREES-WITH-REMARKS overall, with one small GAP in the general sentence of the corollary.**
UNVERIFIED (D-12).

## Re-derivation of the second resolution (2026-12-08)

Not a human check. Written from the current section 1 and the code of branch docs/d62-proofs only; the author's proof
of the resolution not read; the comparison follows below once written.

### Proofs

**Corollary, first sentence (row sum, w·2⁻¹⁰⁷⁵).** Unchanged by the resolution and re-proved here. Hypotheses: the
m_ij, m_j are finite binary64 numbers with m_ij ≥ |a_ij|, m_j ≥ |x_j|, w ≥ 1 stored entries, wu < 1/2 (now stated),
model (M-U) fl(t) = t(1 + δ) + η, |δ| ≤ u, |η| ≤ 2⁻¹⁰⁷⁵, δη = 0, round to nearest. Each product satisfies
fl(m_ij m_j) ≥ m_ij m_j(1 − u) − 2⁻¹⁰⁷⁵ ≥ |a_ij||x_j|(1 − u) − 2⁻¹⁰⁷⁵, since m_ij m_j ≥ |a_ij||x_j| ≥ 0. The w − 1
additions act on non-negative operands; an addition of two non-negative binary64 numbers whose exact sum is below
2⁻¹⁰²² is exact (both operands lie on the grid 2⁻¹⁰⁷⁴ℤ and so does the sum, which is representable there), so each
addition contributes only a factor (1 − u) and no η. In a sum, each leaf is multiplied by the rounding factors of the
operations on its own root-to-leaf path only, of which there are at most w: hence
fl(Σ) ≥ (1 − u)^w Σ m_ij m_j − w·2⁻¹⁰⁷⁵ ≥ (1 − wu)Σ|a_ij||x_j| − w·2⁻¹⁰⁷⁵ ≥ (1 − γ_w)Σ − w·2⁻¹⁰⁷⁵, the Bernoulli step
needing wu ≤ 1 and γ_w ≥ wu needing wu < 1; wu < 1/2 as now stated gives both and defines γ_w. With no underflowing
product the η terms vanish and the additive term is absent. Same constants as the author. The run confirms this
empirically: 6683 checked cases (random moduli, complex entries, zero factors, near-overflow and all-subnormal rows),
0 violations, and the control that removes w·2⁻¹⁰⁷⁵ on rows whose every product is subnormal fires 189 of 200 — so
the additive term is not slack, it is needed.

**Corollary, general sentence (tree of depth d), as changed.** Hypotheses now: non-negative finite arguments,
du < 1/2, no product underflows, no intermediate value is infinite. Claim: fl(E) ≥ (1 − γ_d)E with d = the maximum
number of operations on a root-to-leaf path. The induction that works for a sum does not transfer to a product. Write
the invariant v ≥ (1 − u)^{p(v)}E(v). At an addition the two children's factors are **selected** — the smaller leaf
factor bounds both branches — so p = 1 + max(p₁, p₂), which is the path depth. At a multiplication the two children's
factors **multiply**: fl(v₁v₂) ≥ v₁v₂(1 − u) ≥ (1 − u)^{1+p₁+p₂}E₁E₂, and 1 + p₁ + p₂ can exceed 1 + max(p₁, p₂).
Concretely the balanced tree (a·b)·(c·e) has d = 2 but the monomial abce carries three multiplications, so the honest
factor is (1 − u)³, which is below (1 − γ₂) once the three roundings are near-maximal and downward. The constant
established by the induction is therefore (1 − γ_D) with D = the **total number of operations in the tree** (more
precisely, the maximum over monomials of the number of operations whose factor that monomial carries, which equals
the number of multiplications below the root plus the path count of additions); for a sum-only tree D and d agree,
which is why the first sentence is sound. So the general sentence, with d = per-path operation count, is false as
written. This is finding F-G1, now exhibited rather than conjectured.

**The counterexample.** The directed search of section A3 of the script found leaves whose square and whose square's
square each round down by nearly a full half-ulp: a = b = c = e = 0x1.6a56bdd3cfbbbp+0, fl(a·a) =
0x1.006cb71f8f486p+1, fl(fl(a·a)·fl(a·a)) = 0x1.00d99c6a242fcp+2, while E = a⁴ exactly. The deficit is
(1 − γ₂)E − fl(E) = 4.226409945773911e−16 > 0, so the stated bound fails on a tree with d = 2, all leaves finite and
positive, no underflow and no infinite intermediate — inside the stated hypotheses. The random tree search of section
A2 found 11 further violations of the stated constant, at d_path = 2 (d_tot = 3) and d_path = 3 (d_tot = 7), e.g.
computed = 0x1.0000003343a58p+2 at d_path = 2. None of these 11, and none of the 7149 random cases, violated the
repaired constant (1 − γ_{d_tot}): that inequality was checked on every case and never failed.

**Non-finite moduli and the added clauses.** "If a modulus bound is ∞, the computed value can be ∞ or nan; the
corollary then says nothing" excludes the earlier Finding 3 case. The added "no intermediate value is infinite"
closes Finding 2: with a = b = 2¹⁰²³, c = 0, d = 2, the intermediate a·b is ∞, so the hypotheses are not met. The
first sentence needs no such clause: sums of non-negative finite-or-∞ values never produce nan, and an ∞ sum bounds
everything finite. So both added clauses do their job; what they do not repair is the constant.

**wu < 1/2.** Now stated for the row sum and for the tree (du < 1/2). Finding 1 of the earlier re-derivation is
closed as a wording gap: w = 2⁵³ is excluded by hypothesis, and `fp.gamma` refuses the complementary range.

### Code

`fp.py:34` u = 2⁻⁵³; `fp.py:95-100` `gamma` raises for nu ≥ 0.5, matching the stated wu < 1/2 and du < 1/2. The
moduli come from `fp.modulus_up` (`fp.py:267-316`) and `fp.abs_up` (`fp.py:370-397`), complex entries through
`_modulus_up_block` (`fp.py:346-367`) and `_modulus_up_scaled` (`fp.py:247-264`), with the refusals at
`fp.py:292-293` (sparse), `fp.py:305-306` (non-numeric dtype), `fp.py:307-308` (wider than complex128) and the
integer step-up at `fp.py:300-303`; the zero-component path is `fp.py:363-367` and the infinite-component path
`fp.py:362`. These are unchanged by the resolution. The corollary is a statement about the *caller's* sums and
products and has no code of its own: no guard anywhere in `fp.py` or `ozaki.py` checks "no intermediate value is
infinite", and nothing computes a tree depth, so a caller that reads the general sentence literally and counts its
per-path depth would use a constant that F-G1 shows to be too small. Which callers invoke the general sentence, and
with which trees, is stated by each analysis document and is not re-checked here.

### Comparison with section 2 (read after the above)

The author's proof of the first sentence and mine agree step for step: non-negativity of P_j from Lemma M (i), the
model bound fl(P_j) ≥ P_j(1 − u) − 2⁻¹⁰⁷⁵, exactness of a non-negative addition whose sum is below 2⁻¹⁰²², at most
w − 1 additions per term, and (1 − u)^w ≥ 1 − wu ≥ 1 − γ_w by Higham 2002, Lemma 3.1. The author's chain uses the
uniform factor (1 − u)^(w−1) over the whole sum rather than my per-path count; for a sum the two coincide, and the
author's is the cleaner bookkeeping. The author's counterexample for dropping w·2⁻¹⁰⁷⁵ (a = x = 2⁻⁶⁰⁰, product
flushing to 0) is the same phenomenon NC-A1 detects. No divergence.

The general sentence is where we part. The author writes "the general form follows by the same induction over the
tree, since E is non-decreasing in each argument", and then, for the tree form, "by induction over the tree the
computed value at a node of depth e is at least (1 − u)^e times the exact value of its subtree". That last step is
the one my re-derivation rejects: at a multiplication node the children's accumulated factors multiply, so the
invariant (1 − u)^(depth) is not preserved — the author's induction silently assumes it is. Monotonicity of E in its
arguments, which the author invokes, is true and is what lets one replace |a_ij| by m_ij; it does not control the
accumulation of rounding factors, which is the separate point at issue. The hypotheses the author adds (finite
arguments, du < 1/2, no underflowing product, no infinite intermediate) are exactly the ones I verified do their
job, and the author's nan instance (2¹⁰²³·2¹⁰²³)·0 is the earlier Finding 2, now excluded. So the disagreement is
isolated to one inductive step and to the identity of d, not to the hypotheses: with d read as the total operation
count the author's conclusion holds, and my A3 counterexample (d_path = 2, d_tot = 3) shows the per-path reading is
false. The author's proof as written does not establish the stated constant.

### Runs

Section A at scale 1: A1 row sum, 6683 checked, 817 observations, 0 violations; A2 random trees, 7149 checked, 4851
observations, 11 violations of the stated constant and 0 of (1 − γ_{d_tot}); A3 directed search, 1 checked, 1
violation, 1 tight balanced tree constructed. Controls: NC-A4 (tree constant lowered to γ₂/2 on tight balanced
trees) detected 200 of 200; NC-A1 (w·2⁻¹⁰⁷⁵ removed on all-subnormal rows) detected 189 of 200 — the 11 misses are
rows whose exact sum, though every product underflows, still exceeds (1 − γ_w)Σ|a||x| without the additive term, so
the inequality has slack there and the control is informational for those cases, not ill-posed; NC-A2 (γ_w halved)
detected 1 of 200 — random rows consume a negligible fraction of the γ_w budget and no tight case is constructed for
the row sum, so this control is informational, not ill-posed: a tight-row generator would be needed to make it
decisive. Overall the run exits 1 on the 12 violations of the stated tree constant.

### Findings

1. **F-G1 (ERROR in the general sentence as reworded) — exact counterexample.** Leaves
   a = b = c = e = 0x1.6a56bdd3cfbbbp+0, tree (a·b)·(c·e), d = 2 operations on every root-to-leaf path, all values
   finite and positive, no product underflows, no intermediate is infinite, du = 2u < 1/2. Computed:
   fl(a·b) = fl(c·e) = 0x1.006cb71f8f486p+1, root fl = 0x1.00d99c6a242fcp+2. Exact E = a⁴. Then
   (1 − γ₂)E − fl(E) = 4.226409945773911e−16 > 0, so fl(E) < (1 − γ₂)E. The author's induction asserts the invariant
   (1 − u)^e at depth e; here e = 2 but three multiplications bear on the monomial a⁴. The repaired constant
   (1 − γ₃) holds here, and held on every one of the 7149 random trees and the 11 violating ones.
2. **A2, random trees.** 11 violations of the stated constant inside the hypotheses, at d_path ∈ {2, 3} with
   d_tot ∈ {3, 7}, e.g. computed = 0x1.0000003343a58p+2 at d_path = 2, d_tot = 3 (so a single extra multiplication
   already suffices). 0 violations of (1 − γ_{d_tot}) throughout.
3. **Finding 2 of the earlier re-derivation (internal overflow, (a·b)·c with a = b = 2¹⁰²³, c = 0).** Resolved by
   the added hypothesis "no intermediate value is infinite", which the author's proof names and uses with the same
   instance. The 4851 observations of A2 are the cases the script discarded for leaving the hypotheses. None.
4. **Finding 1 of the earlier re-derivation (missing wu < 1).** Resolved: "wu < 1/2" and "du < 1/2" are stated and
   `fp.gamma` (`fp.py:98-99`) refuses the complement; the author uses Higham Lemma 3.1 under the same condition.
   None.
5. **The additive term w·2⁻¹⁰⁷⁵ is necessary.** NC-A1 detected 189 of 200; the author's own counterexample
   a = x = 2⁻⁶⁰⁰ is of the same kind. The 11 misses are slack cases, informational. None (the statement carries it).
6. **Control NC-A2 (γ_w halved) detected 1 of 200, informational.** Not ill-posed, but undecisive without a
   tight-row generator. None.

### Verdict

- Corollary, first sentence (row sum, w·2⁻¹⁰⁷⁵): **AGREES** — my proof gives it with the same constants under the
  now stated wu < 1/2, step for step as the author's, and 6683 exact-rational cases found no violation. Earlier
  finding **RESOLVED**.
- Corollary, general sentence (tree of depth d), as changed: **ERROR** — the added hypotheses close the overflow
  hole, but the constant (1 − γ_d) with d = the per-path operation count is false: the balanced tree
  (a·b)·(c·e) with a = b = c = e = 0x1.6a56bdd3cfbbbp+0 violates it inside the hypotheses (F-G1), as do 11 random
  trees; the author's induction "(1 − u)^e at depth e" is the step that fails, since factors multiply at a product
  node. The bound with d = the total operation count held on every case checked. Earlier finding **PARTLY
  RESOLVED** (overflow resolved; the resolution left standing a false constant).
- Refusals and inputs (object arrays, integers, wider complex): **AGREES**, unchanged. Earlier finding **RESOLVED**.

**Verdict: AGREES-WITH-REMARKS for the first sentence and the refusals; ERROR in the general sentence of the
corollary, with an exact counterexample inside the stated hypotheses, and the author's inductive step for the tree
identified as the failing step.** UNVERIFIED (D-12).

## Re-derivation of the corrected tree sentence (2026-12-08)

Not a human check. Written from the current corollary only; the author's proof not read; the comparison follows
below once written.

### Proofs

**Setting and hypotheses.** Let T be a fixed finite binary tree whose leaves carry non-negative binary64 arguments
m₁, …, m_k and whose internal nodes are labelled "+" or "·", each with two children. Write E(v) for the exact real
value of the subtree at node v (arguments taken exactly, all operations exact) and f(v) for the value computed in
binary64, one rounding per internal node, in the order given by the tree. The hypotheses I use are exactly these:
(H1) binary64, round to nearest (any tie rule), u = 2⁻⁵³; (H2) the standard model fl(a ∘ b) = (a ∘ b)(1 + δ),
|δ| ≤ u, for every node whose exact result is finite and does not underflow; (H3) every argument is a finite
binary64 number and non-negative; (H4) no product in the tree underflows, i.e. no exact product of the two computed
factors at a "·" node is a nonzero number of magnitude below 2⁻¹⁰²²; (H5) no computed intermediate is infinite
(hence none is nan: with non-negative finite inputs and no overflow, 0·∞ cannot arise); (H6) d u < 1/2 with d the
rounding count defined below, so that γ_d = d u / (1 − d u) is defined and positive. The rounding count is
d(leaf) = 0, d(sum) = max(d₁, d₂) + 1, d(product) = d₁ + d₂ + 1.

**Sums do not underflow, and products are the only underflow risk.** Under (H3) every computed value is
non-negative, so at a "+" node the exact sum s = f(v₁) + f(v₂) of two non-negative binary64 numbers satisfies
s ≥ max(f(v₁), f(v₂)); if s is in the subnormal range then both addends are subnormal, and the sum of two binary64
numbers that are integer multiples of 2⁻¹⁰⁷⁴ and whose exact sum is below 2⁻¹⁰²² is itself such a multiple and is
therefore computed exactly (Sterbenz-type exactness in the subnormal range: addition of subnormals is exact).
Hence fl(f(v₁) + f(v₂)) = (f(v₁) + f(v₂))(1 + δ) with |δ| ≤ u holds at every "+" node, either by (H2) when the
result is normal or with δ = 0 when it is subnormal. For a "·" node (H4) supplies the no-underflow hypothesis of
(H2) directly. With (H5) no result is infinite, so (H2) applies at every internal node. **This is the one place
where the hypothesis "no product underflows" is needed and sufficient; the corollary does not need a separate
hypothesis on sums.** Note that (H4) as stated speaks of the product of the *computed* factors, which is the
quantity actually rounded; read as a statement about exact moduli it would not cover the computed operands, so I
take the computed reading. This is a remark on wording, not a gap in the bound.

**Claim.** Under (H1)–(H6), f(root) ≥ (1 − γ_d) E(root), where E(root) is the exact value at the exact
(non-negative, finite) arguments and d = d(root).

**Proof (induction on the tree), with the sharper invariant (1 − u)^d.** I prove the stronger statement
f(v) ≥ (1 − u)^{d(v)} E(v) for every node v, and then compare with 1 − γ_d.

*Leaf.* d = 0 and f = E exactly, so f ≥ (1 − u)⁰E.

*Sum node v with children v₁, v₂, counts d₁, d₂.* By the induction hypothesis f(v_i) ≥ (1 − u)^{d_i} E(v_i) ≥
(1 − u)^{m} E(v_i) with m = max(d₁, d₂), since 0 ≤ 1 − u < 1 and E(v_i) ≥ 0. Adding, f(v₁) + f(v₂) ≥
(1 − u)^m E(v). One rounding gives f(v) ≥ (1 − u)(f(v₁) + f(v₂)) ≥ (1 − u)^{m+1} E(v) = (1 − u)^{d(v)} E(v).
Non-negativity of E(v_i) is essential here and is supplied by (H3).

*Product node v with children v₁, v₂.* By the induction hypothesis and non-negativity of both factors,
f(v₁) f(v₂) ≥ (1 − u)^{d₁} (1 − u)^{d₂} E(v₁) E(v₂) = (1 − u)^{d₁+d₂} E(v). Multiplying two lower bounds requires
both to be non-negative, which (H3) gives. One rounding gives f(v) ≥ (1 − u)^{d₁+d₂+1} E(v) = (1 − u)^{d(v)} E(v).
**This is exactly the step that fails for the per-path count: at a product the exponents add, they do not
maximise.** The corrected definition d(product) = d₁ + d₂ + 1 is precisely what the induction produces.

*From (1 − u)^d to 1 − γ_d.* Standard (Higham 2002, Lemma 3.1): for d u < 1/2, (1 − u)^d ≥ 1 − d u ≥ 1 − γ_d, the
first by Bernoulli's inequality (1 − u)^d ≥ 1 − d u for 0 ≤ u ≤ 1 and d ≥ 0 integer, the second because
γ_d = d u/(1 − d u) ≥ d u when d u < 1. Hence f(root) ≥ (1 − u)^d E(root) ≥ (1 − γ_d) E(root). Hypothesis (H6) is
used only to make γ_d defined and finite; the invariant (1 − u)^d itself needs no bound on d u. ∎

**Tightness of the constant and the exponent count.** The exponent d(root) cannot be lowered to the per-path count
in general: the counterexample of the earlier finding, a = b = c = e = 0x1.6a56bdd3cfbbbp+0 in (a·b)·(c·e), has
per-path count 2 and rounding count 3, three roundings bear on the monomial a⁴, each rounding down by close to u,
and the computed root lies below (1 − γ₂)a⁴ and above (1 − γ₃)a⁴. For a general tree the rounding count d(root) is
the number of internal nodes whose rounding can, in the worst case, all bear on one and the same monomial; the
invariant above shows it is never exceeded. The corollary's parenthetical "(when every product has an argument as
one factor, as in the row sum above, d is the largest number of operations on a path from the root to a leaf)" is
correct: if every "·" node has a leaf child, then d₁ + d₂ + 1 with one of d₁, d₂ equal to 0 reduces to
max(d₁, d₂) + 1, so the recursion coincides with the path-length recursion.

**The row-sum specialisation.** For the row sum of w products m_ij m_j, each product has a leaf as each factor
(d = 1), and the w − 1 additions give, in any order, d(root) = max over the addition tree, which is at most
1 + (w − 1) = w in a linear order and equals 1 + ⌈log₂ w⌉ for a balanced order; in every order d(root) ≤ w, so
(1 − γ_w) is implied by the general sentence, consistently with the first sentence of the corollary. The general
sentence is therefore not weaker than the first sentence on its own instance.

**On "no intermediate value is infinite".** (H5) is needed and is stated. Without it the standard model fails at
the overflowing node, and moreover the corollary's own example 2¹⁰²³ · 2¹⁰²³ · 0 yields nan, for which the
inequality is meaningless (nan ≥ x is false). With (H3) and (H5) all computed values are finite and non-negative,
so no nan arises. Remark: (H5) is a hypothesis on the *computed* values; an exact value may exceed the binary64
range only if some computed value does, since all computed values are lower bounds of the corresponding exact
values divided by nothing larger than 1 — more precisely f(v) ≤ (1 + u)^{d(v)} E(v) is not claimed by the
corollary and is not needed here.

**Zero arguments.** If some argument is 0 then E(root) may be 0, and the claim reads f ≥ 0, which holds since all
computed values are non-negative. No division by E occurs anywhere in the proof, so zeros are harmless.

**Signed zeros and ties.** The proof uses only fl(a ∘ b) = (a ∘ b)(1 + δ), |δ| ≤ u, which holds for round to
nearest with any tie rule; no assumption on ties is used. A computed −0.0 cannot arise from non-negative operands
under round to nearest, and 0.0 satisfies every inequality used.

### Comparison with section 2 (read after the above)

The two derivations agree in structure, in the invariant and in every constant. The author proves the same
auxiliary inequality fl(z) ≥ (1 − u)z for a once-rounded non-negative exact result z, carries the invariant
"computed value at a node of count e is at least (1 − u)^e times the exact subtree value", gives the same two
inductive steps — max(e₁, e₂) + 1 at a sum, e₁ + e₂ + 1 at a product — and closes with the same chain
(1 − u)^d ≥ 1 − du ≥ 1 − γ_d. The author also names the product step as the one the pre-2026-12-08 count got
wrong, which is the same diagnosis as my tightness paragraph and finding F-T3.

Three differences of detail, none affecting a bound:

1. **Monotonicity instead of pointwise non-negativity.** The author passes from the exact value at the moduli
   bounds to the exact value at the exact moduli by "E is non-decreasing in each argument". My induction instead
   uses non-negativity of E(v_i) and of the computed factors at each step (H3). The two routes are equivalent for
   this E: monotonicity of a polynomial with non-negative coefficients in non-negative arguments is exactly what
   non-negativity of the subtree values supplies. The author's phrasing makes the role of the moduli-bound
   arguments explicit, which mine folds into the leaf case; mine makes explicit where non-negativity is consumed.
2. **Underflow.** The author lists "no product underflowing" as a hypothesis and does not discuss sums; the
   author's sentence "every operation of the tree then has a finite result in the standard model" treats the sum
   case as covered. My F-T2 supplies the missing justification: a sum of two non-negative binary64 numbers landing
   in the subnormal range is computed exactly, so the standard model holds there with δ = 0 and no separate
   hypothesis on sums is needed. The author's statement is therefore correct but its sum case is asserted rather
   than argued. The author's hypothesis speaks of "no product underflowing" without saying whose factors; my
   remark F-T1 (computed, not exact, factors) stands as a wording remark against the author's text too.
3. **Slack.** The author does not remark that the invariant (1 − u)^d needs no hypothesis on du, as my F-T5 does;
   this is slack in the stated corollary, not an error.

The author's nan example (2¹⁰²³ · 2¹⁰²³) · 0 and the role of (H5) match my paragraph on infinite values
verbatim in substance. No step of the author's proof is one I reject, and no step of mine is absent there except
the two noted justifications (subnormal sums, computed-factor reading).

### Runs

Run of adversarial_tree_count.py at --scale 1, seed 20261208, exit status 0, wall time 34.4 s, after one
correction to the script's own code (hexadecimal float literals in the constructed cases). Counts: random trees
3000 checked, 509 observations, 0 violations; hard product trees 400 checked, 0 observations, 0 violations;
subnormal sums 600 checked, 0 observations, 0 violations; mixed extreme 800 checked, 218 observations, 0
violations; constructed 4 checked, 0 observations, 0 violations. Negative controls: C1 (per-path count at a
product) detected 300 of 300; C2 (count d₁ + d₂ − 1 at a product) detected 300 of 300. Final line
"violations: 0; expectations not met: 0". The observations are cases outside the hypotheses (products
underflowing or intermediates infinite), reported as observations and not as violations, as required. Both
controls being detected at every case confirms the script's decision procedure is sensitive to exactly the two
ways the exponent count can be lowered below d₁ + d₂ + 1.

### Findings

**F-T1 (hypothesis on underflow, wording).** none as a violation. Remark: (H4) must be read as "no exact product
of the two *computed* factors underflows". If it is read at the exact moduli, a tree whose computed factors drift
just below the exact ones could have a computed product that underflows while the exact one does not, and the
standard model would not apply at that node. The computed reading is the one the code's usage implies, and under
it the proof is complete. The author's text has the same wording gap. AGREES-WITH-REMARKS.

**F-T2 (sums in the subnormal range).** none. A sum of two non-negative binary64 numbers whose exact result is
subnormal is exact, so no η term is needed for additions; the corollary is right to charge underflow only to
products. Trees with subnormal sums are exercised by the script (600 cases, 0 violations). The author asserts the
sum case rather than arguing it; the justification above closes it.

**F-T3 (the earlier counterexample F-G1 under the corrected count).** none. With d(product) = d₁ + d₂ + 1 the tree
(a·b)·(c·e) has d = 1 + 1 + 1 = 3, and the earlier witness satisfies the corrected bound with (1 − γ₃). The author
names the same step as the pre-correction error, so the two resolutions coincide.

**F-T4 (balanced product trees of greater depth).** none found. For a complete product tree of n leaves there are
n − 1 internal nodes, all products, so d = n − 1; the invariant (1 − u)^{n−1} is approached by leaves each of
whose pairwise products rounds down by nearly u, and the script constructs such leaves by rejection in exact
rationals (400 hard product trees, 0 violations). No case below the bound was expected and none was found.

**F-T5 (edge of the hypothesis d u < 1/2).** none as a violation. At d u just below 1/2, γ_d is close to 1 and the
bound is weak; the invariant (1 − u)^d is far stronger there. Observation only: the corollary could state the
sharper (1 − u)^d, which needs no hypothesis on d u at all. The author's proof likewise passes through (1 − u)^d
and discards the slack. This is slack, not an error.

**F-T6 (new, from the comparison).** none as a violation. The author's step "since E is non-decreasing in each
argument" is the only place where the two derivations use different reasoning; for this E (a polynomial in the
arguments with coefficients 1 and non-negative arguments) monotonicity holds, so the step is sound. It would fail
if a tree ever carried a subtraction or a negative argument, which the hypotheses exclude.

### Verdict

**AGREES** — the corrected general sentence is established with the same constant (1 − γ_d) under the stated
hypotheses (finite non-negative arguments, no product underflow, no infinite intermediate, d u < 1/2), by the
invariant (1 − u)^d whose product step adds the counts; the author's proof reaches the same invariant and the
same constants by the same two inductive steps, with monotonicity of E in place of my pointwise non-negativity
and with the subnormal-sum case asserted rather than argued (closed by F-T2); the earlier finding F-G1 is
**RESOLVED**. UNVERIFIED (D-12).
