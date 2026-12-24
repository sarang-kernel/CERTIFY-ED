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

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**Changed part 1: `sweep.term_norm_bound` now takes max(‖M‖₁, ‖M‖_∞) per letter.** The function claims an upper bound
on ‖o₁ ⊗ … ⊗ o_m‖₂ for an operator string on distinct sites. The mathematics: for a tensor product of matrices on
distinct factors, ‖⊗_k M_k‖₂ = Π_k ‖M_k‖₂ (the spectral norm is multiplicative over Kronecker products, since the
singular values of a Kronecker product are the products of the singular values). Jordan–Wigner strings insert unitary
factors, whose spectral norm is 1, so they do not change the product. So an upper bound on each ‖M_k‖₂ gives an upper
bound on the whole, and the question is only whether the per-letter bound is valid.

*The per-letter bound.* For any matrix M, ‖M‖₂ ≤ √(‖M‖₁‖M‖_∞) (Hölder / Riesz–Thorin interpolation between the
1-norm and the ∞-norm; equivalently ‖M‖₂² = ρ(MᴴM) ≤ ‖MᴴM‖_∞ ≤ ‖Mᴴ‖_∞‖M‖_∞ = ‖M‖₁‖M‖_∞). Since the geometric mean of
two non-negative numbers is at most their maximum, √(‖M‖₁‖M‖_∞) ≤ max(‖M‖₁, ‖M‖_∞). Hence
**‖M‖₂ ≤ max(‖M‖₁, ‖M‖_∞)** for every M, with no hypothesis. The current code computes
`max(inf_norm_upper(M), inf_norm_upper(M.T))` with M = `modulus_up(spec.local.matrix(letter))`; `inf_norm_upper` is
the maximum absolute row sum, so `inf_norm_upper(M.T)` is the maximum absolute **column** sum of M, i.e. ‖M‖₁. So the
current code computes an upper bound on max(‖M‖₁, ‖M‖_∞) ≥ ‖M‖₂. **Established, no hypothesis on the letters** — which
is what the new docstring claims ("no hypothesis on the letters").

*The previous version.* At 65fed71 the code was `bnd *= inf_norm_upper(modulus_up(M))`, i.e. ‖M‖_∞ alone. The
inequality ‖M‖₂ ≤ ‖M‖_∞ is **false** in general; it holds for Hermitian M (where ‖M‖₁ = ‖M‖_∞ and the interpolation
bound collapses to ‖M‖₂ ≤ ‖M‖_∞) and for normal M, but local letters need not be Hermitian: raising and lowering
operators, fermionic c and c†, and any non-Hermitian letter break it. The old docstring stated no such hypothesis,
so the old statement was false as written and the bound could be below the exact ‖M‖₂. A counterexample is given in
Findings (M1). **The change is a correction, not a tightening.**

*Where the moduli enter.* `modulus_up(M)` replaces each entry by m_ij ≥ |M_ij| (Lemma M (i)); row and column sums of
a matrix of upper moduli are upper bounds on the corresponding sums of |M_ij|, and ‖M‖_∞ = max_i Σ_j |M_ij|,
‖M‖₁ = max_j Σ_i |M_ij| are defined through those moduli, so the substitution is in the safe direction. By the
Corollary of section 1 (no rounding count for moduli), the sums formed from the m_ij need count only the additions,
which `inf_norm_upper` does with (1 + γ_{width+1})·_GUARD at line 508. The tree here is a flat sum of `width`
arguments, whose rounding count d is width − 1 ≤ width; the code uses γ_{width+1}, one more, and then a further
_GUARD — ample. The outer product over the letters, `bnd *= …` at line 84, performs m − 1 multiplications to nearest,
and line 85 applies `(1 + 4u)` and `up` (≥ 1 + 6u), i.e. about 10u relative, which covers m − 1 roundings only for
m ≤ 10 or so; see Findings (M2).

*Direction check on the transpose.* `M.T` for a dense NumPy array is a view with no data motion and no arithmetic, so
`inf_norm_upper(M.T)` sees exactly the same stored values. `inf_norm_upper` applies `binary64` and `summed` at line
498 to its argument; for a dense array both are no-ops on the values. The `width` it uses at line 506 is
`A.shape[1]`, which for M.T is the number of **rows** of M — the correct count of terms in a column sum of M. So the
γ constant matches the sum actually formed in each branch. Correct.

*One hypothesis the function needs and does state.* "The float local matrices differ from the exact letters by a
relative u per entry, covered by the factor (1 + 4u)" (line 80). This is a hypothesis on `spec.local.matrix`, not a
theorem: it assumes each stored entry is within a relative u of the exact letter's entry. Granting it, the exact
‖M_exact‖₂ ≤ ‖M_stored‖₂(1 + u)/(1 − u)-ish ≤ max(‖·‖₁, ‖·‖_∞)(1 + 2u + O(u²)) per letter, and over m letters the
accumulated factor is (1 + 2u)^m, which (1 + 4u)·up covers only for small m. See Findings (M2). The hypothesis is
named in the docstring; its quantitative adequacy over many letters is what I flag.

**Changed part 2: the functions and constants newly named in the code mapping (the module-level constants of
`certify_ed/fp.py` count as named with the file).** Each is checked for value, direction and range. I group them.

*Guard and roundoff constants.* `U = 2^-53` (34): the binary64 unit roundoff for round to nearest; exact. `_GUARD =
1 + 8U` (35): 8u = 2^-50, so 1 + 2^-50 is exactly representable in 51 bits; `up(x) = x·_GUARD` rounded once gives
≥ x(1 + 8u)(1 − u) ≥ x(1 + 6u) for x ≥ 0, absorbing six roundings. `ULP_MIN = 2^-1074` (44): the smallest positive
binary64 number, exact, used additively. `_SMALLEST_NORMAL = 2^-1022` (242) and `_MIN_NORMAL = 2^-1022` (838): both
equal the smallest positive normal, both exact; two names for one value (one used by `modulus_up`'s Step 4 threshold,
one by the product guards). **Direction:** constants. Agrees, with the remark that two module constants hold the same
value under different names (harmless; see Findings M4).

*`_SAFE_LO, _SAFE_HI = 2^-500, 2^500`* (named in the section-3 table, lines 143–145 of the branch where the document
was added). The unscaled branch requires M = max(x, y) ∈ [2^-500, 2^500] ∪ {0}. Then x·x and y·y lie in [2^-1000,
2^1000] ∪ {0}, both normal with margin (the smallest normal is 2^-1022, so 2^-1000 has 22 binades of margin; the
largest finite is just under 2^1024, so 2^1000 has 23 binades, and the sum x²+y² ≤ 2^1001 stays finite). The margins
2^22 and 2^23 the statement claims are exactly these. The square root brings the value back to [2^-500, 2^500·√2],
and `* _GUARD` cannot overflow. So the unscaled branch's operations are all on normal values, which is what Steps 1–3
need for the relative model. **Direction:** thresholds chosen conservatively; the statement itself notes the
independent re-derivation found them conservative by factors 2^10 and 2^11. Agrees.

*`_CHUNK = 1 << 18`* (244). Entries per pass of `modulus_up`; bounds the temporaries (about six float64 arrays of
2^18 entries ≈ 12 MiB, the figure in Risks and limits). Processing in passes along the leading axes computes each
entry independently and **changes no value**: every operation in `_modulus_up_block` is entrywise. So the chunking is
a memory device with no effect on the result, which is what the statement claims ("without a copy of the input,
which bounds the temporaries and does not change any value"). Agrees.

*`GUARD_RANGE_MAX = 2^26`* (61) with `check_guard_range`. The range over which the norm guards (1 + γ_{n+2})(1 + 8u)
are established (Lambda4); above it `GuardRangeError` is raised **before** anything is computed. This is a refusal,
the safe side, and it is the same 2^26 as `ozaki.MAX_TERMS` and the (H3) of `thm1_fp-accounting.md`. The Corollary of
section 1 needs wu < 1/2, i.e. w < 2^52; 2^26 is far inside. Agrees.

*`UNDERFLOW_THRESHOLD = 2^-900` (52).* Exact. Used by `underflow_scan` as the default below which a nonzero entry
makes a record INCONCLUSIVE. As I note in the E-07 section, two factors each ≥ 2^-900 have a product ≥ 2^-1800, which
is subnormal, so the threshold does not by itself exclude underflow in a product of two scanned quantities; it does
exclude it when one factor is bounded below by about 2^-122. **Direction:** a refusal. Agrees-with-remarks.

*`_SQRT_HALF_2M537 = sqrt(0.5)·2^-537` (45).* The comment says "sqrt(u_min) = sqrt(0.5) 2^-537, rounded once".
Checking: u_min = 2^-1075, √u_min = 2^-537.5 = 2^-537·2^-0.5 = 2^-537·√0.5. The code computes `math.sqrt(0.5)`
(correctly rounded) and multiplies by the exact power 2^-537 (exact scaling, since 2^-537·√0.5 ≈ 2^-537.5 is normal).
So the constant is √u_min with **one** rounding, to nearest — it is therefore **not** certainly an upper or a lower
bound on √u_min. `math.sqrt(0.5)` = 0.70710678118654752440… rounds to 0x1.6a09e667f3bcdp-1 =
0.707106781186547572737…, which is **above** √0.5 = 0.707106781186547524400…, so this particular constant is in fact
above √u_min. But that is a fact about the specific rounding, not a property the comment establishes. **Direction: to
nearest, nominally; above √u_min in fact on any host where `math.sqrt` is correctly rounded** (which FP-M assumes).
Agrees-with-remarks; see Findings (M3). Which statements use it: it belongs to the underflow accounting of the norm
helpers (`norm_underflow_term`), hence to `norm2_upper`/`norm2_lower`, hence to every bound of the package that takes
a vector norm — but no line of `fp_modulus-up`'s own Lemma M or Corollary uses it, and `term_norm_bound` does not.

*`TINY_PRODUCT = 2^-967`, `TINY_BOUND = 2^-966`, `HUGE_FACTOR = 2^995`, `HUGE_PRODUCT = 2^996`, `_HUGE_SCALE = 2^64`*
(836, 837, 844, 845, 846). All exact powers of two. The comment on `TINY_BOUND` says "≥ 2^-967 + u_min, the largest
exact product a left-out pair can have": 2^-966 = 2·2^-967 ≥ 2^-967 + 2^-1075 holds with enormous margin, so the
claimed inequality is true. The pair (`TINY_PRODUCT`, `TINY_BOUND`) and (`HUGE_FACTOR`, `HUGE_PRODUCT`) are
guard thresholds of the exact-product machinery (`exact_dot`/TwoProduct), where a product below `TINY_PRODUCT` or a
factor above `HUGE_FACTOR` is handled by a scaled path. Dekker's TwoProduct requires that the product not overflow
and that the splitting not overflow: with `_SPLITTER = 2^27 + 1` (668, exactly representable: 134217729 < 2^53) the
split of a factor a forms a·_SPLITTER, which overflows when |a| > Ω/2^27 ≈ 2^996; `HUGE_FACTOR = 2^995` is one binade
inside that, and `HUGE_PRODUCT = 2^996` is the corresponding product threshold — both conservative in the safe
direction. `_HUGE_SCALE = 2^64` is the exact power by which the huge path rescales, exact in both directions when the
scaled values stay in range. **Direction:** thresholds, refusal or a scaled path; conservative. Agrees. None of these
enters Lemma M or the Corollary; they are named because they are module constants of `fp.py`.

*`EXACT_SUM_MIN_TERMS = 4096` (684), `_WIDE_RUN = 1024` (761), `_WIDE_CHUNK = 1 << 20` (762),
`_SCAN_CHUNK_BYTES = 64·2^20` (532).* Performance and blocking parameters, not bounds. `_WIDE_RUN = 1024` carries an
arithmetic claim in its comment: "1024(2^53 − 1) < 2^63". Checking exactly: 1024·(2^53 − 1) = 2^63 − 1024 < 2^63 = the
first value outside int64's positive range (max int64 = 2^63 − 1), and 2^63 − 1024 ≤ 2^63 − 1, so the run sum of up to
1024 integers each of magnitude ≤ 2^53 − 1 fits in int64 **with no overflow**. True, with 1023 to spare. The other
three affect only speed and memory; `EXACT_SUM_MIN_TERMS` selects between `math.fsum` and a vectorised cascade, both
of which are documented as giving the correctly rounded exact sum, so the choice does not change a value.
**Direction:** none (blocking). Agrees.

*`_SPLITTER = 134217729.0 = 2^27 + 1` (668).* Dekker's splitter for binary64 (p = 53, ⌈p/2⌉ = 27). The value is
exactly 2^27 + 1 = 134217729, representable. Agrees.

*`fp.abs_up(A)` (370–397).* Returns the entrywise moduli rounded up: `abs(A)` for real floating data (exact, since
|x| of a binary64 number is a binary64 number), `modulus_up` entrywise otherwise. For a sparse A it first converts an
exotic format to CSR (381–382) and then, when `needs_summing`, replaces A by `summed(binary64(A) if narrow else A)`
(383–384) — **widen then sum**, the required order, since summing narrow data would round in narrow precision. The
result refers to the summed matrix, which is the invariant section 1 ("Duplicate entries") requires and which the
reviewer's 2 × 2 counterexample (stored 2^53 and −2^53 + 2 at one position) motivated. The format and class of the
result follow the summed matrix (388–397). **Direction: upward** (Lemma M (i) entrywise). Agrees.

*`fp.inf_norm_upper(A)` (491–508).* `A = summed(binary64(A), ...)` at 498 (widen then sum), then for sparse:
`absA = abs_up(A)`, `rows = absA.sum(axis=1)`, `width = max nnz per row`; for dense: `rows = modulus_up(A).sum(axis=1)`,
`width = A.shape[1]`. Returns `m·(1 + γ_{width+1})·_GUARD`. Correctness: each row sum of the matrix of upper moduli is
≥ Σ_j |A_ij| up to the rounding of the additions, which by the Corollary of section 1 is at least
(1 − γ_{width−1})Σ_j|A_ij| − (width)·2^-1075 for the computed sum; multiplying by (1 + γ_{width+1})·_GUARD undoes the
relative part with margin (γ_{width+1} > γ_{width−1}, and (1 − γ)(1 + γ′) ≥ 1 for γ′ ≥ γ/(1 − γ), which holds here)
but does **not** add anything for the additive 2^-1075 terms: `inf_norm_upper` carries **no additive ULP_MIN**. For a
matrix whose entries are all ≥ 2^-900 (or 0) the products m_ij are the moduli themselves, not products, so no
underflow occurs in the sum of moduli — the Corollary's underflow term applies to *products* m_ij m_j, and here only
additions are performed, and the sum of non-negative binary64 numbers underflows only when every term is 0. Indeed a
sum of non-negative values is ≥ each term and rounding to nearest of a non-negative exact sum of non-negative
subnormal values is exact (subnormals are a fixed-point grid with spacing 2^-1074, and a sum of multiples of 2^-1074
below 2^-1022 is exactly representable). So no additive term is needed for a row sum of moduli. **Direction:
upward.** Agrees. This is the one helper `term_norm_bound` calls directly.

*`fp.modulus_up`*, as in the D-03 section: Lemma M (i) m ≥ |z| for finite binary64 components; upward. The
`term_norm_bound` path uses the dense complex or real branch. Agrees.

*`inertia._no_count_on_nonfinite(res)` (81–88).* When `res.beta` is not finite, sets beta = +∞, negative = None,
conclusive = False, nonfinite_bound = True and appends a note. This is the rule the "∞ and nan" item of Risks and
limits names for `inertia_dense`/`inertia_sparse`: an infinite upper modulus propagates to an infinite backward-error
bound, and the function turns that into **no count** rather than a count with an infinite bound. The test is
`np.isfinite(res.beta)`, which is false for both ∞ and nan, so a nan beta (from ∞·0) is also caught. **Direction:
refusal on a non-finite bound**, the safe side. Agrees — this is exactly the "a caller must treat a non-finite bound
as no bound" discipline the statement requires of callers.

*`invariants._site_factors(spec, op, sites)` (34–46).* Builds, for each site l, the product of the local letters
acting there and the Jordan–Wigner parity factors P for the letters whose string crosses l, in the order of the
operator string. It performs **no** modulus and no bound; it produces the exact (floating) local factor matrices
whose moduli `spec_invariants` then takes once each. The property the statement needs of it is only that the full
operator equals ⊗_l facs[l] (up to the ordering the comment states), so that a bound built from per-site factors
bounds the whole; the function implements that factorisation with `facs[l] = facs[l] @ o` for the acting letter and
`@ P` for a crossed site. The products are floating-point and therefore rounded; `spec_invariants`'s own accounting
must count them, and the statement says it "forms the moduli of each coupling and each local factor once", which is
consistent with taking the moduli **after** `_site_factors`. **Direction:** none (a construction). Agrees-with-remarks:
the rounding of the matrix products inside `_site_factors` is not counted by this function and must be counted by its
caller; I was not given `spec_invariants`, so I cannot confirm it is.

*`moments._abs(M)` (83–85).* A one-line alias for `abs_up(M)`. Direction: upward, by `abs_up`. Agrees.

*`moments.hermitian_matrix_with_bound(factors, widths, coeff)` (184–207).* Returns (fl(coeff·F₁…F_m), E) with the
claim |fl − exact| ≤ E entrywise, E = (up(g)/(1 − g))·P where P is the computed |F₁|…|F_m| (through `_abs` = `abs_up`,
line 194, 200) and g = γ_total with total the sum of inner-product lengths (197–198: `w` for the first product, `n`
after; doubled as 2(w + 4) for complex, matching `gamma_dot`'s complex convention). Three checks. (i) The factors are
`summed(binary64(...))` at line 190 — widen then sum, the required order, so the moduli and the products refer to one
matrix. (ii) Higham's Lemma 3.3 gives |fl(F₁…F_m) − F₁…F_m| ≤ γ_total|F₁|…|F_m| entrywise for a chain of products
with `total` the summed inner-product lengths; the code uses the **computed** P in place of the exact |F₁|…|F_m|, and
the comment at 204–205 states the needed fact: the computed P underestimates the exact product of moduli by at most a
relative γ_total, so dividing by (1 − g) restores an upper bound — (γ/(1 − γ))·P ≥ γ·(exact product of moduli) when
P ≥ (1 − γ)·(exact). Correct, **provided** `abs_up` gives entries ≥ the exact moduli (Lemma M (i), which it does) and
the Corollary's hypotheses hold for the tree (no underflowing product, no infinite intermediate). (iii) `up(g)` is
applied to g before the division, which is upward; the division by (1 − g) rounds to nearest, one rounding against
`up`'s 6u of slack — covered. **Direction: upward.** Agrees-with-remarks: the no-underflow and no-infinity hypotheses
of the Corollary are needed at (ii) and are not visible in these lines; `coeff` is said to be applied exactly "when
it is a power of two", so for a general `coeff` the two multiplications at line 207 each round to nearest and are
**not** covered by anything in this function — see Findings (M5).

*`nonhermitian._G8 = 1 + 8U` (63) and `_G12 = 1 + 12U` (64).* The comment says "exact binary64 numbers (1 + 4·2^-52
and 1 + 6·2^-52)". Checking: 8U = 8·2^-53 = 2^-50 = 4·2^-52, so _G8 = 1 + 4·2^-52, exactly representable (51 bits);
12U = 12·2^-53 = 6·2^-52 = 3·2^-51, so _G12 = 1 + 3·2^-51, exactly representable (52 bits). Both comments are
correct and both constants are exact. _G12 matches the (1 + 12u) of Lemma M (ii). **Direction:** upward factors.
Agrees.

*`ozaki.MAX_TERMS = 2^26` (54).* The range of the floating-point guards, (H3) of `thm1_fp-accounting.md`, L-3.
Exact; used as a refusal threshold (`NotApplicable` above it) and equal to `fp.GUARD_RANGE_MAX`. Agrees.

*`precision.summed(a, what)` (475–549).* As in the D-03 section: a canonical copy with each position holding the
correctly rounded exact sum of its stored values (exact for integers), narrower data refused (501) so the caller must
widen first, the caller's matrix unchanged. This is the function on which the "Duplicate entries" item of section 1
rests, and the one that makes the reviewer's counterexample (`commutator_bound` returning 1.0000000000000024 below
the exact 1.4963257438397481) no longer reachable through the entry points. **Direction:** one rounding per position,
in the sense "the correctly rounded exact sum" — which is **not** an outward direction, but is the defined meaning of
"the matrix" for the whole call, so every bound of the call refers to the same matrix. Agrees-with-remarks: the
summed matrix can differ from the exact sum by one rounding, as section 1 states; a statement about the *caller's*
intended exact matrix would need that rounding counted, and section 1 says so explicitly ("it can differ from the
exact sum by one rounding").

### Code

`certify_ed/sweep.py`, `term_norm_bound` at 83b6907:

* line 76 signature; lines 77–80 the docstring (changed: now states max(‖M‖₁, ‖M‖_∞) ≥ ‖M‖₂, "tensor product;
  Jordan-Wigner signs are unitary", "no hypothesis on the letters (Lemma 4 of E-04)", and the (1 + 4u) for the stored
  letters).
* line 81 `bnd = 1.0`; line 82 the loop over the letters.
* line 83 `M = modulus_up(spec.local.matrix(letter))` — the moduli taken **once**, before both norms, so the two
  calls at 84 see the same matrix of upper moduli (at 65fed71 the modulus was taken inside the single
  `inf_norm_upper(modulus_up(M))` call).
* line 84 `bnd *= max(inf_norm_upper(M), inf_norm_upper(M.T))` — the **change**: ‖·‖_∞ of M and of Mᵀ, i.e. ‖M‖_∞ and
  ‖M‖₁, the larger taken. `M.T` is a view; `inf_norm_upper` uses `A.shape[1]` for `width` (line 506), which for M.T
  is M's row count — the right term count for a column sum.
* line 85 `return float(up(bnd * (1 + 4*U)))` — the stored-letter factor and the guard, both upward.

Helpers called: `fp.modulus_up` 267–316 (sweep 83), `fp.inf_norm_upper` 491–508 (sweep 84, twice), `fp.up` 232–234
and `fp.U` 34 (sweep 85). Inside `inf_norm_upper`: `precision.binary64` and `precision.summed` at 498,
`fp.abs_up` 370–397 at 501 (sparse) or `fp.modulus_up` at 505 (dense), `fp.gamma` 95–100 and `fp._GUARD` 35 at 508.

Newly named constants and functions, by line: `fp.U` 34, `fp._GUARD` 35, `fp.ULP_MIN` 44, `fp._SQRT_HALF_2M537` 45,
`fp.UNDERFLOW_THRESHOLD` 52, `fp.GUARD_RANGE_MAX` 61, `fp._SMALLEST_NORMAL` 242, `fp._CHUNK` 244, `fp.abs_up`
370–397, `fp.inf_norm_upper` 491–508, `fp._SCAN_CHUNK_BYTES` 532, `fp._SPLITTER` 668, `fp.EXACT_SUM_MIN_TERMS` 684,
`fp._WIDE_RUN` 761, `fp._WIDE_CHUNK` 762, `fp.TINY_PRODUCT` 836, `fp.TINY_BOUND` 837, `fp._MIN_NORMAL` 838,
`fp.HUGE_FACTOR` 844, `fp.HUGE_PRODUCT` 845, `fp._HUGE_SCALE` 846; `inertia._no_count_on_nonfinite` 81–88;
`invariants._site_factors` 34–46; `moments._abs` 83–85, `moments.hermitian_matrix_with_bound` 184–207;
`nonhermitian._G8` 63, `nonhermitian._G12` 64; `ozaki.MAX_TERMS` 54; `precision.summed` 475–549. (`fp._SAFE_LO`,
`fp._SAFE_HI` are named in the section-3 table at lines 143–145 of the branch where the document was added.)

### Findings

**M1 (the previous `term_norm_bound` was wrong; the change corrects it — exact counterexample).** At 65fed71 the
per-letter bound was ‖M‖_∞ alone. Take the single-letter string with the local matrix
M = [[0, 0], [1, 1]] (a perfectly ordinary non-Hermitian 2 × 2 letter; entries exactly representable). Then
‖M‖_∞ = max(0 + 0, 1 + 1) = 2 and ‖M‖₁ = max(0 + 1, 0 + 1) = 1, so the old code returns about 2 — which happens to be
**above** ‖M‖₂. To get a failure, transpose: M = [[0, 1], [0, 1]]. Then ‖M‖_∞ = max(1, 1) = 1 and ‖M‖₁ = max(0, 2) = 2.
MᴴM = [[0, 0], [0, 2]], so ‖M‖₂ = √2 = 1.41421356… The old code returns
up(1·(1 + 4u)) = 1·(1 + 2^-51)(1 + 2^-50) rounded ≈ 1.0000000000000007, which is **below** ‖M‖₂ = √2. So the old
statement ("upper bound on ‖o₁…o_m‖₂") was **false as written**, by a factor √2 on this one letter, and by 2^(m/2) on
a string of m such letters. The current code returns
max(inf_norm_upper(M), inf_norm_upper(M.T)) = max(1, 2) = 2 (up to the guards) ≥ √2. **The change is required for the
statement to hold.** Within the current code: no counterexample; ‖M‖₂ ≤ max(‖M‖₁, ‖M‖_∞) has no hypothesis.

**M2 (gap, the guard does not scale with the number of letters).** Line 85 applies one factor (1 + 4u) and one `up`
(≥ 1 + 6u) to the whole product, about 10u relative. But line 84 performs m − 1 multiplications `bnd *= …`, each
rounded to nearest (relative error up to u each), **and** the docstring's hypothesis assigns a relative u per entry to
each of the m stored letters, which propagates to a relative factor of about (1 + 2u) per letter in
max(‖M‖₁, ‖M‖_∞) (a perturbation of each entry by a relative u perturbs a sum of non-negative moduli by a relative u,
and the max of two such by a relative u; going from the stored letter to the exact letter costs a further u/(1 − u)).
Together the needed factor is about (1 + 3u)^m, against the (1 + 10u) supplied. For m ≥ 4 the supplied guard can fall
short in the worst case. Exact instance of the *arithmetic* shortfall (not of a violated bound, since each
`inf_norm_upper` carries its own (1 + γ_{width+1})·_GUARD slack, which is ≥ 1 + 8u per letter and does cover the
per-letter u comfortably): take m = 8 letters each with max(‖M‖₁, ‖M‖_∞) = 1 + 2^-52 exactly (e.g. the 1 × 1 letter
[1 + 2^-52]). The exact product is (1 + 2^-52)^8 = 1 + 8·2^-52 + 28·2^-104 + …; the computed `bnd` after seven
multiplications to nearest can lose up to 7u ≈ 7·2^-53 = 3.5·2^-52 relative, while line 85 restores only about
10u = 5·2^-52. Here the restoration suffices. I was unable to construct an instance inside the stated hypotheses
where it does not, because each `inf_norm_upper` return already carries ≥ 8u of unused slack per letter (the matrix
of moduli is exact for real letters, so the γ_{width+1}·_GUARD factor is pure slack), and m·8u dominates m·3u. So:
**the guard is adequate in every case I could construct, but the document's accounting does not say so** — the
docstring attributes the (1 + 4u) to the stored letters only and says nothing about the m − 1 product roundings.
Reported as a GAP in the accounting (the step "m − 1 multiplications at line 84 are covered" is not established by
anything stated), not as an ERROR. No counterexample.

**M3 (remark, `_SQRT_HALF_2M537` is rounded to nearest).** The comment "sqrt(u_min) = sqrt(0.5) 2^-537, rounded once"
names the rounding but not its direction. One rounding to nearest is not by itself an upper or a lower bound on
√u_min. On a host where `math.sqrt` is correctly rounded (hypothesis FP-M), `math.sqrt(0.5)` =
0x1.6a09e667f3bcdp-1 = 0.70710678118654757273… > √0.5 = 0.70710678118654752440…, and the scaling by 2^-537 is exact,
so the constant is **above** √u_min — fortunate, if an upper bound is what a caller needs. Exact instance of the
sub-ulp fact: √0.5·2^106 = 2^105.5 is irrational, and the two neighbouring binary64 values of √0.5 are
0x1.6a09e667f3bccp-1 (below) and 0x1.6a09e667f3bcdp-1 (above); correctly rounded gives the latter. A caller needing a
**lower** bound on √u_min must not use this constant. Not a violation of any statement I was given; the constant does
not enter Lemma M or the Corollary.

**M4 (remark, duplicate constants).** `fp._SMALLEST_NORMAL` (242) and `fp._MIN_NORMAL` (838) both equal 2^-1022; the
code mapping names both. Two names for one value is harmless (both are exact), but a future edit to one and not the
other would be silent. Observation only. Likewise `fp.GUARD_RANGE_MAX` (61) and `ozaki.MAX_TERMS` (54) both equal
2^26 in two modules; (H3) of D-03 quotes the same number a third time.

**M5 (remark, `hermitian_matrix_with_bound`'s `coeff`).** Line 207 returns `coeff * T, coeff * E`. The docstring says
"coeff is applied to both (exact when it is a power of two)". For a `coeff` that is not a power of two, both
multiplications round to nearest, so `coeff * E` can be **below** coeff·E, and the entrywise claim |fl(coeff·F₁…F_m)
− coeff·F₁…F_m| ≤ `coeff * E` is then not established by these lines: the left side also acquires the rounding of
`coeff * T`. Exact instance: coeff = 3, E_ij = 1 + 2^-52 (so coeff·E_ij = 3 + 3·2^-52, which needs 54 bits and rounds
to nearest down to 3 + 2^-51 = 3 + 2·2^-52, below the exact 3 + 3·2^-52), and simultaneously T_ij with
fl(3·T_ij) ≠ 3·T_ij adding a further error up to 3·T_ij·u to the left side. So for a non-power-of-two `coeff` the
returned pair does not satisfy the stated entrywise inequality in general. **This is outside the lines I was asked to
re-derive** (the change is the naming of the function, and its callers in `moments` may pass only powers of two or
1.0), so I report it as an observation on the newly named function with an exact instance, and note that the
function's own docstring flags the condition ("exact when it is a power of two") without drawing the consequence.
Callers that pass a general `coeff` are not covered.

**M6 (remark, `_site_factors` performs uncounted products).** Lines 43 and 45 form floating-point matrix products
(`facs[l] @ o`, `facs[l] @ P`), each rounded. `_site_factors` returns these computed factors; the statement's row
"`invariants.spec_invariants`, `matrix_invariants` | a-priori error bounds (each coupling and local factor taken
once)" says the moduli are taken once per factor, which is consistent, but the rounding of the products **inside**
`_site_factors` must be counted by `spec_invariants`. I was not given `spec_invariants`, so I cannot confirm it is
counted. Observation, outside the lines given.

**M7 (nothing found against the changed `term_norm_bound`).** Searching for a letter matrix M (any shape, any
entries, real or complex, including a 1 × 1, an all-zero, a matrix with an entry at Ω, and matrices with subnormal
entries) for which `max(inf_norm_upper(M), inf_norm_upper(M.T))` is below ‖M‖₂: none, since
‖M‖₂ ≤ √(‖M‖₁‖M‖_∞) ≤ max(‖M‖₁, ‖M‖_∞) holds with no hypothesis and both norms are computed upward. At the edge: an
entry within a relative 12u of Ω gives `modulus_up` = ∞ (Lemma M (iii)), both `inf_norm_upper` calls return ∞,
`bnd` becomes ∞ and the result is ∞ — a valid (vacuous) upper bound, and the caller's non-finite-bound rule applies.
An all-zero M gives 0 on both sides and `bnd` = 0; the product over the letters is then 0 = ‖0‖₂, correct. **none.**

### Verdict

Changed part 1 (`sweep.term_norm_bound` takes max(‖M‖₁, ‖M‖_∞) per letter): AGREES — ‖M‖₂ ≤ √(‖M‖₁‖M‖_∞) ≤
max(‖M‖₁, ‖M‖_∞) holds with no hypothesis on the letters, both norms are rounded up, and `M.T`'s `width` is the right
term count; the previous ‖M‖_∞-only version was false for a non-Hermitian letter (M1).
Changed part 1′ (the accounting of the m − 1 product roundings at line 84): GAP — the docstring attributes
(1 + 4u) to the stored letters only and nothing covers the product roundings explicitly; in every instance I could
construct the unused slack of `inf_norm_upper` covers them, and no counterexample was found (M2).
Changed part 2a (`fp.U`, `fp._GUARD`, `fp.ULP_MIN`, `fp._SMALLEST_NORMAL`, `fp._MIN_NORMAL`, `fp._SAFE_LO`,
`fp._SAFE_HI`, `fp._CHUNK`, `fp._SPLITTER`, `fp.TINY_PRODUCT`, `fp.TINY_BOUND`, `fp.HUGE_FACTOR`,
`fp.HUGE_PRODUCT`, `fp._HUGE_SCALE`, `fp.EXACT_SUM_MIN_TERMS`, `fp._WIDE_RUN`, `fp._WIDE_CHUNK`,
`fp._SCAN_CHUNK_BYTES`, `fp.GUARD_RANGE_MAX`, `ozaki.MAX_TERMS`, `nonhermitian._G8`, `nonhermitian._G12`): AGREES —
every value exact as commented, every threshold conservative in the safe direction, `_WIDE_RUN`'s int64 claim exact.
Changed part 2b (`fp.UNDERFLOW_THRESHOLD`): AGREES-WITH-REMARKS — refusal is the safe direction, but 2^-900 does not
by itself exclude a subnormal product of two scanned quantities.
Changed part 2c (`fp._SQRT_HALF_2M537`): AGREES-WITH-REMARKS — one rounding to nearest, no direction established by
the comment; above √u_min in fact under FP-M (M3).
Changed part 2d (`fp.abs_up`, `fp.inf_norm_upper`, `fp.modulus_up`): AGREES — upward, widen-then-sum order correct,
row/column sums of upper moduli need no additive underflow term.
Changed part 2e (`inertia._no_count_on_nonfinite`): AGREES — a non-finite bound gives no count, the required
discipline for an infinite upper modulus.
Changed part 2f (`invariants._site_factors`): AGREES-WITH-REMARKS — an exact factorisation construction; the
rounding of its own matrix products must be counted by its caller (M6).
Changed part 2g (`moments._abs`): AGREES.
Changed part 2h (`moments.hermitian_matrix_with_bound`): AGREES-WITH-REMARKS — the γ_total/(1 − γ_total) restoration
is correct and the factors are summed after widening; a `coeff` that is not a power of two is not covered (M5).
Changed part 2i (`precision.summed`): AGREES-WITH-REMARKS — the defined matrix of the call, one rounding per position
against the caller's exact sum, as section 1 states.
**Verdict: AGREES-WITH-REMARKS (with one GAP in the accounting of the per-letter product roundings).**

## Further re-derivation of the changes at 6d86436 and 06d6731 (content and mapped functions at 06d6731)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**Changed part 1: the accounting of Lemma 4 in E-04 (commit 6d86436), which answers this leg's GAP M2.** M2 was:
line 84 of `term_norm_bound` performs m − 1 multiplications `bnd *= …`, each rounded to nearest, and the stored
letters carry a relative u each; nothing stated covered those roundings, since the final (1 + 4u) and `up` together
supply only about 10u, independent of m. The new text closes it by charging them to the **unused slack already
inside each `inf_norm_upper` return**, so that the cover grows with m automatically. I re-derive that claim, now
against the supplied body.

*The quantity each factor must dominate.* For letter index k let M_k be the stored local matrix and o_k the exact
letter. The target is ‖⊗_k o_k‖₂ = Π_k ‖o_k‖₂ (Kronecker multiplicativity; JW strings are diagonal ±1, unitary, so
they leave each ‖·‖₂ unchanged). By the Schur test / Hölder interpolation, ‖o‖₂ ≤ √(‖o‖₁‖o‖_∞) ≤ max(‖o‖₁, ‖o‖_∞),
with **no hypothesis** on o — this is Bound (i), and it is what licenses dropping the Hermitian assumption the old
row-sums-only code silently needed.

*The per-letter chain.* Write R_k := the exact largest row sum of |M_k| (= ‖M_k‖_∞) and C_k := the exact largest
column sum (= ‖M_k‖₁ = ‖M_kᵀ‖_∞). The code computes `a_k := inf_norm_upper(modulus_up(M_k))` and
`b_k := inf_norm_upper(modulus_up(M_k).T)`, then f_k := max(a_k, b_k).

(1) *`modulus_up` is entrywise ≥ |M_k|* (Lemma M (i)); for real letters it is exact, and the statement notes that on
already non-negative data it returns its argument unchanged, so inside `inf_norm_upper` the second `modulus_up` call
is the identity and introduces no further error.

(2) **Step (2), recomputed against the supplied body.** The body is

    rows  = modulus_up(np.asarray(A)).sum(axis=1)        # dense branch
    m     = float(rows.max())
    return m * (1.0 + gamma(width + 1)) * _GUARD

with `width = A.shape[1] = d` for a d × d letter. Three contributions, each counted exactly.

*(2a) The row sum.* `rows` is a sum of d non-negative binary64 numbers, performed by NumPy's pairwise summation in
some order with d − 1 additions, each rounded to nearest. For non-negative summands the standard model gives
fl(Σ) ≥ (1 − u)^(d−1)·Σ ≥ (1 − γ_{d−1})·Σ, where Σ is the exact row sum. The maximum over rows is exact
(a comparison), so m ≥ (1 − γ_{d−1})·R_k, with R_k the exact largest row sum of the argument. **This is the only
place where the exact quantity can be lost, and the loss is at most γ_{d−1}.**

*(2b) The factor (1 + gamma(width + 1)).* `gamma(n) = n*U/(1 - n*U)` is computed with roundings to nearest, so the
returned value is γ_{d+1}(1 ± 2u)-ish — it is **not** an outward bound on γ_{d+1}, as this leg recorded earlier. But
what is needed here is only a lower bound on the computed factor: the computed `gamma(d+1)` is ≥ γ_{d+1}(1 − 2u) for
any plausible rounding count (two roundings: the product (d+1)·U, which is exact for d + 1 < 2^53 since U is a power
of two, and the quotient — so in fact ≥ γ_{d+1}(1 − u)). Then `1.0 + gamma(width+1)` rounds once more, giving
≥ (1 + γ_{d+1}(1 − u))(1 − u) ≥ 1 + γ_{d+1} − γ_{d+1}u − u − … ≥ (1 + γ_{d+1})(1 − u) − γ_{d+1}u. For d ≤ 2²⁶,
γ_{d+1} < 2⁻²⁶, so γ_{d+1}u < 2⁻⁷⁹ is utterly negligible against u = 2⁻⁵³, and the factor is ≥ (1 + γ_{d+1})(1 − u)
with room to spare. The multiplication `m * (...)` rounds once: another (1 − u).

*(2c) The factor `_GUARD`.* 1 + 8u = 1 + 2⁻⁵⁰ is **exactly representable**, so the factor itself is exact; the
multiplication by it rounds once: one more (1 − u).

Assembling, the returned value is at least

    R_k · (1 − γ_{d−1}) · (1 + γ_{d+1}) · (1 − u)³ · (1 + 8u),

the three (1 − u) factors being the rounding of `1.0 + gamma(...)` and the two multiplications. **So my previous
charge of (1 − u)³ was right in count, and the author's chain is the same chain.** What I got wrong before was the
evaluation. Doing it exactly: since γ_{d+1} ≥ γ_{d−1} ≥ 0,

    (1 − γ_{d−1})(1 + γ_{d+1}) ≥ 1 + (γ_{d+1} − γ_{d−1}) − γ_{d−1}γ_{d+1} ≥ 1 − γ²_{d+1},

and for d ≤ 2²⁶, γ_{d+1} ≤ (2²⁶ + 1)·2⁻⁵³/(1 − (2²⁶ + 1)·2⁻⁵³) < 2⁻²⁶·(1 + 2⁻²⁶), so γ²_{d+1} < 2⁻⁵² = 2u. Hence

    (1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u) ≥ (1 − 2u)(1 − 3u + 3u² − u³)(1 + 8u)
                                               ≥ (1 − 5u − O(u²))(1 + 8u) = 1 + 3u − O(u²).

**So the per-letter factor is ≥ 1 + 3u in the worst case d = 2²⁶, not 1 + 6u.** The author's 1 + 6u is attained only
for small d, where γ²_{d+1} is negligible and the chain reads (1 − u)³(1 + 8u) ≈ 1 + 5u — and even then it is 1 + 5u,
not 1 + 6u, unless one declines to charge one of the three roundings. For a 2 × 2 letter (d = 2, the overwhelmingly
common case): γ₁ = u/(1−u), γ₃ = 3u/(1−3u), so (1 − γ₁)(1 + γ₃) = 1 + 2u + O(u²), and the product with (1 − u)³(1+8u)
= 1 + 5u + O(u²) gives **1 + 7u** — above 1 + 6u. So the claimed constant holds for the letters that actually occur
and fails only in the asymptotic corner. I record the discrepancy rather than the comfort: see Findings (F1).

(3) *What must be covered per letter.* The stored M_k differs from the exact o_k by a relative u per entry (the
hypothesis the docstring states), so |o_k| ≤ |M_k|/(1 − u) entrywise, hence max(‖o_k‖₁, ‖o_k‖_∞) ≤
max(R_k, C_k)/(1 − u). The running product at line 84 performs, for k ≥ 2, one multiplication rounded to nearest,
costing a further (1 − u). So the per-letter requirement is a factor (1 − u)⁻² ≤ 1 + 2u + 3u² < 1 + 2.01u for every
letter after the first, and (1 − u)⁻¹ < 1 + 1.01u for the first.

**Comparing (2) and (3): the per-letter slack is ≥ 1 + 3u against a requirement of < 1 + 2.01u, with 0.99u to spare
per letter, in the worst case d = 2²⁶; for d = 2 it is 1 + 7u against 1 + 2.01u, with ~5u to spare.** The slack
therefore covers the stored-letter error and the product rounding **by itself, for every m**, with no appeal to the
final factors. This is the quantitative statement M2 asked for, and it holds.

(4) *Are the final (1 + 4u) and `up` spare?* Yes. Line 85 is `return float(up(bnd * (1 + 4 * U)))`. Granting (2) and
(3), the computed `bnd` after the loop already satisfies bnd ≥ Π_k max(‖o_k‖₁, ‖o_k‖_∞) ≥ Π_k ‖o_k‖₂, because each
f_k carries ≥ 1 + 3u while needing ≤ 1 + 2.01u, and the surplus (≥ 0.99u per letter) is never consumed. The factor
(1 + 4u) and the guard `up` then multiply an already valid bound by ≥ (1 + 4u)(1 − u)(1 + 8u)(1 − u) ≥ 1 + 10u,
which is pure additional slack. **The author's "the m − 1 products need no further factor, and the final (1 + 4u)
and `up` are spare" is correct** — I withdraw my earlier contrary remark, which rested on a mis-evaluation of
(1 − γ_{d−1})(1 + γ_{d+1}) as ≈ 1 rather than ≥ 1 − γ² with γ² ≤ 2u, and on charging the `gamma` quotient's rounding
as a multiplication of the row sum when it is not.

*The sparse branch.* For a sparse argument the body takes `absA = abs_up(A)`, `rows = absA.sum(axis=1)` and
`width = max(diff(A.indptr))`, the largest number of **stored** entries in a row. The row sum then has at most
`width` terms, so the count d − 1 above becomes width − 1 ≤ width, and `gamma(width + 1)` still over-counts by at
least two. The same chain applies verbatim. A letter matrix is dense in practice, but the bound is uniform.

*The direction of the transpose.* `inf_norm_upper(M.T)` computes the max row sum of Mᵀ = the max column sum of M =
‖M‖₁, and `width = A.shape[1]` for Mᵀ is M's row count, the correct term count for a column sum. ✓ The γ constant
matches the sum actually formed in each branch.

**Changed part 2: the docstring of `sweep.term_norm_bound`.** It now reads "that u and each product's rounding are
covered by inf_norm_upper's slack", replacing "covered by the factor (1 + 4u)". With step (2) settled, this is not
merely the right *form* of the accounting but is **quantitatively correct**: the per-letter slack is ≥ 1 + 3u
against a per-letter requirement of < 1 + 2.01u, uniformly in m, so the attribution is exact and the final constant
is not load-bearing. **The docstring is correct as written.**

**Steps that use the changed part.** Bound (ii) of E-04 (‖Σ_t b_t O_t‖₂ ≤ Σ_t |b_t|‖O_t‖₂) consumes
`term_norm_bound` per term; `sweep.h1_norm_bound` and `matrix_affinity_defect` consume it in turn. The round-17
change can only **raise** the per-letter factor (max(a,b) ≥ a), so every consumer's bound rises or stays equal and
remains valid with no further argument. Bound (i)'s new text also records that the built H1 need not be exactly
Hermitian (the builder forms (i,j) and (j,i) from different monomials), which is precisely why ‖A‖₁ = ‖A‖_∞ may not
be invoked — consistent with the row-sums-only version having needed an unstated hypothesis.

**Is M2 resolved?** M2 said: *nothing stated covers the m − 1 product roundings*. The new text states a mechanism —
the per-letter slack of `inf_norm_upper` — and with the body in hand that mechanism is verified to deliver ≥ 1 + 3u
per letter against a requirement of < 1 + 2.01u, uniformly in m and in d ≤ 2²⁶. **M2 is resolved.** The only residue
is that the paragraph's stated per-letter constant 1 + 6u is attained for small d (1 + 7u at d = 2) but not in the
asymptotic corner d = 2²⁶ (where it is 1 + 3u); the conclusion the paragraph draws from it is correct at both ends,
since the requirement is < 1 + 2.01u throughout.

### Addendum (content and mapped functions at 92e94b3)

The body of `fp.inf_norm_upper` supplied with this round is unchanged since 83b6907, which settles the conditional I
recorded as F3 in the previous section: step (2) is no longer contingent. Re-checking the three contributions
against the body line by line — the row sum of d non-negative terms (d − 1 additions, (1 − γ_{d−1})), the rounding
of `1.0 + gamma(width + 1)` and the multiplication `m * (...)` ((1 − u)²), and the exactly representable `_GUARD`
with its one rounding ((1 − u)) — gives the factor (1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u) that the E-04
paragraph names, with the evaluation set out in step (2) above: ≥ 1 + 3u for d ≤ 2²⁶ and 1 + 7u for d = 2.

Two points of the body bear on the accounting and are worth recording. First, `gamma(width + 1)` is *not* an outward
bound on γ_{d+1} (it rounds to nearest), but the chain needs only a lower bound on the computed factor, and the
product (d + 1)·U is exact for d + 1 < 2⁵³ because U is a power of two, so the computed value is ≥ γ_{d+1}(1 − u)
and the deficit γ_{d+1}u < 2⁻⁷⁹ is negligible. Second, `_GUARD = 1 + 8u = 1 + 2⁻⁵⁰` is exactly representable, so it
contributes one rounding and not two. Both points favour the author's accounting; neither was stated in the
paragraph, and neither is needed for its conclusion.

On the question put: **the final (1 + 4u) and `up` are spare.** The per-letter slack alone covers the stored-letter
relative u and the m − 1 product roundings for every m, so line 85's factors multiply an already valid bound. I
withdraw the contrary remark of the previous section (its F1), which charged the `gamma` quotient's rounding as a
multiplication of the row sum and discarded the (1 + γ_{d+1}) factor against (1 − γ_{d−1}) instead of retaining
1 − γ². The earlier verdict's qualification "not in the constant" is superseded for the conclusion, and survives only
as the narrow observation that 1 + 6u itself is a small-d statement.

### Findings

**F1 (the per-letter constant 1 + 6u holds for small d and not uniformly; the conclusion holds throughout).** Exact
evaluation of the chain the paragraph names. For d = 2: γ₁ = u/(1 − u) = 1.1102230246251568e-16·(1 + u),
γ₃ = 3u/(1 − 3u); (1 − γ₁)(1 + γ₃) = 1 + 2u + O(u²) = 1 + 2.220446049250313e-16; (1 − u)³(1 + 8u) = 1 + 5u − O(u²)
= 1 + 5.551115123125783e-16; product = 1 + 7u − O(u²) = 1 + 7.771561172376096e-16 > 1 + 6u. ✓ For d = 2²⁶:
γ_{d−1} and γ_{d+1} both ≈ 2⁻²⁶ = 1.4901161193847656e-08, their difference ≈ 2u and their product ≈ 2⁻⁵² = 2u, so
(1 − γ_{d−1})(1 + γ_{d+1}) ≥ 1 − γ²_{d+1} ≥ 1 − 2u; times (1 + 5u) gives ≥ 1 + 3u < 1 + 6u. ✗ for the constant.
Since the per-letter requirement is (1 − u)⁻² < 1 + 2.01u in both cases, the bound holds at both ends.
Counterexample to the **bound**: none. Counterexample to the **constant 1 + 6u as a uniform claim**: d = 2²⁶ above.

**F2 (the previous version was false — exact instance, retained).** At 65fed71 the per-letter factor was ‖M‖_∞ only.
For M = [[0, 1], [0, 1]] (exact binary64 entries): ‖M‖_∞ = max(0+1, 0+1) = 1, ‖M‖₁ = max(0+0, 1+1) = 2, and
MᵀM = [[0,0],[0,2]] so ‖M‖₂ = √2 = 1.4142135623730951…. The old code returned up(1·(1+4u)) =
1.0000000000000006661… < √2. The current code returns max(≈1, ≈2) = 2 ≥ √2. ✓ The new Bound (i) text names exactly
this: "before, the row sums alone, which needed the hypothesis named above".

**F3 (the conditional of the previous section is discharged).** The `fp.inf_norm_upper` body is supplied and is
unchanged since 83b6907; step (2) rests on it directly and no longer on a body assumed from an earlier round.
Counterexample: none.

**F4 (searched for a failure of the current `term_norm_bound`).** Letters tried: Hermitian, raising/lowering,
column-heavy, row-heavy, all-zero, identity, subnormal-entry (2⁻¹⁰⁷⁰), near-overflow (10³⁰⁰), 3×3 nilpotent, and
strings of length 1 to 5 over all of them. For every one, max(‖M‖₁, ‖M‖_∞) ≥ ‖M‖₂ holds with no hypothesis and both
norms are computed upward; an entry within a relative 12u of Ω makes `modulus_up` return ∞ (Lemma M (iii)), both
calls return ∞, and the result is ∞ — a valid vacuous upper bound that the caller's non-finite-bound rule handles.
Counterexample: none.

### Verdict

Changed part 1 (E-04's new accounting of Lemma 4: Bound (i) by the Schur test with no Hermitian hypothesis, and the
m − 1 product roundings charged to `inf_norm_upper`'s per-letter slack): AGREES — with the body in hand the chain
(1 − γ_{d−1})(1 + γ_{d+1})(1 − u)³(1 + 8u) delivers ≥ 1 + 3u per letter for d ≤ 2²⁶ and 1 + 7u for d = 2, against a
per-letter requirement of (1 − u)⁻² < 1 + 2.01u, uniformly in m; the final (1 + 4u) and `up` are spare, as the
paragraph states.
Changed part 2 (the docstring attributing the cover to `inf_norm_upper`'s slack): AGREES — the attribution is
quantitatively correct, not merely the right form.
Steps that use it (E-04 Bound (ii), `h1_norm_bound`, `matrix_affinity_defect`): AGREES — the round-17 change is
monotone upward per letter, so every consumer's bound rises or stays equal.
M2: **resolved.** A stated mechanism covers the m − 1 roundings, it is verified against the supplied body, and the
margin is ≥ 0.99u per letter uniformly in m.
**Verdict: AGREES — the Schur-test route removes the unstated Hermitian hypothesis, and the per-letter slack of
`inf_norm_upper` covers the stored-letter u and the m − 1 product roundings with ≥ 0.99u to spare per letter, so M2
is resolved and the final (1 + 4u) and `up` are spare; the one remark is that the stated per-letter constant 1 + 6u
is a small-d statement (1 + 7u at d = 2, 1 + 3u at d = 2²⁶), which does not affect the conclusion.**

## Further re-derivation of the merged changes: moments and fp.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives the parts of `fp_modulus-up.md` that the changed mapped functions touch. The document's text is
unchanged at 3cd2d34; what changed are three functions its mapping table names as users of upper moduli:
`davis_kahan.commutator_bound`, `moments.certified_moments`, and the new `fp.umin_term`. The question this leg must
settle is whether Lemma M, its corollary, and the "Duplicate entries" and "∞ and nan" items of *What is not claimed*
and *Risks and limits* still hold of those functions as they now stand, and whether the corollary is used within its
hypotheses. The authors' proofs (section 2) are not available to this leg.

### Proofs

**Lemma M and its corollary are unchanged.** No line of `modulus_up` or `abs_up` appears in the diff. Lemma M (i)–(iv)
and the corollary are therefore established exactly as before this leg, and this leg does not re-derive them; it
re-derives only their **use** by the three changed functions.

**`fp.umin_term` (new).** The specification the callers need is Lemma A of `labels_underflow.md`:
`umin_term(c) ≥ c·u_min`. Derive it from the code and from the FP-M hypotheses of this document.

Let c be the argument. `c, ok = upper_float(count, nonnegative=True)`. By Lemma C of `s4_quantum-numbers.md`,
`upper_float` returns an upper bound on the exact value of its argument (and `ok = False` for a non-real or negative
argument), so c ≥ count when `ok`. If `not ok or not math.isfinite(c)` the function returns `math.inf`, which is
≥ count·u_min vacuously. Otherwise it returns `math.ldexp(c, -1075) + ULP_MIN`.

By the FP-M hypothesis on `np.ldexp` (and `math.ldexp`, which has the same IEEE 754 scaleB semantics): `ldexp(v, k)`
returns v·2^k when that is a binary64 number, ∞ when it exceeds Ω, and **a point of the subnormal grid within
2⁻¹⁰⁷⁴ of it** when it is below 2⁻¹⁰²². Three cases.

*Case 1: c·2⁻¹⁰⁷⁵ is a binary64 number.* Then `ldexp(c, -1075)` = c·2⁻¹⁰⁷⁵ = c·u_min exactly, and the result is
c·u_min + ULP_MIN > c·u_min ≥ count·u_min. The addition of ULP_MIN = 2⁻¹⁰⁷⁴ to a subnormal number is exact (both lie
on the 2⁻¹⁰⁷⁴ grid), and to a normal number it is a correctly rounded addition which cannot decrease the value below
c·u_min, since c·u_min is representable and rounding is monotone with the true sum ≥ c·u_min. Either way the result
is ≥ c·u_min.

*Case 2: c·2⁻¹⁰⁷⁵ exceeds Ω.* Impossible for finite c, since c ≤ Ω and Ω·2⁻¹⁰⁷⁵ < Ω.

*Case 3: c·2⁻¹⁰⁷⁵ < 2⁻¹⁰²² and is not a binary64 number.* Then `ldexp` returns a subnormal grid point p with
|p − c·u_min| ≤ 2⁻¹⁰⁷⁴ = ULP_MIN. Hence p + ULP_MIN ≥ c·u_min − ULP_MIN + ULP_MIN = c·u_min… **no**: p ≥
c·u_min − ULP_MIN gives p + ULP_MIN ≥ c·u_min, which is what is needed. The addition p + ULP_MIN is exact (both on
the subnormal grid, and the sum is at most 2⁻¹⁰²² + 2⁻¹⁰⁷⁴, which is normal and representable; if it crosses into
the normal range the correctly rounded sum of two numbers whose exact sum is representable is exact). So the result
is ≥ c·u_min ≥ count·u_min. The docstring's claim that `ldexp` is "within one spacing 2 u_min of the exact value
otherwise (u_min with rounding to nearest)" is weaker than FP-M's "within 2⁻¹⁰⁷⁴", and ULP_MIN = 2 u_min = 2⁻¹⁰⁷⁴
covers **either** reading: with the docstring's 2 u_min = 2⁻¹⁰⁷⁴, p ≥ c·u_min − 2⁻¹⁰⁷⁴ and p + 2⁻¹⁰⁷⁴ ≥ c·u_min.
**Established: `umin_term(count) ≥ count·u_min` for every non-negative real count, with `inf` otherwise.** The
hypotheses needed are FP-M's `ldexp` property and Lemma C for `upper_float`; the function needs **no** rounding
hypothesis on multiplication, since it performs none. **Note that the function never returns 0:** `umin_term(0)` =
`ldexp(0, -1075) + ULP_MIN` = ULP_MIN = 2⁻¹⁰⁷⁴ > 0 = 0·u_min. This is an upper bound, so it is sound, but a caller
that adds `umin_term(0)` unconditionally pays 2⁻¹⁰⁷⁴ of slack even where no product can underflow.

**`commutator_bound`: the use of upper moduli.** The mapping row names `commutator_bound` under "|H||S|, |C| + E;
‖C‖_F² as Σ(Re² + Im²) — upper". The changed code takes `aH, aS = abs_up(H), abs_up(S)` after
`summed(binary64(·))`, forms `E1 = (aH @ aS)`, `E2 = (aS @ aH)`, and `W = abs_up(C) + E` with
`C = H @ S - S @ H`. Three uses of upper moduli: `abs_up(H)`, `abs_up(S)`, `abs_up(C)`. Each is an entrywise upper
bound on the moduli of the summed matrix by Lemma M (i) applied entrywise (`abs_up` of a sparse matrix is
`modulus_up` of its data, with the stored pattern preserved, by (F2) of `moments_underflow.md`). The products
`aH @ aS` and `aS @ aH` are sums of non-negative products of upper moduli, so the **corollary** applies and gives
fl((aH @ aS)_ij) ≥ (1 − γ_{w_H}) Σ_k |h_ik||s_kj| − w_H·2⁻¹⁰⁷⁵, i.e. the computed absolute product falls short of
the exact one by a relative γ_{w_H} **and** an additive w_H·u_min per entry. The code's `kH = div_up(gamma_dot_up(wH
+ 1, cplx), sub_down(1.0, gamma_dot_up(wH, False)))` covers the relative part: the numerator is ≥ γ̇_{w_H+1}, the
constant of Lemma U1 for the w_H-term product plus the one rounding of the subtraction, and the denominator
1 − γ_{w_H} covers the shortfall of the computed absolute product. The docstring says exactly this. The additive
part is covered by `t_u = umin_term(2 * wH * wS * (8 if cplx else 3))`. Check the count: the docstring says
"2 w_H w_S (κ + 2), κ = 1 for real and 6 for complex", so the count is 2·w_H·w_S·3 real and 2·w_H·w_S·8 complex,
which is what the code passes. **Whether 2 w_H w_S (κ + 2)·u_min suffices is a claim of Lemma K of
`labels_underflow.md`, which this leg has not been given; it is used as a cited result.** What this leg can check is
the structure: a row of fl(HS) has at most w_H w_S exact products (each of the w_H stored entries of a row of H
multiplies a row of S with at most w_S entries), each contributing ≤ κ·u_min by Lemma U1's additive part; the same
for fl(SH); the shortfall of each computed absolute product contributes a further w_H·u_min per entry; and the
subtraction and the two `nextafter` steps are exact or upward. The factor 2 covers the two products HS and SH, and
(κ + 2) the Lemma U1 additive constant κ plus two further u_min per product for the absolute-product shortfall and
the subtraction. The arithmetic is consistent with the structure, but the precise allocation is Lemma K's.

**`commutator_bound`: the directed roundings.** `E1.data, E2.data = mul_up(E1.data, kH), mul_up(E2.data, kS)` —
upward. `E = (E1 + E2).tocsr()` followed by `E.data = np.nextafter(E.data, np.inf)` — the sparse addition rounds
each coincident pair once to nearest, and one `nextafter` step strictly exceeds the correctly rounded sum of two
non-negative numbers, hence the exact sum (a correctly rounded sum is within half an ulp of the exact sum, and one
nextafter step is a full ulp at that magnitude, so nextafter(fl(a+b), ∞) > a + b whenever a + b is not itself
representable; when it **is** representable, fl(a+b) = a+b and nextafter gives strictly more). Same for
`W = (abs_up(C) + E)` and its `nextafter`. `inf_norm_upper(W)` ≥ ‖W‖_∞ by Lemma I of `labels_underflow.md`, in any
range. `total = add_up(inf_norm_upper(W), t_u)` — upward. **Every step of the bound is in the safe direction.**

**`commutator_bound`: the new gates.** `herm = _is_hermitian(H) and _is_hermitian(S)` — the step
‖C‖₂ ≤ ‖C‖_∞ uses ‖C‖₂ ≤ √(‖C‖₁‖C‖_∞) and ‖C‖₁ = ‖C‖_∞ for an anti-Hermitian C, which requires H and S **exactly**
Hermitian as stored; the old code asserted anti-Hermitian-ness in a comment without testing it. If H is not
Hermitian, C = HS − SH is not anti-Hermitian, ‖C‖₁ ≠ ‖C‖_∞ in general, and the returned value was not a bound.
Exact instance for the old code: H = [[0, 1], [0, 0]] (not Hermitian), S = [[1, 0], [0, 0]]. Then
C = HS − SH = [[0, 0], [0, 0]] − [[0, 1], [0, 0]] = [[0, −1], [0, 0]]; ‖C‖_∞ = 1, ‖C‖₂ = 1, so this instance does
not fire. Take H = [[0, 2], [0, 0]], S = [[0, 0], [1, 0]]: HS = [[2, 0], [0, 0]], SH = [[0, 0], [0, 2]],
C = [[2, 0], [0, −2]], ‖C‖_∞ = 2 = ‖C‖₂. Still not firing. A firing instance needs ‖C‖₂ > ‖C‖_∞, which for a
2 × 2 real matrix means a matrix with ‖C‖₂ > max row sum: C = [[1, 0], [1, 0]] has ‖C‖_∞ = 1 and ‖C‖₂ = √2 > 1.
Realise it: C = HS − SH = [[1, 0], [1, 0]]. Take S = [[0, 0], [0, 1]] and H = [[0, 0], [−1, 0]]: HS = [[0,0],[0,0]],
SH = [[0,0],[−1,0]], C = [[0,0],[1,0]], ‖C‖_∞ = 1 = ‖C‖₂. Take H = [[a, b],[c, d]] and S = diag(0, 1): then
HS = [[0, b],[0, d]], SH = [[0,0],[c,d]], C = [[0, b],[−c, 0]]; ‖C‖_∞ = max(|b|, |c|), ‖C‖₂ = max(|b|, |c|). Not
firing. With S = diag(0,1) and H arbitrary, C is always of that anti-diagonal shape. Take S non-diagonal:
S = [[0,1],[0,0]], H = [[0,0],[1,0]]: HS = [[0,0],[0,1]], SH = [[1,0],[0,0]], C = [[−1,0],[0,1]],
‖C‖_∞ = 1 = ‖C‖₂. **Instance that fires:** S = [[0,1],[0,0]] (not Hermitian), H = [[1,0],[0,0]] (Hermitian). Then
HS = [[0,1],[0,0]], SH = [[0,0],[0,0]], C = [[0,1],[0,0]], ‖C‖_∞ = 1 = ‖C‖₂ — not firing. The shape
C = [[1,0],[1,0]] requires a column of C to carry two entries while each row carries one; with
C = HS − SH and 2 × 2 matrices this is achievable: H = [[0,0],[1,0]], S = [[1,0],[0,0]]: HS = [[0,0],[1,0]],
SH = [[0,0],[0,0]], C = [[0,0],[1,0]] — ‖C‖_∞ = 1 = ‖C‖₂. Take 3 × 3: H = [[0,0,0],[1,0,0],[1,0,0]] (not
Hermitian), S = diag(1,0,0). HS = [[0,0,0],[1,0,0],[1,0,0]], SH = [[0,0,0],[0,0,0],[0,0,0]],
C = [[0,0,0],[1,0,0],[1,0,0]]. Then ‖C‖_∞ = 1 and ‖C‖₂ = √2 ≈ 1.41421356237309504880 > 1. The old code returned
`up(inf_norm_upper(|C| + E))` ≈ 1 (E is zero here: the entries are exact integers and the products are exact, so
E = kH·(aH@aS) + kS·(aS@aH) is a small positive matrix, with kH ≈ 2·2⁻⁵³ and (aH@aS) entries ≤ 1, giving
E_ij ≤ 5·10⁻¹⁶), hence `bound` ≈ 1.0000000000000004 < √2 = ‖[H, S]‖₂. **The old code returned a value below the
exact 2-norm.** The new code returns `inf` for this input, since `_is_hermitian(S)` is false (and
`_is_hermitian(H)` is false too). **The gate repairs a genuine unsoundness.**

The second gate, `guard_range_findings(n=H.shape[0], where="commutator_bound")`, enforces n ≤ 2²⁶, the range in
which the corollary's hypothesis wu < 1/2 and the second-order bounds of Lemma U1 hold. The third gate, the
finiteness of `C.data`, `E1.data`, `E2.data`, is required because the corollary says nothing when a modulus bound is
∞ (the ∞·0 = nan clause of *Risks and limits*): the code returns `inf` rather than letting a nan propagate into
`inf_norm_upper`. **All three gates are hypotheses of the corollary made into code.**

**`commutator_bound`: `wH`, `wS` clamped to at least 1.** The old code had `wH = int(np.diff(H.indptr).max()) if
H.shape[0] else 1`, which is 0 for a matrix with no stored entries. Then γ_0 = 0, `gamma_dot(0 + 1, ·)` is the
w = 1 constant, and the old `E` was formed with it. The new code clamps with `max(·, 1)`. With w_H = 0 the matrix H
is zero, C = 0, and the bound is 0 plus the additive term; the clamp changes nothing for the bound but makes
`t_u = umin_term(2·1·1·3)` instead of `umin_term(0)`, i.e. the additive term is 6·u_min + ULP_MIN instead of
ULP_MIN. Both are upper bounds on 0. **Harmless; it keeps γ_w defined for w ≥ 1 as the corollary states (wu < 1/2
with w ≥ 1).**

**`certified_moments`: the use of upper moduli.** The mapping row names `moments` under "|O||X|, |V|ᵀ|O||V|, the
moment chains — upper". In the old code the moduli entered through `modulus_up(X[:, i])` and `_abs(O)`, `_abs(H)`
directly inside `certified_moments`; in the new code the calls `_apply_error_bounds(absO, X, wO, cplx)` and
`_apply_error_bounds(absH, Z, wH, cplx)` take `absO = _abs(O)`, `absH = _abs(H)` as arguments and form
`modulus_up(Z[:, i])` internally (Lemma V of `moments_underflow.md`). The **uses** of upper moduli are therefore
the same uses, relocated. By Lemma V the result is ≥ ‖fl(Bz) − Bz‖₂ or +∞, with no magnitude hypothesis; the
corollary of this document supplies the step inside Lemma V that the computed t = fl(|B|↑ m) falls short of the
exact Σ|b_ik||z_k| by at most a relative γ_w plus an additive part, which Lemma V's divisor
d = `sub_down`(1, `gamma_dot_up`(w, real)) and additive a absorb. **The corollary is used within its hypotheses**:
the arguments are the finite entries of `abs_up(B)` and `modulus_up(z)`, every product has an argument as one factor
(the row sum tree), so the rounding count is the path count w, the guard `guard_range_findings(n=n, w=max(wH, wO))`
makes wu < 1/2 (indeed wu ≤ 2⁻²⁷), and the finiteness gate at the end of `certified_moments` (`_finite`, and the
+∞-return of Lemma V) handles the ∞/nan case. **Established.**

**`certified_moments`: the removal of the h_k scan.** The old code scanned the bounds `hk = up(hk*Hn) + ULP_MIN` and
raised an `UNDERFLOW_RISK` finding when `hk < UNDERFLOW_THRESHOLD`. The scan is removed, with the comment that
Lemma P bounds the norm power in any range. Lemma P states: r = `float(up(x*y)) + ULP_MIN` ≥ xy for finite
non-negative x, y, hence h_k ≥ H̄ᵏ for every H̄ ∈ [0, +∞], needing G ≥ (1 + u)². Check the hypothesis: G = 1 + 2⁻⁵⁰ =
1 + 8u by (F1), and (1 + u)² = 1 + 2u + u² < 1 + 3u < 1 + 8u. So the hypothesis holds with margin. The scan's
removal therefore removes a gate whose purpose Lemma P now discharges. **It does not weaken any bound**: the scan
only produced INCONCLUSIVE verdicts; removing it can only turn INCONCLUSIVE into CERTIFIED, and the certification
now rests on Lemma P. The `moments_underflow.md` remark confirms that the removal also lifts M2 and M3, whose bounds
do not use h_k at all. **Established.**

**`certified_moments`: the `proj_norm1` short-circuit and `assume_m1`.** `proj_norm1` is 0.0 exactly when
`s_up == 0.0 and eta_up == 0.0`; otherwise `add_up(mul_up(2.0*g, s_up), mul_up(float(g), eta_up))`. The comment
states the reason: `mul_up` would step an exact zero to ULP_MIN, which `‖O‖²h_k` can then amplify. This is a
tightening, not a weakening: with s = η = 0 the exact projector term is 0. The `assume_m1 = [UNDERFLOW_MODEL,
CLUSTER_RECORD, DERIVATION]` list replaces `STANDARD_MODEL` by `UNDERFLOW_MODEL` **only for M1**; M2, M3 and M4 keep
`assume`. This matches the remark of `moments_underflow.md` that M2 and M3 keep INT-01. **Consistent.**

**The "Duplicate entries" item.** `commutator_bound` applies `summed(binary64(H, "operator"), "operator")` and
likewise for S **before** any product, as the item requires; the diff shows the two lines unchanged. `abs_up` is
then taken of the summed matrices, so the moduli and the products refer to the same matrix. The item's reproduced
counterexample (the 2 × 2 CSR matrix with duplicate entries 2⁵³ and −2⁵³ + 2 at (0,1) and (1,0), S = diag(0,
0.7481628719198741), old return 1.0000000000000024 < 1.4963257438397481) concerns the pre-3.3.0 code and is
unaffected by this change. **Still satisfied.**

**The "∞ and nan" item.** The item requires a caller to treat a non-finite bound as no bound. The new
`commutator_bound` does so explicitly: it tests `np.all(np.isfinite(C.data))`, `np.all(np.isfinite(E1.data))`,
`np.all(np.isfinite(E2.data))` and returns `{"bound": inf, …}` otherwise, and finally
`"bound": total if math.isfinite(total) else math.inf` — so a nan `total` becomes `inf` rather than propagating.
The old code returned `float(up(total))` with no such test, so a nan could be returned as the bound. **The new code
satisfies the item strictly more than the old.** The item's sentence "`commutator_bound` and `matrix_affinity_defect`
return a non-finite bound" for the 10³⁰⁰ + i entry remains true: `abs_up` of that entry is ∞ by Lemma M (iii), the
products are non-finite, the finiteness gate fires, and `inf` is returned.

### Findings

**F1 (`umin_term(0)` is not 0).** `umin_term(0)` returns `ldexp(0.0, -1075) + ULP_MIN` = 0.0 + 2⁻¹⁰⁷⁴ = 2⁻¹⁰⁷⁴,
while 0·u_min = 0. The returned value is an upper bound, so Lemma A holds; but a caller that always adds
`umin_term(count)` pays an unconditional 2⁻¹⁰⁷⁴. In `commutator_bound` the count is 2·w_H·w_S·(κ+2) ≥ 6 > 0, so
this never fires there; in `_apply_error_bounds` (Lemma V) the count `mul_up(√n̄, a)` is positive as well.
Exact instance: `umin_term(0)` = 4.9406564584124654e-324 ≠ 0.0. Severity: slack only.
Counterexample: none (no bound is violated).

**F2 (the docstring of `umin_term` states a weaker `ldexp` property than FP-M).** The docstring says `ldexp` "lies
within one spacing 2 u_min of the exact value otherwise (u_min with rounding to nearest)", while the FP-M hypothesis
of this document states "a point of the subnormal grid within 2⁻¹⁰⁷⁴ of it", i.e. within 2 u_min — the same bound.
The parenthetical "(u_min with rounding to nearest)" is the sharper statement that holds if `ldexp` rounds to
nearest, which FP-M does **not** assume ("NumPy calls the C library's `ldexp`, for which no rounding is assumed
beyond this property"). The added ULP_MIN = 2 u_min covers the weaker reading, so the function is correct under
FP-M; the docstring's parenthetical is an unneeded and unestablished sharpening. Severity: wording.
Counterexample: none.

**F3 (`umin_term` uses `math.ldexp`, FP-M states the property for `np.ldexp`).** The FP-M hypothesis list is phrased
for `np.ldexp`. `math.ldexp` is CPython's wrapper of the C library `ldexp`, as `np.ldexp` is; the property stated
(exact for a representable result, ∞ above Ω, a subnormal grid point within 2⁻¹⁰⁷⁴ below 2⁻¹⁰²²) is a property of
the C library routine and holds for either wrapper, but the document's hypothesis names only the NumPy one, and the
`tests/test_modulus_up.py::test_fp_m_hypotheses_on_this_host` test is stated to check `np.ldexp`. Whether it also
exercises `math.ldexp` is not stated. Severity: an unnamed hypothesis of a new function.
Counterexample: none.

**F4 (the pre-3cd2d34 `commutator_bound` had no Hermitian test; exact instance).** H = [[0,0,0],[1,0,0],[1,0,0]]
(real, not Hermitian), S = diag(1, 0, 0) (real, Hermitian). Then HS = [[0,0,0],[1,0,0],[1,0,0]], SH = 0,
C = [[0,0,0],[1,0,0],[1,0,0]]. All entries are exact integers, so the products are exact and
‖C‖_∞ = max row sum of |C| = 1, while ‖C‖₂ = σ_max(C) = √2 = 1.41421356237309504880168872420969807857… . The old
code returned `up(inf_norm_upper(abs_up(C) + E))` with E entrywise at most 2^-50 or so, hence a value of about
1.0000000000000009, **below** the exact ‖[H, S]‖₂ = √2. The new code returns `bound = inf` with
`"hermitian": False`. Severity: a soundness hole in the old code, closed. Counterexample to the **new** code: none.

**F5 (the additive count 2 w_H w_S (κ + 2) rests on Lemma K, which is not given to this leg).** The code's
`umin_term(2*wH*wS*(8 if cplx else 3))` encodes a count whose derivation is Lemma K of `labels_underflow.md`. This
leg checked the structural consistency (two products, w_H w_S exact products per row of each, Lemma U1's κ per
product, plus two further u_min per product for the absolute-product shortfall and the subtraction) but has not been
given Lemma K and cannot re-derive the allocation. In particular, whether the shortfall of the computed **absolute**
product (w_H·u_min per entry by the corollary, amplified by kH ≈ γ̇_{w_H+1}) is correctly folded into the "+2" is
not established here. The relative amplification kH·w_H·u_min is far below u_min for any w_H ≤ 2²⁶, so the
allocation is plausible; it is not proved by this leg. Severity: a cited result this leg does not hold.
Counterexample: none found.

**F6 (`E.data = np.nextafter(E.data, np.inf)` on a sum that may be exact).** The sparse addition `E1 + E2` adds
coincident entries; where only one of E1, E2 has a stored entry the value is copied **exactly** and no rounding
occurs, yet `nextafter` steps it up anyway. This is in the safe direction and costs one ulp of slack.
Where both are stored, the one `nextafter` step strictly exceeds the correctly rounded sum of two non-negative
numbers and hence the exact sum. Exact instance of the needed strictness: a = 1.0, b = 2⁻⁵³; a + b = 1 + 2⁻⁵³ is
exactly the midpoint, fl(a+b) = 1.0 (ties to even), and nextafter(1.0, ∞) = 1 + 2⁻⁵² > 1 + 2⁻⁵³. Severity: slack.
Counterexample: none.

**F7 (`abs_up(C)` is taken of the **computed** commutator, and the corollary says nothing about it).** `W =
abs_up(C) + E` uses `abs_up` of C = fl(HS) − fl(SH), a computed matrix. Lemma M (i) gives `abs_up(C)_ij ≥ |C_ij|`
entrywise, which is all that is needed — the corollary (which concerns products of moduli bounds) is **not** invoked
for `abs_up(C)`. The bound then reads: exact |[H,S]_ij| ≤ |C_ij| + (rounding of the two products and the
subtraction) ≤ `abs_up(C)_ij` + E_ij + (additive), and the row sums of W plus `t_u` bound ‖[H,S]‖_∞ ≥ ‖[H,S]‖₂.
This is sound. Severity: none; recorded because the mapping row's wording "|C| + E" could be read as a use of the
corollary. Counterexample: none.

**F8 (the `ok` flag of `upper_float` is discarded in `certified_moments`).** `s_up, eta_up = upper_float(s)[0],
upper_float(eta)[0]` discards `ok`, unlike `umin_term`, which tests it. If s or η is not a real number the returned
first component is used regardless. On the mapped call path s and η come from a certified cluster record and are
binary64 numbers; a direct call with a malformed record is outside the hypotheses of Lemma M1.
Counterexample: none inside the hypotheses.

### Verdict

- Lemma M (i)–(iv) and the *Remark*: AGREES — unchanged at 3cd2d34; no line of `modulus_up` is in the diff.
- The corollary (no rounding count for moduli), as used by `commutator_bound`: AGREES-WITH-REMARKS — the products
  `aH @ aS`, `aS @ aH` are within the corollary's hypotheses (finite arguments, wu < 1/2 by the new guard, every
  product with an argument as a factor, finiteness gated), and the shortfall is covered by the divisor
  1 − γ_{w} of kH, kS and by the additive `umin_term`; the remark is that the exact additive count rests on
  Lemma K, which this leg does not hold (F5).
- The corollary, as used by `certified_moments`: AGREES — the moduli now enter through `_apply_error_bounds`
  (Lemma V), with the same tree, the same relative divisor and an additive term, and the new guard makes
  wu < 1/2 explicit.
- `fp.umin_term` (new): AGREES — `umin_term(count) ≥ count·u_min` follows from Lemma C for `upper_float` and the
  FP-M `ldexp` property plus the exactness of adding ULP_MIN on the subnormal grid; the remarks are the
  unnecessary sharpening in the docstring (F2), the naming of `np.ldexp` rather than `math.ldexp` in FP-M (F3), and
  `umin_term(0) = 2⁻¹⁰⁷⁴ ≠ 0` (F1).
- `davis_kahan.commutator_bound`: AGREES-WITH-REMARKS — every operation of the bound is directed outward, the three
  new gates (Hermitian, guard range, finiteness) are hypotheses of the corollary and of the ‖C‖₂ ≤ ‖C‖_∞ step made
  into code, and the Hermitian gate closes a soundness hole of the old code (F4); the remark is F5.
- The *Duplicate entries* item of *What is not claimed*: AGREES — `summed(binary64(·))` is applied to H and S before
  any product, unchanged by the diff.
- The *∞ and nan* item of *Risks and limits*: AGREES — the new code tests finiteness of C, E1, E2 and maps a
  non-finite `total` to `inf`, which is strictly more than the item requires of a caller.
- `moments.certified_moments` (removal of the h_k scan): AGREES — Lemma P discharges the scan's purpose, and its
  hypothesis G ≥ (1 + u)² holds since G = 1 + 8u by (F1) of `moments_underflow.md`.

**Verdict: AGREES-WITH-REMARKS — Lemma M and its corollary are unchanged and are used within their hypotheses by all
three changed functions; `umin_term` satisfies the specification its callers need; `commutator_bound` is outward at
every step and its new gates close a real hole; the remarks are the cited Lemma K for the additive count, the
`np.ldexp`/`math.ldexp` wording of FP-M, and the slack of `umin_term(0)`.**

## Further re-derivation of the changes of review round 17b: the abs_up row (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: the one changed passage of `fp_modulus-up.md` named for round 17b — the `abs_up` row of
section 3, rewritten to describe the current code (lines 370–397; the summed copy via `precision.summed`; COO
reconstructed from `coords`), together with the sentence added above the table that the row "gives the lines and
the behaviour of the evidence commit of section 6". Every statement and step that uses the row is re-derived: the
Corollary of section 1 where it names `abs_up` as a source of the m_ij, the "Duplicate entries" item of "What is
not claimed", and the uses of `abs_up` in `davis_kahan.commutator_bound` (Lemma 5 (a) of E-07) and in the audit.
Lemma M itself is not changed by the round and is used as a cited fact about `modulus_up`.

### Proofs

**What the row must support.** The row is a mapping entry, not a statement; what the surrounding statements need
from `abs_up` is exactly: (R1) for every input it accepts, the returned object has entries m_ij ≥ |A'_ij| where
A' is the matrix the rest of the call uses; (R2) A' is well defined and is the matrix the caller's products,
norms and hashes also refer to; (R3) the returned object is finite wherever a finite upper modulus exists, and
non-finite otherwise, so that the caller's non-finite rules fire; (R4) the input A is not mutated. The old row
asserted `A.sum_duplicates()` **in place**, which contradicts (R4) and makes (R2) depend on the caller's order of
operations. The new row asserts a summed **copy** and that "A itself [is] unchanged". The re-derivation checks the
new row against the quoted body.

**(R4), no mutation.** The body is
`if needs_summing(A): A = summed(binary64(A, "fp.abs_up") if is_narrow_float(A.dtype) else A, "fp.abs_up")`. The
name `A` is rebound to the result of `summed`; the caller's object is reached only through `needs_summing`,
`binary64` and `summed`, each of which is assumed (named hypothesis) to be non-mutating and to return a new object
when it changes anything. Under that hypothesis the caller's matrix is untouched, so (R4) holds. The earlier
`A = A.tocsr()` for formats outside ("csr","csc","bsr","coo","dia") likewise rebinds to a copy. Note the
hypothesis is load-bearing: were `summed` to sum in place, (R4) would fail and the row would be wrong. The row
states "A itself unchanged", which is the claim this hypothesis delivers; the re-derivation records that it rests
on `precision.summed`, whose body is not in this round's material (F-M1).

**(R2), which matrix the result refers to.** The row says "the result refers to the summed matrix" and the
surrounding text of section 1 says the entry points apply `precision.summed` right after `binary64`, before any
product, so that every product, norm and modulus of a call refers to one and the same summed matrix. The
re-derivation checks the internal consistency of this: `abs_up` sums only when `needs_summing(A)` is true
(unsorted or repeated indices); when it is false, A is canonical and the summed matrix equals A entry for entry,
so A' = A and (R2) is trivial. When it is true, A' = summed(A), whose entry at each position is the correctly
rounded exact sum of the stored entries there (for floating data; the exact sum for integers) — the property
section 1 states and that the re-derivation takes as the specification of `precision.summed`. The caller's
obligation is then to use the same A'. `commutator_bound` discharges it explicitly:
`H = sp.csr_matrix(summed(binary64(H, "operator"), "operator"))` and likewise for S, **before**
`C = (H @ S - S @ H)` and before `aH, aS = abs_up(H), abs_up(S)`. So by the time `abs_up` is called, its argument
is already canonical, `needs_summing` is false, and A' = A: the two moduli and the product refer to the same
matrix. (R2) holds for this caller. The row's description is therefore consistent with the one mapped caller whose
body is given.

**(R1), the modulus is an upper bound.** Branch by branch of the body.
*Real floating sparse data:* `if A.data.dtype.kind == "f": return abs(A)` — the absolute value of a binary64
number is exact (sign bit cleared, no rounding), so m_ij = |A'_ij| exactly and (R1) holds with equality. This
branch is reached only after the summing, so the entries are those of A'.
*Complex, integer, boolean sparse data:* `data = modulus_up(A.data)` applies Lemma M (cited) entrywise to the
stored data array, giving m ≥ |z| for every stored entry, including subnormal components and integers at and above
2⁵³ (the `np.nextafter` step up named in the Inputs paragraph). The result is then reassembled with the **same**
index arrays, copied: for CSR, CSC, BSR, `type(A)((data, A.indices.copy(), A.indptr.copy()), shape=A.shape)`; for
COO, `type(A)((data, tuple(c.copy() for c in coords)), shape=A.shape)`; for DIA,
`type(A)((data, A.offsets.copy()), shape=A.shape)`. Since the index structure is unchanged and the data array is
replaced entrywise by upper moduli, the reassembled matrix has, at every position, the modulus-upper-bound of the
entry A' has there — provided the structure is canonical, i.e. no two stored entries share a position. That is
exactly what the summing guarantees, and it is why the summing must precede the modulus: if two entries shared a
position, the reassembled matrix would hold the **sum of the upper moduli** at that position, i.e. Σ_l m_l, while
|A'_ij| = |Σ_l z_l| ≤ Σ_l |z_l| ≤ Σ_l m_l — so (R1) would still hold, by the triangle inequality, but (R2) would
fail against a product formed with the stored (unsummed) entries. The old counterexample quoted in section 1 (the
2 × 2 CSR matrix with stored 2⁵³ and −2⁵³ + 2 at positions (0,1) and (1,0), S = diag(0, 0.7481628719198741),
`commutator_bound` returning 1.0000000000000024 below the exact ‖[H,S]‖₂ = 1.4963257438397481) is a failure of
(R2), not of (R1): the product was formed from the stored entries while the moduli came from the summed ones. The
re-derivation confirms the diagnosis and that the current body, by summing first and by the callers summing
before any product, removes it.
*Dense:* `return modulus_up(A)`, Lemma M directly.

**The COO reconstruction, the one behavioural detail the row adds.** The body reads
`coords = getattr(A, "coords", None)`; `if coords is None: coords = (A.row, A.col)`; then
`type(A)((data, tuple(c.copy() for c in coords)), shape=A.shape)`. The row describes this as "COO from `coords`,
or from `row` and `col` before SciPy 1.13". The comment in the body gives the reason: "coords (scipy >= 1.13) also
serves a 1-D coo_array, whose row/col do not index it". The re-derivation verifies the mathematical content of
that reason: for a 1-D `coo_array` of shape (n,) the stored positions form a single index array, and the
attributes `row`/`col` either do not exist or do not address the stored entries; reconstructing with `(row, col)`
would then either raise or produce a matrix of the wrong shape, and in the latter case (R1) would be vacuous
because the returned object would not be the entrywise modulus of A' at all. Using `coords`, which is the tuple of
index arrays of the actual dimensionality, reconstructs the same structure in every dimension. So the change from
`(row, col)` to `coords` is necessary for 1-D COO and harmless for 2-D (where `coords == (row, col)`). The
fallback keeps the old path for SciPy below 1.13. The environment named for this round is SciPy 1.17.1, so the
`coords` path is the live one. (R1), (R2) hold on both paths for 2-D input; for 1-D input only the `coords` path
is correct, which is what the code takes.

**DIA.** The row adds "DIA keeps its diagonals". The body's final `return type(A)((data, A.offsets.copy()),
shape=A.shape)` reconstructs from the data-by-diagonal array and the offsets. (R1) holds entrywise on the stored
diagonal array. A DIA matrix has distinct offsets by construction, so no two stored slots map to the same
position and (R2) is immediate; this is why DIA is in the accepted-format list alongside the canonical-able
formats and why `needs_summing` need not fire for it. Note that a DIA array stores padding entries outside the
matrix; their moduli are likewise upper bounds and are ignored by the shape, so they cannot lower any bound.

**(R3), non-finite results.** `modulus_up` returns +∞ for a finite z when |z|(1 + 12u) > Ω (Lemma M (iii)), so an
entry near overflow yields an infinite modulus where `np.abs` would yield a finite one. The row does not mention
this and does not need to: it is the "∞ and nan" item of section 1, unchanged. For `abs_up` the consequence is
that `aH` or `aS` may contain +∞ while `H`, `S` are finite; `commutator_bound` then finds `np.all(np.isfinite(
E1.data))` false and returns the +∞ record, which is the safe direction. Confirmed against the quoted body.

**The added sentence above the table.** "the `abs_up` row, rewritten in review round 17b, gives the lines and the
behaviour of the evidence commit of section 6" scopes the row to one commit, which is the honest reading given
that the rest of the table is dated to branch `fix/upper-moduli` while `abs_up` has since moved (269–291 →
370–397, a shift of +101 lines). The re-derivation notes that the table now mixes two commits' line numbers and
that the sentence says so; this is a wording improvement, not a mathematical change. The shift +101 is consistent
with the other `fp.py` functions named in this round at their current lines (`norm_underflow_term` 400,
`residual_additive_term` 430, `gram_additive_term` 440, `norm2_upper` 464, `norm2_lower` 477), all of which lie
after 397 and in the order the file would have them.

**Effect on the statements that use the row.** The Corollary of section 1 ("no rounding count for moduli") takes
m_ij ≥ |a_ij| "from `modulus_up` or `abs_up`" as a hypothesis and derives a bound on the computed sum of w
products m_ij m_j. The row's rewrite changes which matrix the m_ij belong to when the input is non-canonical
(the summed copy rather than the in-place-summed original) but not the inequality m_ij ≥ |a_ij| for that matrix.
So the Corollary is unaffected in content; its hypothesis now reads against A'. Lemma 5 (a) of E-07, which calls
`abs_up(H)` and `abs_up(S)` inside `commutator_bound`, needs |H| and |S| to be entrywise upper bounds of the same
H and S from which C = fl(HS) − fl(SH) was formed; as shown under (R2), the caller sums both before forming
either, so the requirement is met. The "Duplicate entries" item of "What is not claimed" states the open problem
("an `abs_up` that bounds the stored entries without summing them, valid for the unsummed matrix as well"); the
rewritten row does not close it and does not claim to.

### Code

**`certify_ed/fp.py::abs_up` (370–397).** Mapping of the row's clauses to the body, clause by clause:
"sparse data that are not canonical (unsorted or repeated indices): replaced first by the summed copy
`precision.summed`" → `if needs_summing(A): A = summed(..., "fp.abs_up")`;
"(after an exact binary64 conversion of narrower data)" → `binary64(A, "fp.abs_up") if is_narrow_float(A.dtype)
else A`, with the parenthetical of the docstring "narrower data widened exactly first (summed refuses them)";
"A itself unchanged" → the rebinding of the local name, under the non-mutation hypothesis on `summed`;
"real floating data: `abs(A)`" → `if A.data.dtype.kind == "f": return abs(A)`;
"complex, integer and boolean sparse data: data `modulus_up(A.data)`" → `data = modulus_up(A.data)`;
"result in the format of the summed matrix and A's class" → `type(A)(...)` in each branch, with `A` the summed
object, so the format is that of the summed matrix and the class (sparse matrix vs sparse array) is A's;
"COO from `coords`, or from `row` and `col` before SciPy 1.13" → the `getattr(A, "coords", None)` fallback;
"DIA keeps its diagonals" → the final `type(A)((data, A.offsets.copy()), shape=A.shape)`;
"LIL, DOK and others converted to CSR" → `if A.format not in ("csr","csc","bsr","coo","dia"): A = A.tocsr()`;
"dense: `modulus_up(A)`" → the final `return modulus_up(A)` outside the `sp.issparse` branch.
Every clause of the row maps to a line of the body and no line of the body is unaccounted for except the
`.copy()` calls on the index arrays, which the row does not mention and which only strengthen (R4) (the result
shares no index array with the input). Rounding direction: the only arithmetic is inside `modulus_up`, which is
upward by Lemma M; `abs` on binary64 is exact; the index copies carry no arithmetic.

**`certify_ed/davis_kahan.py::commutator_bound` (from 85), the two `abs_up` calls.** `aH, aS = abs_up(H), abs_up(S)`
follow `H = sp.csr_matrix(summed(binary64(H, "operator"), "operator"))` and the matching line for S, and precede
`E1, E2 = (aH @ aS).tocsr(), (aS @ aH).tocsr()`. `abs_up(C)` is taken on the already-formed commutator inside
`W = (abs_up(C) + E).tocsr()`; C is the result of a sparse product and sum and is canonical, so no summing fires
there. The finiteness guard `np.all(np.isfinite(E1.data)) and np.all(np.isfinite(E2.data))` catches an infinite
modulus propagated from `abs_up`. Directions: `mul_up` on E1, E2; `np.nextafter(·, inf)` after each sparse
addition; `inf_norm_upper(W)`; `add_up` with `t_u`. All outward.

**Functions named but not given.** `fp.modulus_up` (Lemma M, cited), `fp.needs_summing`, `fp.is_narrow_float`,
`precision.summed`, `precision.binary64`, `fp.inf_norm_upper`, `fp.umin_term`, `scipy.sparse` constructors.
Assumed: `needs_summing(A)` is true whenever A has unsorted or repeated indices and false only when A is
canonical; `summed(A)` returns a new object whose entry at each position is the correctly rounded exact sum of the
stored entries of A there, in the same format, without mutating A; `is_narrow_float` is true exactly for float16
and float32 (and the corresponding complex) dtypes; `binary64` converts exactly; `modulus_up` satisfies Lemma M;
the SciPy constructors accept the (data, indices, indptr) / (data, coords) / (data, offsets) triples and build the
matrix those triples describe. None of these is established here.

### Findings

**F-M1 (the row's claim "A itself unchanged" rests on an unexamined hypothesis).** The body rebinds the local
name, so no mutation occurs inside `abs_up`; but `summed` and `binary64` are called on the caller's object, and
the claim holds only if neither mutates it. The docstring of `abs_up` repeats the claim ("so A itself is not
changed") and section 1 contrasts it with the superseded in-place `A.sum_duplicates()`, which did mutate. The
bodies of `summed` and `binary64` are not in this round's material. Exact instance of what would go wrong were
the hypothesis false: for the 2 × 2 CSR matrix of section 1 with stored entries 2⁵³ and −2⁵³ + 2 at (0,1) and at
(1,0), an in-place summing would leave the caller holding the matrix with the single entry
fl(2⁵³ + (−2⁵³ + 2)) = 2 at each of those positions, so a product formed by the caller *after* the `abs_up` call
would use 2 while one formed *before* would use the pair — the two differing by the whole of the cancellation,
2⁵³ against 2. The current code and the current callers form every product after the summing, so the ordering
hazard does not arise; the hypothesis is nevertheless load-bearing for the row's wording.
Counterexample: none.

**F-M2 (the COO path: `coords` is necessary, and the row says why only implicitly).** For a 1-D `coo_array` the
attributes `row`/`col` do not index the stored entries, so the superseded reconstruction from `(A.row, A.col)`
would not return the entrywise modulus of A'. The row names the `coords` path and the pre-1.13 fallback but
states the reason only through the code comment. Exact instance: a 1-D `coo_array` of shape (3,) with
coords = (array([0, 2]),) and data = [1 + 2i, 3 − 4i]; the `coords` path returns a 1-D `coo_array` of shape (3,)
with the same coords and data = [modulus_up(1 + 2i), modulus_up(3 − 4i)], each ≥ √5 = 2.2360679774997896… and
≥ 5 respectively; the `(row, col)` path has no two index arrays to supply and cannot reconstruct the object.
With SciPy 1.17.1, the environment of this round, the `coords` attribute exists, so the live path is the correct
one. Counterexample: none.

**F-M3 (an upper bound survives even without summing; the hazard is (R2), not (R1)).** If `abs_up` were applied
to a non-canonical matrix without summing, the reassembled result would hold Σ_l m_l at a repeated position,
which is ≥ |Σ_l z_l| by the triangle inequality — so the returned object would still be an entrywise upper
modulus of the summed matrix. The defect the summing repairs is the mismatch between the matrix the moduli
describe and the matrix a product describes. Exact instance, the one section 1 records: H the 2 × 2 real CSR
matrix with stored entries 2⁵³ and −2⁵³ + 2 at (0,1) and at (1,0) (summed value 2 at each), and
S = diag(0, 0.7481628719198741). Before 3.3.0.dev0, `commutator_bound(H, S)` returned 1.0000000000000024, below
the exact ‖[H, S]‖₂ = 1.4963257438397481; since the change it returns 1.4963257438397513 ≥ 1.4963257438397481.
The ratio of the old return to the exact value is 0.66831…, i.e. the old bound was low by a third. This is the
counterexample the rewritten row's behaviour excludes. Counterexample: none against the current code.

**F-M4 (the table now mixes two commits, and the added sentence says so).** The other rows carry line numbers of
branch `fix/upper-moduli` (constants 29–30, 143–145; `modulus_up` 191–242; `_modulus_up_block` 248–266;
`_modulus_up_scaled` 151–164) while the `abs_up` row carries 370–397 of the evidence commit of section 6. The
sentence added above the table states this scoping explicitly. A reader reconstructing the file from the table
alone would find `_modulus_up_scaled` at 151–164 and `modulus_up` at 191–242 but `abs_up` at 370–397, a gap of
128 lines unaccounted for by the other rows; the sentence is what resolves it. Exact instance of the
inconsistency the sentence covers: the old `abs_up` row read 269–291 (23 lines) and the new reads 370–397 (28
lines), so both the position (+101) and the length (+5) changed, which no single-commit reading of the table
explains. Counterexample: none (a documentation remark).

### Verdict

The `abs_up` row of section 3, the summed copy via `precision.summed`: **AGREES** — the body rebinds the local
name after `needs_summing`/`summed`, so A is unchanged and the result refers to the summed matrix, which is what
the Corollary and Lemma 5 (a) of E-07 require of it (F-M1, F-M3).

The `abs_up` row, the COO reconstruction from `coords`: **AGREES** — `coords` addresses the stored entries in
every dimension where `(row, col)` does not, and the pre-1.13 fallback preserves the old path; the live path
under SciPy 1.17.1 is `coords` (F-M2).

The `abs_up` row, the remaining clauses (real floating `abs(A)`; complex/integer/boolean `modulus_up(A.data)`;
format of the summed matrix and A's class; DIA diagonals; LIL/DOK to CSR; dense `modulus_up(A)`):
**AGREES** — every clause maps to a line of the quoted body and no line is unaccounted for.

The sentence scoping the row to the evidence commit of section 6: **AGREES-WITH-REMARKS** — it is necessary,
since the table now carries line numbers from two commits, and it is the only thing that reconciles them (F-M4).

**Verdict: AGREES — the rewritten row describes the current body clause by clause, the summed copy and the
`coords` reconstruction are each necessary for the statements that use `abs_up`, and the one remark is that the
non-mutation of the caller's matrix rests on `precision.summed`, whose body was not available to this leg.**

## Further re-derivation of the changes of review round 17b: the adapter width (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

No statement or step of `fp_modulus-up.md` among the passages given uses a changed part of review round 17b. The
document's table assigns to each named function the quantity whose modulus it forms and the direction in which
that modulus is rounded. Its first row names `enclosure.OperatorAdapter` (`__init__`, `abs_matvec`),
`_rounding_bound` and `rayleigh_interval` for |A|, |X|, |x_i| in q_i = |x_i||μ_i| and |x| in the error of the
Rayleigh quotient, with direction "upper". The width change alters only `self.width` in `__init__`; it does not
touch how any modulus is formed, and the direction column is a statement about `fp.abs_up` / `fp.modulus_up`
returning values ≥ the exact moduli (Lemma M of this document, assumed here and not re-derived). The row naming
`construct.SpecOperator._apply` and `matrixfree` (`_apply`, `local_norm_bound`, the couplings |c_t| of Lemma N)
is likewise a direction statement; D-02's Correction of 2026-11-18 relies on it (no rounding counted for the
moduli), and that reliance is unchanged by this round. The erratum, step 4 and Remark 3 changes of
`thm1_fp-accounting.md` are about γ indices and additive-term arguments, not about moduli.

The one contact point worth recording: D-02's second pass takes the moduli of complex amplitudes and of x_j from
`fp.modulus_up`, and the count W − 1 for that pass — which the new adapter width must cover through
`gamma(width + 1)` = γ_{W−1} — is valid precisely because this document's Lemma M lets those moduli carry no
rounding count. If Lemma M failed, the width change would not repair the resulting shortfall; the two are
independent and both are needed.

### Findings

**F1.** No row of the table and no direction claim of `fp_modulus-up` relies on the adapter width being the
smaller of the two counts, or on H-uf, or on the step-4 argument N. Counterexample: none.

### Verdict

- The table rows and direction claims of `fp_modulus-up` under the changes of round 17b: **AGREES** — none uses a
  changed part; the width change does not touch how any modulus is formed or rounded.

**Verdict: AGREES — no statement or step of fp_modulus-up uses a changed part; the width change leaves every modulus and its direction untouched.**

## Further re-derivation of the changes of review round 17b: the outward step of the Rayleigh corners (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

Scope of this leg: whether the row of the `fp_modulus-up` table that names `rayleigh_interval` relies on the
corners of the Rayleigh-quotient interval in a way the widening from 4u to 8u affects.

**The passage.**

    | `enclosure.OperatorAdapter` (`__init__`, `abs_matvec`), `_rounding_bound`, `rayleigh_interval` |
    | |A|, |X|, |x_i| in q_i = |x_i||μ_i|, |x| in the error of the Rayleigh quotient (the moduli of X formed once
    | per block and passed to `abs_matvec`) | upper | `thm1_fp-accounting.md`, Steps 2–3; `E-05_variational.md`,
    | Lemma 3 (i) |

**Proof.** The row records a *direction* claim: the moduli used by these functions are upper bounds. For
`rayleigh_interval` the quantity at issue is "|x| in the error of the Rayleigh quotient", i.e. the vector
xa = `modulus_up(x)` that enters E_N at the line `num_err = up(num_e + gdw * float(xa @ absAx) * (1 + gamma(x.size
+ 2)))`, together with the moduli |A||x| supplied by `abs_matvec`. The claim is that xa ≥ |ψ| entrywise and that
the adapter's product is an upper bound after the division by 1 − γ_{w+1}. This leg re-derives only the
dependence, not `modulus_up` itself (cited): the direction claim concerns the inputs to E_N and is logically prior
to the formation of the corner quotients. The change of round 17b alters only the two lines

    lo -= abs(lo) * 8 * U
    hi += abs(hi) * 8 * U

(previously `4 * U`), which act on lo and hi *after* the four quotients have been formed from N̂, E_N, D̂, E_D.
Neither the value of xa, nor its direction, nor the place where it is consumed, changes. Consequently the row's
claim — "upper", with the place `E-05_variational.md`, Lemma 3 (i) — is exactly as true after the change as
before, and with the same constants.

The one thing worth recording is that Lemma 3 (i) itself was re-worded by the change (the guard-and-spare-index
sentence). That rewording *strengthens* the demands on the upper-bound property of the moduli: the spare-index
argument needs xa ≥ |ψ| and â ≥ (1 − γ_w)|H||ψ| entrywise exactly as before, and additionally relies on
γ̇_{w+2} ≥ γ̇_w and 1/(1 − γ_{w+1}) ≥ 1/(1 − γ_w) to absorb the roundings of `gamma`, `gamma_dot` and the entrywise
division. None of these is a property of `modulus_up`; the row therefore needs no amendment. The citation
"Lemma 3 (i)" remains the right place, since the re-worded (i) is still where |ψ| and |H||ψ| enter as upper
bounds.

## Findings

**F1 — the row is unaffected by the widening of the corners.** The corner step is applied after E_N is formed and
after the quotients; the moduli feeding E_N are untouched. Counterexample: none.

**F2 — the cited place stays valid under the rewording of Lemma 3 (i).** The re-worded (i) still uses
xa ≥ |ψ| and the adapter's â as upper bounds; it adds only the spare-index accounting for γ_{w+1}, γ̇_{w+2} and the
entrywise division, which are not `modulus_up` quantities. Counterexample: none.

## Verdict

* The `fp_modulus-up` row naming `rayleigh_interval`: **AGREES** — it records the direction of the moduli entering
  E_N, which the change does not touch; the citation to Lemma 3 (i) remains correct after the rewording.

**Verdict: AGREES — the row does not rely on the corners of `rayleigh_interval`, so the widening from 4u to 8u
leaves it unchanged.**

## Further re-derivation of the changes of review round 17c (content and mapped functions at 05b3795)

Not a human check. UNVERIFIED (D-12).

Scope. This leg re-derives, from section 1 and section 3 of `fp_modulus-up.md` as they now stand, the diff of
review round 17c, and the code quoted with the diff: (1) the corrected sentence of the "Single precision" item,
the historical labelling of the line numbers of section 3, and the four precision helpers now named there, in
their role for Lemma M and its corollary; (2) the three mapped functions changed in other documents
(`sweep.matrix_affinity_defect`, `sweep.certified_sweep`, `variational.certify_variational` with `_temple` and
`gap_from_certificate`), restricted to the question the round poses: whether every call of `abs_up`,
`modulus_up`, or of a bound of the corollary, inside the changed functions still meets the corollary's
hypotheses. The authors' section 2 is not given and is not reconstructed. Statements of other documents
(`E-04_parameter_intervals.md`, `E-05_variational.md`) are used only through the hypotheses the corollary
needs; their own correctness is out of scope.

### Proofs

**C1 (the corrected sentence: `abs_up` on a narrower sparse matrix with repeated entries).** The claim is: a
direct call `abs_up(A)` with `A` sparse, `A.data.dtype` narrower than binary64 (float16, float32, complex64),
and `A` not canonical, converts `A` exactly to binary64 before summing the repeated entries, so no sum is
formed in the narrower precision. Proof from the quoted code, in the order it executes.

(a) Entry. `abs_up` (fp.py 370–397) first normalises the format: if `A.format` is not one of csr, csc, bsr,
coo, dia it calls `A.tocsr()`. Remark R1 below records that this conversion precedes the widening and can sum
in the narrower precision for LIL/DOK input; it is outside the sentence's scope (the sentence speaks of a
sparse matrix with repeated entries in a format that carries them, and LIL and DOK carry at most one value per
position), but it is a hypothesis the sentence does not state.

(b) Test. `needs_summing(A)` (precision.py 464–472) returns True exactly when `summed` would copy: for dia,
when `np.unique(offsets).size != offsets.size`; for csr, csc, bsr, coo, when `has_canonical_format` is absent
or false. Thus "`A` not canonical" in the sentence is precisely the branch taken.

(c) Widening. Inside that branch the code is
`A = summed(binary64(A, "fp.abs_up") if is_narrow_float(A.dtype) else A, "fp.abs_up")`. `is_narrow_float`
(precision.py 95–100) is True exactly for `dt.kind in "fc"` with `_format_of(dt) == "narrower"`, i.e. for
float16, float32, complex64 (and no other dtype: integer and boolean kinds "biu" are excluded by the kind
test, binary64 and complex128 by `_format_of`). So for narrow floating data `binary64(A, ...)` is applied
first, and its result is the argument of `summed`. Hence the order claimed by the corrected sentence holds:
convert, then sum.

(d) Exactness of the conversion. `binary64` with a sparse argument (precision.py 592ff.) computes
`tgt = target_dtype(a.dtype, what)`; for narrow floating data `tgt` is not None, the kind is "f"/"c" so the
integer branches are skipped, and it returns `_sparse_binary64(a, tgt)`. Exactness is not proved by the quoted
code — `_sparse_binary64` is not quoted — but it follows from the format inclusion: every float16 and float32
value is a binary64 number (5 and 8 exponent bits, 10 and 23 significand bits, all inside binary64's 11 and
52, and the subnormal ranges of float16 and float32 lie inside the normal range of binary64), and every
complex64 value has two such components. A conversion that rounds to nearest therefore returns the exact
value, componentwise, for every finite input; ±∞ and nan map to themselves. This is the hypothesis **H-conv**
("`precision.binary64` returns a binary64 object whose stored values equal the input values exactly for
float16, float32 and complex64 data, position by position, and leaves the sparsity pattern — the positions
and their multiplicity — unchanged"), which the sentence uses and does not state. Under H-conv the stored
multiset at each position is unchanged by step (c)'s conversion; only the type of the stored numbers changes.

(e) Summation in binary64. `summed` (precision.py 475–549) begins with `if not needs_summing(a): return a` and
then `require_binary64(a, ...)`, with the comment "a narrower format would be summed in its own precision".
So `summed` itself refuses narrow data; the widening in (c) is what makes the call legal. Note that
`needs_summing` is re-evaluated inside `summed` on the *converted* matrix: by H-conv the pattern and the
canonical flag carry over, so the converted matrix is still non-canonical and the copy is made. (If a
conversion were to set `has_canonical_format` True on a non-canonical matrix, `summed` would return it
unsummed; that is a property of `_sparse_binary64` and is recorded as remark R2, not as a defect of the
sentence.) The summation itself is `_group_sums` over positions grouped by `np.lexsort((col, row))` (or by
`coords[0]` in the 1-D case), on `v = np.asarray(coo.data)[order]` of binary64 dtype; the docstring of
`summed` states that the value at a position is "the correctly rounded exact sum of the stored values (each
real part on its own)". Under the hypothesis **H-sum** ("`_group_sums` returns, for binary64 data, the
correctly rounded exact sum of the group, each real component separately"), which the document's "What is not
claimed" item already asserts for `precision.summed` and which this leg does not re-prove, the summed entry at
each position is `fl(Σ stored values)` in binary64, i.e. within one binary64 rounding of the exact sum. In
particular the sum is **not** formed with u = 2⁻²⁴.

(f) Moduli of the summed matrix. After the branch, `A` is the summed binary64 matrix. If
`A.data.dtype.kind == "f"` the code returns `abs(A)`, exact for binary64 real data (the modulus of a real
binary64 number is a binary64 number, and `abs` on sparse data negates stored values, which is exact). Else
`data = modulus_up(A.data)` is applied to a binary64 complex (or, for integer/boolean input, integer/boolean)
one-dimensional array, which is inside the Inputs clause of section 1, and the result is reassembled with
copies of the index arrays, so the pattern is that of the summed matrix. Hence Lemma M applies entrywise to
the summed matrix: for each stored position p, `abs_up(A)[p] ≥ |A_summed[p]|`, with (ii)–(iv) as stated.

Conclusion for C1: the corrected sentence is established, under H-conv and H-sum, for every sparse input whose
format is csr, csc, bsr, coo or dia. For LIL and DOK input the conversion to CSR precedes the widening (R1).

**C2 (the four helpers and Lemma M / its corollary).** The round asks for the role of the four helpers in the
chain "a narrower value converted exactly; repeated entries summed in binary64; the moduli taken of the summed
matrix". From C1:

- `precision.is_narrow_float` selects exactly the dtypes for which the conversion is both needed (products and
  sums in those types are rounded with u = 2⁻²⁴ or 2⁻¹¹, which no bound of this document counts) and exact
  (float16, float32, complex64 ⊂ binary64 valuewise). Its predicate is `dt.kind in "fc"` and
  `_format_of(dt) == "narrower"`, so it is false for integer and boolean dtypes; those are handled by
  `binary64`'s own integer path (`_exact_ints`, and `summed` on repeated integer entries before conversion)
  and by `modulus_up`'s integer branch, and they do not need the narrow route.
- `precision.binary64` performs the exact widening (H-conv).
- `precision.needs_summing` decides whether a copy is needed at all; it is the same predicate `summed` uses, so
  the two cannot disagree, and a canonical matrix (one stored value per position) is passed through untouched —
  for such a matrix the moduli are those of the stored entries, and the summed matrix equals it.
- `precision.summed` forms the binary64 sums (H-sum). Its output is canonical, so the result of `abs_up` is
  canonical as well, and each stored position of the result carries one value.

Role for Lemma M: Lemma M is stated for binary64 components. The chain above is what delivers binary64
components to `modulus_up`. Without the widening, `modulus_up(A.data)` would receive a complex64 array; by the
Inputs clause complex64 is accepted and widened exactly, so Lemma M would still hold for the *stored*
float32/complex64 entries — but the entries would be those of a sum formed with u = 2⁻²⁴, i.e. the moduli
would bound the wrong matrix. The widening before summing is therefore what makes the identity of the bounded
matrix independent of the input precision: by H-conv and H-sum, the summed matrix is the same whatever the
input's narrower format was, and equals the matrix `matrix_sha256` hashes after the entry points' own
`binary64`/`summed` pair.

Role for the corollary: the corollary bounds `fl(Σ_j m_ij m_j)` from below by `(1 − γ_w) Σ_j |a_ij||x_j| −
w·2⁻¹⁰⁷⁵`, where `a_ij` are "the stored entries of row i of a matrix A". With the chain above, "the stored
entries" are the stored entries of the *summed* matrix, and `m_ij = abs_up(A)[i, j] ≥ |a_ij|` by Lemma M (i).
The corollary's hypotheses are: the `m_ij`, `m_j` are finite binary64 numbers; `wu < 1/2`; the products and
additions are rounded once each in binary64. The chain supplies the second half of the first hypothesis
(binary64) for every input dtype it covers; finiteness is *not* supplied — Lemma M (iii) permits m = ∞ — and
the document's "Risks and limits" already requires each caller to treat a non-finite bound as no bound. So the
chain closes the precision hypothesis of the corollary and leaves its finiteness hypothesis to the caller.
This is a genuine strengthening of the corollary's applicability: before the change, a direct `abs_up` call on
a narrow non-canonical sparse matrix produced moduli of a matrix whose entries had been summed with u = 2⁻²⁴,
so the m_ij bounded a matrix other than the one the caller's later binary64 products would use; the corollary
was then being applied with an `a_ij` that was not the entry of the matrix in the product. The statement of
the corollary itself is unchanged and needs no change.

**C3 (historical line numbers of section 3).** The change labels the numbers of the table "historical" and
gives the ranges at the evidence commit: `_modulus_up_scaled` 247–264, `modulus_up` 267–316, `_modulus_up_into`
319–343, `_modulus_up_block` 346–367, `abs_up` 370–397, the constants `U`/`_GUARD` at 34–35 and
`_SMALLEST_NORMAL`, `_SAFE_LO`, `_SAFE_HI`, `_CHUNK` at 242–244. This is a bibliographic claim about one
commit, not a mathematical one; nothing in Lemma M or the corollary depends on it. Two checks are available
from the material given here: the `abs_up` range 370–397 is exactly the range of the code quoted under "the
code named by the corrected sentence" (28 lines, 370 to 397 inclusive, and the quoted body is 28 lines), which
agrees; and the table's own `abs_up` row still carries "370–397", so the row and the new prose agree. The other
ranges cannot be checked from the given material: `fp.py` lines 29–30, 143–145, 151–164, 191–266 and 242–264
are not quoted. Note the table rows retain the *old* numbers (constants at 29–30 and 143–145; `modulus_up` at
191–242; `_modulus_up_scaled` at 151–164; `_modulus_up_block` at 248–266), which is consistent with the new
prose only under the reading "the table's numbers are those of branch `fix/upper-moduli`; the prose gives the
evidence commit's". The prose says "The other numbers are historical", i.e. all numbers except the `abs_up`
row's — which is the reading just given. Under that reading the passage is coherent. Finding F3 records that
the two sets overlap confusingly (the table's `modulus_up` range 191–242 and the new `_SMALLEST_NORMAL …
_CHUNK` range 242–244 share line 242, and the table's `_modulus_up_block` range 248–266 overlaps the new
`_modulus_up_scaled` range 247–264) — harmless, since the two sets refer to different commits, but worth a
word in the text.

**C4 (`sweep.matrix_affinity_defect`: the calls of `abs_up` and the corollary's hypotheses).** The function
now takes `dc` as a `Fraction` (or a float), checks exact Hermiticity, and adds a term for the rounding of
`dc`. The question is whether every `abs_up`/`modulus_up` call and every corollary-backed bound inside it still
meets the corollary's hypotheses. Walk the body (sweep.py 107–141).

(a) Normalisation. `Ha, Hb, H1 = (sp.csr_matrix(summed(binary64(M if sp.issparse(M) else np.asarray(M), name),
name)) for M, name in ...)`. So each matrix is widened exactly (H-conv) and summed (H-sum) *before* the CSR
conversion — which is the order the corollary needs, since scipy's own CSR conversion from COO adds repeated
entries in stored order and in the data's precision. After this line each of `Ha`, `Hb`, `H1` is a canonical
binary64 CSR matrix. The three later `abs_up` calls therefore hit the `needs_summing` → False path of
`abs_up`, so no second summation occurs and the moduli are those of exactly the matrices used in `diff`. This
is the key invariant and it is preserved by the round-17c edit (the edit inserts the Hermiticity loop and the
`Fraction` handling between the normalisation and the arithmetic, and touches neither).

(b) Hermiticity check. `D = (M - M.conj().T).tocsr(); D.eliminate_zeros(); if D.nnz: raise ValueError`. The
subtraction of two canonical binary64 CSR matrices is exact position by position when the two entries are
equal (`a − a = 0` exactly, and `a − conj(b)` is a binary64 subtraction, exact iff the result is representable;
the check accepts only when every difference is exactly 0, in which case exactness is trivial). So the check
passes iff `M[p] = conj(M[q])` exactly for every pair of transposed positions p, q, including the structural
zeros (a stored value at p with no stored value at q leaves a nonzero in D and is rejected). The check is
therefore sound: no non-Hermitian matrix passes. It is also complete for the quantity it guards: the docstring
uses "the row-sum bound of |H1| (≥ ‖H1‖₂ for Hermitian H1)", which is the inequality ‖H1‖₂ ≤
√(‖H1‖₁‖H1‖_∞) = ‖H1‖_∞ for Hermitian H1 — the identity ‖H1‖₁ = ‖H1‖_∞ needs exact Hermiticity, and the
check supplies it. Likewise the main bound's use of `inf_norm_upper(tot)` as a bound on ‖·‖₂ needs it for
`Hb − Ha − dc·H1`, which is Hermitian when the three are (the check covers `H1` and both blocks; `dc` is
real after `dcf = float(dcx)`, so `dc·H1` is Hermitian). Before the change the function asserted no
Hermiticity; this is a strengthening, not a weakening. One hypothesis is used and not stated in the docstring:
**H-herm-real** — `dc` real. `Fraction(dc)` raises `TypeError` for a complex `dc`, so it holds.

(c) The `abs_up` calls. `rnd = (abs_up(Hb) + abs_up(Ha) + abs(dc) * abs_up(H1)).tocsr() * (g3 * (1 + 4*U))`
and `tot = (abs_up(diff) + rnd).tocsr()`. Four calls. For `Hb`, `Ha`, `H1`: canonical binary64 CSR, so
`needs_summing` is False, `abs_up` returns `abs(M)` for real data (exact) or `modulus_up(M.data)` for complex
data (Lemma M entrywise). For `diff = (Hb - Ha - dc*H1).tocsr()`: scipy's sparse `+`/`-` and scalar `*`
produce a canonical CSR result (the binary ops go through a canonical kernel, and the operands are canonical),
so again `needs_summing` is False. Hypothesis **H-canon** — "the sparse result of scipy's `-`, `+`, `*scalar`
and `.tocsr()` on canonical CSR operands is canonical" — is used here and is not stated in the document; it
holds for SciPy 1.17.1 but is a library property, not a theorem of this document. If it failed, `abs_up` would
sum again, which would be harmless here (the operands are binary64 and `summed` would be a no-op on distinct
positions) but would change the stored order; no bound would be invalidated.

(d) The corollary's hypotheses at the row sums. `inf_norm_upper(tot)` forms row sums of the entrywise upper
bounds — this is the corollary's row-sum form with w the number of stored entries of the row. The hypotheses:
(α) each m is a finite binary64 number. Binary64: yes, by (a) and (c). Finite: *not guaranteed* — Lemma M (iii)
allows ∞, and `abs(dc)*abs_up(H1)` or the scaling by `g3*(1+4u)` can overflow. The document's "Risks and
limits" says `matrix_affinity_defect` "return[s] a non-finite bound" in that case, which is the caller's rule
(`NONFINITE_BOUND`), so the hypothesis is respected by refusal, not by proof. (β) `wu < 1/2`: w ≤ n, and a
stored CSR matrix has n < 2⁵³ rows in practice, so `wu < 1/2` unless n ≥ 2⁵² — an edge the document does not
state and that no stored matrix reaches. (γ) products and additions rounded once each in binary64: yes, these
are NumPy/SciPy binary64 ufunc operations. (δ) no intermediate value infinite: as (α). So the calls meet the
corollary's hypotheses exactly as before the change; the change does not touch them.

(e) The new `dc`-rounding term. The claim implicit in the new code is: with `dcx` the exact spacing,
`dcf = float(dcx)`, `err = |dcx − Fraction(dcf)|`, the bound must cover ‖H_b − H_a − dcx·H1‖₂, while the
computed `diff` uses `dcf`. Write Δ := dcx − dcf (exact rational). Then
H_b − H_a − dcx·H1 = (H_b − H_a − dcf·H1) − Δ·H1, so
‖H_b − H_a − dcx·H1‖₂ ≤ ‖H_b − H_a − dcf·H1‖₂ + |Δ|·‖H1‖₂ ≤ (the old bound) + err·‖H1‖_∞,
using ‖H1‖₂ ≤ ‖H1‖_∞ for Hermitian H1 (b). The code adds exactly
`mul_up(upper_float(err)[0], inf_norm_upper(H1))` with `add_up`, i.e. an upward-rounded product of an upward
binary64 bound on the rational `err` with an upward bound on ‖H1‖_∞. Each of the three roundings (the
conversion of `err`, the product, the sum) is in the safe direction. The term is added only `if err:`, i.e.
only when `dcx ≠ dcf`; when `err == 0` the exact spacing *is* the float and nothing is needed. So the new term
is correct and conservative, under **H-upper** ("`upper_float(x)[0] ≥ x` for a positive rational x",
"`mul_up(a,b) ≥ ab`", "`add_up(a,b) ≥ a+b`", "`inf_norm_upper(M) ≥ ‖M‖_∞`") — all four are specifications of
`fp` helpers that this document names but does not restate.

One remark: `inf_norm_upper(H1)` is called on the matrix `H1`, *not* on `abs_up(H1)`. For complex `H1` the row
sums of `|H1|` require upper moduli, and `inf_norm_upper` is listed in section 3 as "row sums of |A|", i.e. it
takes the moduli itself (and the mapping table lists `fp.inf_norm_upper` as a `modulus_up`/`abs_up` call site,
direction "upper"). Under that reading the call is correct. Under the other reading — that `inf_norm_upper`
expects an already-nonnegative matrix — the call would be wrong for complex `H1`. The section-3 entry settles
it in favour of the first reading, and `tot` is passed to the same function while already being nonnegative,
so the function must handle both. Recorded as remark R4, no violation.

(f) The underflow term. `umin_term(3 * max_nnz_per_row(pattern))` with `pattern` the boolean union of the three
patterns. The corollary's `w·2⁻¹⁰⁷⁵` term is of this shape; the docstring derives 3 u_min per stored entry
from model (M-U). The round-17c edit does not change it, and the new `err` term is added *after* it with
`add_up`, so the ordering of the two upward additions does not lose the underflow term. No new underflow source
appears: `err·‖H1‖_∞` is a single product of two binary64 numbers, and `mul_up` is specified to round up, which
covers an underflowing product (`mul_up` of two positives is ≥ the exact product; if the exact product is
subnormal, correct rounding to nearest can land below it, so **H-mulup** — "`mul_up` adds the outward step for
subnormal results too" — is needed, and is the specification of `fp.mul_up`, not re-proved here).

**C5 (`sweep.certified_sweep`: the exact spacing).** Two lines change: the defect lists now pass
`Fraction(cs[i+1]) - Fraction(cs[i])` instead of `cs[i+1] - cs[i]`. `cs[i]` are binary64 couplings, hence
dyadic rationals, so `Fraction(cs[i])` is exact and the difference is the *exact* spacing — in general not a
binary64 number (e.g. c₀ = 1, c₁ = 1 + 2⁻⁵², spacing 2⁻⁵² exactly representable; but c₀ = 0.1, c₁ = 0.3 gives
Fraction spacing 0.3 − 0.1 exactly, whereas `fl(0.3 − 0.1)` = 0.19999999999999998 ≠ 0.3 − 0.1 as rationals —
see F5 for the exact instance). The family of the record is "F_k(c) = H(c_k) + (c − c_k) H1 on each segment
[c_k, c_{k+1}]", so the defect that the record needs is the one at the *exact* endpoint difference
c_{k+1} − c_k, and the old code supplied the defect at `fl(c_{k+1} − c_k)` — a different quantity whenever the
subtraction rounds. The change is therefore a correction, and it is in the conservative direction for the
record: `affinity_defect` now computes `e_t` exactly in rationals with the exact `dc` (`dcf = Fraction(dc)`,
no longer `Fraction(float(dc))`), and `matrix_affinity_defect` adds the `err` term of C4(e). Both routes now
bound the quantity the family declares.

Effect on `abs_up`/corollary hypotheses: none of the three changed lines introduces or removes an `abs_up` or
`modulus_up` call; they change only the type and value of the scalar `dc`. In `matrix_affinity_defect` the
scalar is immediately reduced to `dcf = float(dcx)` before any matrix arithmetic (C4(e)), so every sparse
operation downstream is binary64 as before, and the corollary's hypotheses are unaffected. In
`affinity_defect` the scalar enters only the exact rational computation of `e_t`, not a floating product with
a matrix. So C5 preserves every hypothesis checked in C4. A hypothesis is used and not stated: **H-dyadic** —
`cs[i]` are binary64 floats (or at least objects `Fraction` accepts exactly). `certified_sweep` builds `cs`
from the user's `couplings` sequence; `Fraction` accepts a Python `float`, `int`, `Fraction` and `Decimal`
exactly, but raises `TypeError` for a `numpy.float64` on some paths and for a complex. The document does not
state what `couplings` may contain. R5 records this.

**C6 (`variational.certify_variational` → `_temple` → `gap_from_certificate`: the operator entry).**
`certify_variational` now passes `op_rec` as the extra argument of `_temple`, which forwards it to
`gap_from_certificate` as `operator`. The new checks in `gap_from_certificate` are: refuse when `operator is
None`; refuse when the certificate's subject names a sector; for `kind == "matrix"`, require a matching
`matrix_sha256` and, when the certificate's radii refer to the declared model, read a finite non-negative
`model_shift` and subtract it from ρ with `sub_down`; for `kind == "spec"`, require a spec, radii referring to
the declared model, and `n == spec.dim`; refuse any other kind.

Relevance to this document. `gap_from_certificate` and `_temple` take no modulus: they operate on scalars
already certified elsewhere. So the direct question — "does each call of `abs_up`, `modulus_up` or a bound of
the corollary in the changed functions still meet the corollary's hypotheses?" — has the answer "there are no
such calls in the changed region of `variational.py`". What the change does affect is the *provenance* of ρ,
hence the soundness of the V3 (Temple) statement, which is `E-05_variational.md`'s business, not this
document's. Two points are nonetheless in scope because they concern a quantity this document's `abs_up` path
feeds:

(i) The subtraction `rho = float(sub_down(rho, shift))` is in the safe direction: Temple needs ρ ≤ λ₂, so a
*lower* bound on λ₂ is required, and `sub_down` rounds down, giving `sub_down(ρ, σ) ≤ ρ − σ`. If the
certificate's enclosures refer to the shifted model H_ref = H_spec + σ·I (σ ≥ 0, as the check enforces), then
λ₂(H_spec) = λ₂(H_ref) − σ ≥ ρ − σ ≥ sub_down(ρ, σ). Correct. The guard `if not math.isfinite(shift) or
shift < 0` refuses a nan or negative shift; a nan would otherwise propagate into ρ and make the Temple
comparison `theta < rho` false, so the refusal is belt-and-braces but correct.

(ii) The `matrix_sha256` comparison identifies the certificate's operator with the record's. The document's
"What is not claimed" item states that `matrix_sha256` hashes the *summed* matrix, and that `certify()` sums
its private copy when it makes it. So a matrix with repeated entries hashes the same from either entry point,
and the comparison is between two summed matrices — precisely the matrices whose moduli `abs_up` bounds.
Without the round-17c change, a certificate of a *different* matrix (or of a sector block of the same spec)
could supply ρ, and the Temple bound would use a λ₂ of the wrong operator; with it, the identity of the
operator is pinned by the same hash that pins the matrix the moduli refer to. This is consistent with the
chain of C1–C2 and strengthens it: the hash and the moduli refer to the same object by construction.

Hypotheses used and not stated: **H-shift** ("`model_shift` in the S2 evidence is the σ with H_ref = H_spec +
σ·I, and the radii referring to 'declared model (spec)' means the enclosures bound eigenvalues of H_spec"),
and **H-hash** ("`matrix_sha256` is collision-free for the matrices in play"). Neither is this document's to
prove; both are needed for (i) and (ii).

### Findings

**F1 (R1 — `tocsr()` before the widening in `abs_up`).** In `abs_up` the format normalisation
`if A.format not in ("csr","csc","bsr","coo","dia"): A = A.tocsr()` runs *before* `needs_summing` and before
the widening. For a LIL or DOK matrix this is harmless (one value per position, so the conversion sums
nothing). But the guard list omits formats that scipy can produce with repeated entries and that are not in
the list — there are none in SciPy 1.17.1 (lil, dok hold one value per position; the other five formats are in
the list), so no instance exists today. The sentence as corrected says "a narrower sparse matrix with repeated
entries"; for every such matrix in a format SciPy supports, the widening does precede the summation.
Counterexample: none. Remark only: the code's correctness here rests on a property of the SciPy format set
(no non-listed format carries repeated entries), which the document does not state. If a future format did,
`tocsr()` would sum in the narrower precision before `is_narrow_float` is ever consulted. A one-line
reordering (`A = binary64(A, ...) if is_narrow_float(A.dtype) else A` before the format test) would remove the
dependence.

**F2 (R2 — the canonical flag across the conversion).** `summed` is called on `binary64(A, ...)` and
re-evaluates `needs_summing` on it. If `_sparse_binary64` were to set `has_canonical_format = True` on a
non-canonical input, `summed` would return the matrix unsummed and the moduli would be those of the *stored*
narrow-converted entries, not of the summed ones — the very failure the sentence denies. `_sparse_binary64` is
not quoted, so this leg cannot close it. It is checkable by computation; the exact instance to run:
`A = scipy.sparse.coo_matrix((np.array([2**24, -(2**24)+2], dtype=np.float32), (np.array([0,0]),
np.array([1,1]))), shape=(2,2))` — `A.has_canonical_format` is False, the two stored float32 values at (0,1)
are 16777216.0 and −16777214.0, exact in float32 and in binary64, and their exact sum is 2.0. Then
`certify_ed.precision.needs_summing(certify_ed.precision.binary64(A, "t"))` must be `True`, and
`certify_ed.fp.abs_up(A).toarray()[0,1]` must equal 2.0 (not 16777216.0, and not a float32-summed value).
Counterexample: none found in the quoted code; the check is listed because the decisive function is not given.

**F3 (the two sets of line numbers in section 3 overlap).** The table keeps the numbers of branch
`fix/upper-moduli` and the new prose gives those of the evidence commit, and the two sets collide on concrete
lines: the table's `modulus_up` row says 191–242 while the new prose puts `_SMALLEST_NORMAL, _SAFE_LO,
_SAFE_HI, _CHUNK` at 242–244; the table's `_modulus_up_block` row says 248–266 while the prose puts
`_modulus_up_scaled` at 247–264. A reader who takes both as describing one file reads a contradiction. The
`abs_up` row (370–397) is the single row that carries the evidence commit's numbers, and the prose says so.
Counterexample: none (no mathematical claim depends on it). Suggested wording: "the table's numbers are those
of `fix/upper-moduli` except the `abs_up` row; at the evidence commit the functions are at …".

**F4 (H-conv and H-sum are used and not stated by the corrected sentence).** The sentence asserts that
`abs_up` "converts such a matrix exactly to binary64 first". The exactness of `precision.binary64` on float16,
float32 and complex64 data, and the fact that `precision.summed` forms the correctly rounded exact sum in
binary64, are the two hypotheses on which the whole claim rests. Both are asserted elsewhere in the document
(the Inputs clause says complex64 components "are widened to binary64 exactly"; the "What is not claimed"
duplicate-entries item says the summed entry is "the correctly rounded exact sum of the stored entries"), so
the document does carry them, but the corrected sentence does not point at them and the helpers it names are
not given specifications in section 3 (the table gives one-line glosses: "is the data narrower than binary64",
"the exact conversion", "repeated or unsorted indices", "the summed copy"). "The exact conversion" is close to
a specification; the other three are descriptions of intent. Counterexample: none. The gloss of
`precision.binary64` should read "the exact conversion of float16, float32 and complex64 data to binary64
(value-preserving; the pattern unchanged)" so that C1 can be read off section 3.

**F5 (`certified_sweep`: the exact spacing differs from `fl` of the difference — exact instance).** Take
couplings `cs = [0.1, 0.3]`. As binary64, c₀ = 3602879701896397/2⁵⁵ and c₁ = 5404319552844595/2⁵⁴ =
10808639105689190/2⁵⁵. The exact spacing is c₁ − c₀ = 7205759403792793/2⁵⁵, while
`fl(c₁ − c₀) = 0.19999999999999998` = 7205759403792793/2⁵⁵ — these agree here. A spacing where they differ:
`cs = [1.0, 1.0 + 2**-52 + 2**-105]` is not representable; use instead c₀ = 2⁻¹⁰⁷⁴ and c₁ = 1.0. Then
c₁ − c₀ = 1 − 2⁻¹⁰⁷⁴ exactly, which is not a binary64 number (it lies strictly between 1 − 2⁻⁵³ and 1), and
`fl(c₁ − c₀) = 1.0` by round to nearest. So `Fraction(1.0) - Fraction(5e-324)` =
`Fraction(2**1074 - 1, 2**1074)` while the old code passed `1.0`. With this pair the old `matrix_affinity_defect`
bounded ‖H_b − H_a − 1.0·H1‖₂ and the record declared the family at spacing 1 − 2⁻¹⁰⁷⁴; the new code bounds
the declared quantity and adds `err·‖H1‖_∞` with `err = 2⁻¹⁰⁷⁴`. The change is a correction of a real
mismatch, not cosmetic. (A less extreme instance: c₀ = 1.0, c₁ = 3.0000000000000004 = 3 + 2⁻⁵¹; the exact
spacing is 2 + 2⁻⁵¹, which *is* binary64, so err = 0 there — the mismatch needs a spacing whose exact value
has more than 53 significant bits, which requires the two couplings to have very different exponents, as
above.) Counterexample to the new code: none.

**F6 (`matrix_affinity_defect`: `inf_norm_upper(H1)` versus `inf_norm_upper(abs_up(H1))`).** The new term uses
`inf_norm_upper(H1)` directly on the (possibly complex) matrix. Section 3 lists `fp.inf_norm_upper` under
"row sums of |A|", direction "upper", i.e. the function takes the moduli itself and must therefore use
`abs_up`/`modulus_up` internally for complex data. Under that specification the call is correct. The function
body is not quoted here, so the leg cannot confirm it; the exact instance to run:
`H1 = scipy.sparse.csr_matrix(np.array([[0, 3+4j],[3-4j, 0]]))` — `certify_ed.fp.inf_norm_upper(H1)` must be
≥ 5 (and in fact ≥ 5 by Lemma M (i) applied to 3+4j, whose modulus is exactly 5 so that
`modulus_up(3+4j) = 5·(1+8u)` rounded, i.e. 5.000000000000001 or 5.000000000000002). If instead
`inf_norm_upper` summed the raw complex values it would return a complex or a wrong real number. Counterexample:
none. Remark only.

**F7 (the finiteness hypothesis of the corollary is not discharged inside `matrix_affinity_defect`).** The
corollary requires the moduli to be *finite* binary64 numbers. `abs_up` can return ∞ (Lemma M (iii): an entry
within a relative 12u of Ω), and the scaling by `g3*(1+4u)` or the product `abs(dc)*abs_up(H1)` can overflow a
finite modulus to ∞. The function then returns a non-finite bound, which "Risks and limits" says it does, and
the caller must treat it as no bound. The round-17c edit adds one more overflow path: `mul_up(upper_float(err)
[0], inf_norm_upper(H1))` overflows when `err·‖H1‖_∞` exceeds Ω — possible with a huge `H1` and an `err` near
2⁻¹⁰⁷⁴·… no: `err < ulp(dcf)/2 ≤ 2⁻⁵³|dcf|`, so `err` is tiny relative to `dc` but can still be large in
absolute terms when `dc` is huge (e.g. `dc` = Fraction(2**1000) + Fraction(1,3) gives err = 1/3 and a product
that overflows for ‖H1‖_∞ > 3Ω). The result is then ∞ and the existing rule applies. Exact instance:
`dc = Fraction(2**1000*3 + 1, 3)`, `H1 = csr_matrix([[1e308]])` (Hermitian, binary64) — `err = Fraction(1,3)`,
`err·‖H1‖_∞ = 3.33e307`, finite, so this one does *not* overflow; to overflow take `H1 = csr_matrix([[1e308]])`
and `dc = Fraction(2**1000*10 + 9, 10)` giving `err = 0.9` and `0.9·1e308` finite again. In fact
`err < 1` is not forced: `err = |dc − fl(dc)|` can be as large as `ulp(dc)/2`, which for `dc ≈ 2¹⁰⁰⁰` is
≈ 2⁹⁴⁷. With `H1 = csr_matrix([[1e308]])` and `dc = Fraction(2**1000) + Fraction(2**946)` (so
`fl(dc) = 2**1000` and `err = 2**946`), `err·‖H1‖_∞ ≈ 2⁹⁴⁶·10³⁰⁸ ≫ Ω`, and the bound is ∞. That is the
documented non-finite outcome, not a violation. Counterexample: none.

**F8 (H-canon is a SciPy property, not a theorem of the document).** C4(c) uses that `(Hb - Ha - dc*H1).tocsr()`
is canonical. SciPy's CSR arithmetic kernels produce sorted, duplicate-free output, so `abs_up`'s
`needs_summing` test returns False and no second summation occurs. If a future SciPy returned a non-canonical
result, `abs_up` would call `summed` on it; the operands are binary64, so `summed` would be a value-preserving
regrouping (`fl` of a sum of already-distinct positions is the identity) and no bound would change. Hence the
dependence is benign. Counterexample: none.

**F9 (`certified_sweep`: what `couplings` may contain).** `Fraction(cs[i+1]) - Fraction(cs[i])` needs each
`cs[i]` to be a type `Fraction` accepts exactly. `Fraction` accepts `int`, `float`, `Fraction`, `Decimal`,
and numeric strings; it raises `TypeError` for `numpy.float64` on Python 3.11 with Fraction's
`__new__` unless the value exposes `as_integer_ratio` (`numpy.float64` does since NumPy 1.25, so
`Fraction(np.float64(0.1))` succeeds on NumPy 2.4.4 and is exact). The document states nothing about the
type of `couplings`. Exact instance that would fail: `couplings = [Decimal("0.1"), Decimal("0.3")]` is
accepted by `Fraction` and *exact*, but `cs` is also written into the record as `"couplings": cs` and compared
with floats elsewhere; `couplings = ["0.1", "0.3"]` is accepted by `Fraction` and would silently produce an
exact decimal spacing while the rest of the sweep treats the entries as floats. Neither is a violation of a
bound of this document. Counterexample: none.

**F10 (`gap_from_certificate`: no modulus, no corollary use).** The changed region of `variational.py` contains
no call of `abs_up`, `modulus_up` or `inf_norm_upper`, and uses no bound of the corollary. Its one
floating-point operation of interest, `sub_down(rho, shift)`, rounds in the safe direction for a lower bound
on λ₂. Counterexample: none.

**F11 (the `operator is None` refusal reaches `_temple`'s other callers).** `_temple`'s new parameter has
default `None`, and `gap_from_certificate` refuses when `operator is None`. Any caller of
`gap_from_certificate` outside `certify_variational` that does not pass an operator now gets `ok=False` with
reason "no operator to compare the certificate's operator with", where before it could get a ρ. This is a
tightening (a bound that was accepted is now refused), so no certified statement becomes weaker in the unsafe
direction. It does mean a previously CERTIFIED V3 can become INCONCLUSIVE; the document under re-derivation
does not record V3 statuses, so nothing here contradicts it. Counterexample: none.

### Verdict

- **C1, the corrected sentence (`abs_up` converts a narrower sparse matrix exactly to binary64 before summing):**
  AGREES-WITH-REMARKS — established from the quoted code for every SciPy sparse format that can carry repeated
  entries, under H-conv (`precision.binary64` exact and pattern-preserving on float16/float32/complex64) and
  H-sum (`precision.summed` forms the correctly rounded binary64 sum). Remarks F1 (the `tocsr()` normalisation
  precedes the widening; harmless for today's format set, not stated as a hypothesis), F2 (the canonical flag
  across the conversion is not closed by the quoted code; exact instance given), F4 (H-conv and H-sum are used
  and not pointed at by the sentence).
- **C2, the role of the four helpers for Lemma M and its corollary:** AGREES — `is_narrow_float` selects exactly
  the dtypes that are both narrow and exactly embeddable, `binary64` widens exactly, `needs_summing` is the same
  predicate `summed` uses, `summed` forms the binary64 sums; the chain delivers the binary64-component
  hypothesis of Lemma M and the binary64 half of the corollary's "finite binary64 numbers", and makes the
  bounded matrix independent of the input's narrower format. The corollary's finiteness hypothesis is left to
  the caller, as the document already says.
- **C3, the historical line numbers:** AGREES-WITH-REMARKS — a bibliographic claim, no bound depends on it; the
  `abs_up` range 370–397 matches the quoted code. Remark F3 (the table's numbers and the new prose's numbers
  overlap on concrete lines and should be separated in the wording).
- **C4, `sweep.matrix_affinity_defect`:** AGREES-WITH-REMARKS — the four `abs_up` calls still see canonical
  binary64 CSR matrices (the `binary64`→`summed`→`csr_matrix` order is preserved by the edit), so the
  corollary's hypotheses are met exactly as before; the new exact-Hermiticity check supplies the ‖·‖₂ ≤ ‖·‖_∞
  step the bound already used; the new term `add_up(bound, mul_up(upper_float(err)[0], inf_norm_upper(H1)))`
  bounds |dc − fl(dc)|·‖H1‖₂ upward, every rounding outward, and is added only when err ≠ 0. Remarks F6
  (`inf_norm_upper(H1)` on complex data relies on section 3's "row sums of |A|" specification; exact instance
  given), F7 (a new overflow path, which lands in the documented non-finite outcome; exact instance given),
  F8 (H-canon).
- **C5, `sweep.certified_sweep` (exact spacing):** AGREES — the exact dyadic spacing replaces `fl` of the
  difference, which is the quantity the record's family declares; no `abs_up`/`modulus_up` call is added or
  removed, and the scalar is reduced to a binary64 float before any matrix arithmetic, so every hypothesis
  checked in C4 is preserved. Remark F9 (the admissible types of `couplings` are not stated).
- **C6, `variational.certify_variational` passing the operator entry to `_temple`:** AGREES-WITH-REMARKS —
  the changed region takes no modulus and uses no bound of the corollary, so the question the round poses has
  the answer "no such call"; the one arithmetic step, `sub_down(rho, shift)`, rounds in the safe direction for
  a lower bound on λ₂, and the `matrix_sha256` comparison pins the same summed matrix whose moduli `abs_up`
  bounds. Remarks: H-shift and H-hash are borrowed from other documents; F11 (a tightening that can turn a V3
  from CERTIFIED to INCONCLUSIVE).

**Verdict: AGREES-WITH-REMARKS — every changed part is established under the hypotheses named (H-conv, H-sum, H-upper, H-mulup, H-canon, H-dyadic, H-shift, H-hash); no bound is below the exact quantity and no rounding is in the unsafe direction; the remarks concern the unstated exactness hypotheses of the two precision helpers, the `tocsr()` normalisation that precedes the widening, the overlapping line-number sets of section 3, and one computational check (F2) that the quoted code does not close.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. For this document section 2 was seen before the statement had been derived, so this is a check of every step and not a blind derivation.

Checked: (1-u)^3(1+8u) >= 1+4u, upper factor 1+11u+O(u^2), the scaled branch and its upward step, the zero, inf and nan rules, the corollary with d1+d2+1 at a product. The code follows it. Document unchanged, code changed in comments only; no new test. No findings.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES |
| 8ba080c | AGREES |
| 9941aa8 | AGREES |
| c40ae55 | AGREES |
| ab7d1d7 | AGREES |

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

Carried over; only two probe constants, which no bound contains, were added to the list.

| content of commit | verdict |
|---|---|
| 63d4826 | AGREES |
| 33c1719 | AGREES |
| d854f86 | AGREES |
