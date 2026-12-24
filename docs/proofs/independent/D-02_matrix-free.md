# Independent re-derivation: D-02 (matrix-free residual bounds from the spec)

Independent re-derivation (rules D-12/D-59; not a human check). Written from sections 1 and 3 of `docs/proofs/D-02_matrix-free.md`
and the code (`certify_ed/matrixfree.py`, `construct._apply_string`, `construct.SpecOperator._apply`,
`localops.LocalSpace.shift_components/matrix`, `enclosure.OperatorAdapter.__init__` 89–131, `enclosure._rounding_bound`
295–311) before section 2 was read. Theorem 1-fl (`thm1_fp-accounting.md`, re-derived in the first track) is used as a
black box: it needs, for the operator at hand, (i) an entrywise bound |fl(Hx)_i − (H x)_i| ≤ γ_W (|H|_abs|x|)_i with
`gamma_dot(width + 2)` ≥ γ_W, and (ii) a computed second pass fl(|H|_abs|x|)_i ≥ (|H|_abs|x|)_i (1 − γ_{width+1}).

## Setting

Spec with N sites, local dimension q, couplings (c, sites) grouped in terms t with strings o_{t,1} ⋯ o_{t,L_t};
T = `spec.n_terms` = total number of couplings; L = max_t L_t. For a letter o, `shift_components(o)` returns pairs
(δ, a) with a[k] = ⟨k + δ|o|k⟩ as stored binary64 complex numbers; the exact components have â[k] with the same
sparsity pattern. A monomial of a coupling is a choice of one component per letter. `_apply_string` (construct.py
144–171) processes one monomial per pass: starting from amp = c (exact), for the letters from right to left it reads
the source digit, multiplies amp by the stored amplitude a[digit] (and by the Jordan–Wigner sign ±1 where the letter
is a fermion ladder), and shifts the digit; states for which some digit leaves [0, q) or some amplitude is zero are
masked out (`ok`). `_apply` (matrixfree.py 157–190) then forms contrib = a · x[src] (or |a| · |x[src]| for the
absolute pass) and does `y[rr] += contrib`.

**Hypotheses.** (S) standard model fl(a ∘ b) = (a ∘ b)(1 + δ), |δ| ≤ u, for +, −, ×, ÷, √ with normal results (no
underflow; this is the same hypothesis as for the stored-matrix path). (X) x finite. (C) every coupling c is taken as
stored (exact by definition of H_spec). (A) the stored amplitude of an *exact* letter equals the exact amplitude; the
stored amplitude of an *inexact* letter is the correctly rounded exact value: a[k] = â[k](1 + ε), |ε| ≤ u. (M) the
complex modulus |z| = `np.abs(z)` satisfies |fl(|z|) − |z|| ≤ h u |z| for a small integer h (library `hypot`; h = 3
if it is evaluated as a rounded square root of a rounded sum of two rounded squares, h = 2 for a 1-ulp `hypot`, h = 1
if correctly rounded); the modulus of a real number or of a purely imaginary number is exact (`hypot(x, ±0)` = |x|).

(A) is what `_exact_components` decides: it compares, in rational arithmetic, the square of the stored modulus with
the exact S(S + 1) − m(m ± 1) (times the convention scale) or with the boson level k, so "exact letter" means
*every* stored nonzero amplitude equals its exact value; for an inexact letter each stored amplitude comes from one
correctly rounded `np.sqrt` of an exactly representable argument (S(S + 1) − m(m ± 1) with S ≤ 7/2 and |m| ≤ S, or
k + 1 ≤ q) times exact powers of two, hence one rounding (`shift_components`, localops.py 165–200). The phases are
exact (real for z, ±, x, bosons, fermions; ±i/2 times a real for y).

## Lemma A (one pass, one rounded addition per contribution)

A monomial shifts every digit by a fixed amount (shifts on a repeated site add), so it is a translation of the
digit vector on the states it does not mask out: injective. Hence within one pass the targets `rr` are distinct and
`y[rr] += contrib` performs exactly one rounded addition per target; over all passes the output entry y_i is the
recursive floating-point sum of its w_i contributions in pass order, the first addition (0 + contrib) being exact:
w_i − 1 roundings. For the restricted state set the same holds (`index_of` is injective; targets outside the set are
dropped, which is the restriction of H to the set).

## Lemma B (per-row count): w_i ≤ w_row := Σ_t Π_{l ≤ L_t} c(o_{t,l}) · #couplings(t)

Fix a coupling and an output state i with digits k_1 … k_N. A monomial contributes to i only if its target is i.
Read the string from the left (the last letter applied): its component (δ, a) must have output digit k_site and a
nonzero amplitude at the source digit k_site − δ; by definition of c(o) (`letter_counts`: the maximum over target
digits k of the number of components with 0 ≤ k − δ < q and a[k − δ] ≠ 0) there are at most c(o_{t,1}) such
components. Given it, the digit before this letter acted is determined (k_site − δ), and the next letter is in the
same situation — also when it acts on the same site (then the required output digit is k_site − δ instead of k_site).
So at most Π_l c(o_{t,l}) monomials of the coupling reach i, each from at most one source (Lemma A): at most
Π_l c(o_{t,l}) contributions per coupling, and w_i ≤ w_row after summing over couplings. (The code's `ok & (amp != 0)`
skips exactly the masked monomials and nothing else: a product of nonzero binary64 numbers is nonzero under (S).)

For q = 2 every letter has c(o) = 1 (each shift component has one valid source digit for a given target digit; for x
and y the two components have disjoint target digits), so w_row = T, and for a Pauli/fermion string every coupling
reaches every state exactly once with a nonzero amplitude: w_i = T — the bound is sharp (Lemma M2 of the statement).

## Lemma C (one contribution)

Let â := c Π_l â_l[k_l] · (JW sign) be the exact amplitude of a monomial on a given source state. The code's amp
after the L_t multiplications is a_c = c Π_l a_l[k_l] · (sign) with every multiplication `amp * factor` a complex
times a real or purely imaginary number (every stored component is real or purely imaginary, see (A); the JW sign
is an exact ±1 factor): NumPy's complex product (ac − bd, ad + bc) then has one exactly zero summand per component
and each component is rounded once, so |fl(z f) − z f| ≤ u |z f| (two independent relative roundings of the two
components give a relative error ≤ u in modulus). With (A), |a_c − â| ≤ ((1 + u)^{L_t + ρ_t} − 1)|â| where
ρ_t := #{l : o_{t,l} inexact} ≤ ρ: a_c = â (1 + θ_{L_t+ρ_t}).

contrib = fl(a_c · x_j): real data (a_c real, x real; `.real` of the complex product (a_c x_j, 0) is exact): one
rounding, so contrib = â x_j (1 + θ_{L_t+ρ_t+1}). Complex data: a full complex product, |fl(zw) − zw| ≤ √2 γ₂ |z||w|
(Higham Lemma 3.5) ≤ γ₃ |z||w|, so contrib = â x_j (1 + θ_{L_t+ρ_t+3}).

## Theorem D-02 (a)

By Lemma A, fl(Hx)_i = Σ_k contrib_k (1 + θ^{(k)}_{w_i−1}) (recursive summation, Higham eq. (3.4) with w_i − 1
roundings; for complex data each addition rounds both components, which is again a relative error ≤ u in modulus).
With Lemma C every term is â_k x_{j_k} (1 + θ_{w_i−1+L_t+ρ_t+1}) (real) or (1 + θ_{w_i−1+L_t+ρ_t+3}) (complex), hence

    |fl(Hx)_i − (H_spec x)_i| ≤ γ_{w_i+L+ρ} Σ_k |â_k| |x_{j_k}| = γ_{w_i+L+ρ} (|H_spec|_abs |x|)_i        (real),
    |fl(Hx)_i − (H_spec x)_i| ≤ γ_{w_i+L+ρ+2} (|H_spec|_abs |x|)_i                                       (complex),

where (|H_spec|_abs|x|)_i is, by definition, the sum of the moduli of the exact contributions (Appendix A). Since
w_i ≤ w_row (Lemma B) and γ is increasing: real γ_{w_row+L+ρ} ≤ γ_{W−1} ≤ γ_W with W = w_row + L + ρ + 1; complex
γ_{w_row+L+ρ+2} ≤ γ_{W} with W = w_row + 3L + ρ + 3 (margin 2L + 1). This is (a). The adapter sets width = W − 2
(`rounding_width`, matrixfree.py 126; `min` with the 3.1 count at enclosure.py 116 only lowers it when the 3.1 count
is smaller, which is itself a proven width) and `_rounding_bound` uses `gamma_dot(width + 2, cplx)` = γ_W (real) or
2γ_{W+4} ≥ γ_W (complex): requirement (i) of Theorem 1-fl holds with one count to spare for real data. ∎

## Lemma M3 (the second pass fl(|H|_abs |x|))

`_apply(x, absolute=True)`: contrib = fl(fl(|a_c|) · fl(|x_j|)), summed as in Lemma A. Shortfall factors: a_c carries
(1 − u)^{L_t+ρ_t} (Lemma C); fl(|a_c|) ≥ |a_c|(1 − u)^{h_a} with h_a = 0 for a real or purely imaginary a_c (real
data: a_c is real) and h_a ≤ h otherwise; fl(|x_j|) ≥ |x_j|(1 − u)^{h_x}, h_x = 0 for real x, ≤ h for complex x; the
product one rounding; the sum w_i − 1 roundings (non-negative terms: fl(Σ) ≥ Σ (1 − u)^{w_i−1}). Altogether

    fl(|H|_abs|x|)_i ≥ (|H_spec|_abs|x|)_i (1 − u)^{w_i + L + ρ + h_a + h_x} ≥ (|H_spec|_abs|x|)_i (1 − γ_{w_i+L+ρ+h_a+h_x}).

Requirement (ii) needs this exponent ≤ width + 1 = W − 1:

* real data, real x: w_i + L + ρ ≤ w_row + L + ρ = W − 1 — holds, with no count to spare (sharp for q = 2 specs);
* real data, complex x (`cplx` is then true in `_rounding_bound` but W is the real-data W): w_i + L + ρ + h ≤ W − 1
  requires h ≤ 0 — the real-data W does **not** cover the modulus of a complex x. Whether this case can occur depends
  on the callers (Theorem 1-fl is applied to Ritz vectors of a real operator, which are real); recorded as a remark
  to be settled against section 2 and the callers;
* complex data, real x: w_i + L + ρ + h ≤ w_row + 3L + ρ + 2 ⇔ h ≤ 2L + 2 — holds for every h ≤ 4;
* complex data, complex x: w_i + L + ρ + 2h ≤ w_row + 3L + ρ + 2 ⇔ h ≤ L + 1 — holds for all L ≥ 2 under the
  3-rounding model h = 3, and for L = 1 only if the library `hypot` is within 1 ulp (h ≤ 2). Under the 3-rounding
  model, a spec whose strings all have one letter (a pure field term with complex data) is two counts short in the
  second pass: γ_{W+1} would be needed where γ_{W−1} is used. This is the delicate point of the document (see the
  comparison below).

Given (i) and (ii), (b) is Theorem 1-fl for the exact spec operator H_spec: rel ≥ ‖H_spec x − μx‖/‖x‖ with no model
shift, because the stored-amplitude roundings are inside W (they are part of (a)), not a perturbation of the operator.

## Lemma N (spec norm bound)

Each coupling contributes c · (JW string) · o_1 ⊗ ⋯ ⊗ o_L (operators on repeated sites multiply): the JW string is a
diagonal unitary, ‖o ⊗ o′‖₂ = ‖o‖₂‖o′‖₂, ‖o o′‖₂ ≤ ‖o‖₂‖o′‖₂, and the triangle inequality gives
‖H_spec‖₂ ≤ Σ_t |c_t| Π_l ‖o_{t,l}‖₂. For any matrix ‖o‖₂² ≤ ‖o‖₁ ‖o‖_∞ (Hölder / Horn–Johnson Cor. 5.6.10 (?) —
‖o‖₂² = ρ(oᴴo) ≤ ‖oᴴo‖_∞ ≤ ‖oᴴ‖_∞‖o‖_∞ = ‖o‖₁‖o‖_∞). Hence ‖H_spec‖₂ ≤ N_spec. (Section 1 cites Cor. 5.6.10; the
identity used is the standard submultiplicativity bound, the corollary number is not checked here.)

Code (`local_norm_bound`, matrixfree.py 100–105): M = |`local.matrix(letter)`| with the *stored* (rounded) amplitudes:
|M_ij| ≥ |ô_ij|(1 − u) (y: hypot(0, a) exact). A letter has at most two nonzeros per row and per column (x, y) or one
(z, n, ±, fermion), so each row/column sum has at most one rounding: rows ≥ R(1 − u)², cols ≥ C(1 − u)², the product
(1 − u), the square root (1 − u)^{1/2}·… ≥ √(RC)(1 − u)^{3.5}, times (1 + 8u) with one rounding and `up` (×(1 + 8u)):
local_norm_bound ≥ √(RC)(1 − u)^{4.5}(1 + 8u)² ≥ √(RC) = √(‖ô‖₁‖ô‖_∞) ≥ ‖ô‖₂. The sum (128–135): per coupling
|c| = `abs(complex(c))` (h roundings), Π of L bounds (L − 1 roundings), one product, and T − 1 additions of
non-negative terms: shortfall ≤ γ_{T+L+h−1} ≤ γ_{T+L+2} for h ≤ 3; `_norm = up(s · (1 + γ_{T+L+2}))` with the
roundings of fl(1 + γ), of the product and of `up` absorbed by the (1 + 8u) guard of `up`. So `norm_bound()` ≥ N_spec.
The adapter's other bound, `up(max |H|_abs 1) (1 + γ_{W})` (enclosure.py 117–120): the row sums of |H|_abs are the
second pass with x = 1 (|x_j| = 1 exact, product by 1 exact): shortfall exponent w_i − 1 + L + ρ + h_a ≤ w_row + L +
ρ + 2 ≤ W for both data types — covered by γ_W with the fl roundings of `up` and (1 + γ) inside the guard. Both bounds
are upper bounds on ‖H_spec‖₂, so the minimum is one. ∎

## Code (current files)

* `matrixfree.py`: `_exact_components` 41–82 (rational exactness test per stored component), `letter_counts` 85–97
  (c(o)), `local_norm_bound` 100–105, `MatrixFreeOperator.__init__` 111–137 (exact_letters, max_len = L, rho,
  terms_per_row = w_row with the coupling multiplicity, W, rounding_width = max(1, W − 2), _norm), `_apply` 157–190
  (full-space index shortcut and `y[rr] += contrib`; `np.add.at` in `SpecOperator._apply` sums the same distinct
  targets, so both give the same bits).
* `enclosure.OperatorAdapter.__init__` 101–123: width = min(3.1 count, rounding_width); g_norm = γ_{width+2};
  _norm = min(row-sum bound, norm_bound()). `_rounding_bound` 295–311: gamma_dot(width + 2), gamma(width + 1), the
  (1 + 4u) factors of Theorem 1-fl.
* Section 3's table names functions, not line numbers; all named objects exist at the places above.

## Comparison with section 2 (read after the proof above)

Lemma M1/M2, Step 1, Step 2, Lemma N and the "why no model shift" paragraph agree with my Lemmas A–C, Theorem (a)
and Lemma N: same combinatorial count (including the repeated-site argument), same per-contribution accounting
(section 2 charges γ₃ per complex product in the amplitude chain where one rounding suffices — every stored component
is real or purely imaginary — which is conservative), same recursive-sum argument, same norm inequality. The
constants match: real W − 1 suffices for (a) with one count of slack, complex `gamma_dot` = 2γ_{W+4} ≥ γ_W.

**Verdict: GAP** (Lemma M3; statement (b) unaffected).

1. *Lemma M3 omits the rounding of |x_j| for a complex vector.* The text counts "the moduli of real amplitudes are
   exact; of complex ones one rounding each (hypot) … then the product with |x_j| and the ≤ w_row − 1 additions",
   i.e. it treats |x_j| as exact. For a complex spec the over-count 3L of Step 1 leaves 2L ≥ 2 spare counts and the
   conclusion (1 − γ_{W−1}) survives (my Lemma M3, with h ≤ L + 1). For a **real spec applied to complex-typed
   vectors** — reachable: `certify.py:893–898` uses `claim.eigenvectors` with the producer's dtype, and
   `_rounding_bound` then takes the complex branch (`cplx = adapter.complex or np.iscomplexobj(X)`) — the second
   pass carries w_i + L + ρ + h_x roundings against a budget of W − 1 = w_row + L + ρ: one count short under the
   one-rounding modulus model, two under a 1-ulp `hypot`. So the inequality claimed in Lemma M3,
   fl(|H|_abs|x|)_i ≥ (|H_spec|_abs|x|)_i (1 − γ_{W−1}) and hence `absHX_up_i` ≥ (|H_spec|_abs|x|)_i, is not
   established in that case. This is the same structure as the (S2) gap recorded for `thm1_fp-accounting.md`
   (complex moduli outside the budget), transplanted to the matrix-free width. **(b) is unaffected**: in the complex
   branch `_rounding_bound` uses g = 2γ_{W+4} ≥ 2γ_W, and a shortfall of a few u in `absHX_up` is absorbed by the
   factor 2 exactly as in Step 3 of Theorem 1-fl.
2. *The modulus model is not stated and, as a one-rounding model, not met on this platform.* Section 1's error
   model covers `amp * factor`, `a * x[src]` and `y[rr] += contrib`, not `np.abs` of a complex number, which Lemma M3
   needs ("one rounding each (hypot)"). NumPy evaluates |z| with the C library `hypot`; my adversarial script
   measures its relative error on 140 000 arguments on this host (Windows, NumPy's complex `absolute`): maximum
   1.88u (seed 107; 1.84u with seed 1) — larger than one rounding (≤ u), within 1 ulp (≤ 2u) and within the three-rounding model (≤ 3u) used by
   `D-01_sparse-residual.md`. A hypothesis of the form |fl(|z|) − |z|| ≤ h u |z| with h ≥ 2 must therefore be
   stated, and the counts of Lemma M3 (and of the adapter row-sum norm bound, which has the room: exponent
   ≤ w_row + L + ρ + h ≤ W for h ≤ 2 real, h ≤ 2L + 2 complex) redone with it. With h = 2 the complex-spec case
   still holds (h ≤ L + 1 for L ≥ 1), the real-spec/complex-x case is two counts short.
3. *Lemma N, code.* Section 2 says `local_norm_bound` evaluates √(‖o‖₁‖o‖_∞) "on the moduli of the exact local
   matrix": it uses `local.matrix(letter)`, whose amplitudes are the stored (rounded) square roots; the shortfall
   (≤ 5.5u by my accounting, since every letter has at most two nonzeros per row and column) is covered by the
   (1 + 8u)² guard. The `norm_bound()` sum: with |c| from `abs(complex(c))` at h = 2 the roundings are
   T + L + 2 ≤ the γ index used; fine, but the text's "≤ T + L + 1 roundings" assumes h = 1.
4. *Section 1's W for complex data* (w_row + 3L + ρ + 3) is larger than needed for (a) by 2L + 1 (my Theorem (a):
   γ_{w_row+L+ρ+2} suffices). Harmless; it is this slack that saves Lemma M3 for complex specs.

Code mapping (step 3 of the protocol): section 3 names functions rather than lines; all exist as described
(`letter_counts`, `_exact_components`, `rho`, `terms_per_row`, `W`, `rounding_width`, `_apply`,
`OperatorAdapter.__init__` width/g_norm/min with `norm_bound()`, `_rounding_bound` gamma_dot(w + 2)/gamma(w + 1),
`local_norm_bound`, `amplitude_hypothesis`, `check_model_fidelity` matrix-free branch at `certify.py:433–446`).
Rounding directions: all inflations upward (`up`, (1 + γ), (1 + 8u)); `rounding_width` = max(1, W − 2) is an
integer; the `min` with the 3.1 count takes the smaller of two proven widths. No code change on this branch: the
correction is at proof/statement level, with the alternative code change (looser bound) recorded in VERDICTS.md.

## Runs

* `python docs/proofs/verify_D-02.py --cases 40 --seed 13` (reduced; default 150 cases): 72 random + 18 adversarial
  cases, 0 skipped, 0 violations.
* `python docs/proofs/independent/adversarial_D-02_matrix-free.py --cases 40 --seed 107`: 0 violations; Lemma M3 as
  stated held in all 43 (real spec, complex x) cases tried — the gap is in the proof, not (yet) exhibited numerically;
  `hypot` maximum relative error 1.88u (exact
  H_spec built independently as sparse mp operator products with explicit Jordan–Wigner strings; (a) entrywise for
  random, wide-range, near-eigenvector and tiny-imaginary-part vectors; Lemma M1 counts; (b) end-to-end radius for
  Ritz pairs, perturbed pairs and complex-typed vectors of a real spec; Lemma M3 as stated per family; Lemma N
  against mp spectral norms; exact-letter decisions; `hypot` accuracy).

## Re-derivation of the completion (2026-12-08)

Not a human check. Written from the current statement and the code of branch docs/d62-proofs only; the author's
completed proof not read; the comparison follows below once written.

### Proofs

**Lemma M3 — what has to be shown.** The second pass is `abs_matvec` = `_apply(·, absolute=True)`
(matrixfree.py 157–190). For each monomial it forms `modulus_up(a) * modulus_up(x[src])` (182–184) and
accumulates `y[rr] += contrib` (189), one rounded addition per target entry. The claim is that the resulting
`absHX_up_i`, after the division by (1 − γ_{W−1}) in `_rounding_bound` (enclosure.py 414, 422, with
`adapter.width = W − 2` so that `gamma(width + 1)` = γ_{W−1} real, `gamma(width + 3)` = γ_{W+1} complex), is
≥ (|H_spec|_abs |x|)_i.

**The count.** Fix i. The monomials that land on i number at most w_row ≤ W − L − ρ − 1 (real) by Lemma M1.
Each contribution is one product m_a · m_j of two non-negative stored numbers, and they are accumulated by at
most w_row rounded additions (the `+=` at line 189 — note that across monomial passes the same target can be hit
repeatedly, one rounding each, which is exactly the w_row count). So the tree of Lemma M's corollary has depth
d ≤ w_row + 1 ≤ W − 1 along every root-to-leaf path (one product, then at most w_row additions; the first
addition into a zero entry is exact but I do not use that). The corollary gives

    absHX_up_i ≥ (1 − γ_{w_row+1}) Σ_monomials m_a m_j ≥ (1 − γ_{W−1}) Σ |â_mono| |x_j| = (1 − γ_{W−1})
    (|H_spec|_abs|x|)_i,

where the middle inequality is **Lemma M (i) applied twice**: m_a ≥ |a| ≥ |â| fails in general — the stored a is
the *rounded* amplitude, and modulus_up(a) ≥ |a| but |a| may be **below** |â| by one rounding. This is the first
real content: the exact amplitude â can exceed the stored a. For a letter whose amplitudes are inexact (ρ counts
them) |a| ≥ |â|(1 − u) per rounded amplitude, so Π_l m_{a,l} ≥ Π_l |â_l|(1 − u)^ρ ≥ |â_mono|(1 − ρu), and the
coupling c_t is taken exactly. The ρ in W absorbs exactly this: (1 − γ_{w_row+1})(1 − ρu) ≥ 1 − γ_{w_row+1+ρ}.
With L further counts for the L products inside the monomial amplitude (`amp = amp * factor` in `_apply_string`,
one rounding each, the same direction) the real W = w_row + L + ρ + 1 gives

    absHX_up_i ≥ (1 − γ_{W−1}) (|H_spec|_abs |x|)_i,   real spec, real x.

**The four type combinations.** Write W_real := w_row + L + ρ + 1, W_cplx := w_row + 3L + ρ + 3 (line 125), and
note `cplx` at line 123 is `self.dtype == np.complex128`, the **operator's** dtype — *not* the vector's.

(a) *real spec, real x.* As above; `_rounding_bound`'s `cplx` (enclosure.py 408) is False, gw = γ_{W−1}. Holds.

(b) *complex spec, complex x.* W = W_cplx and gw = γ_{W+1} (enclosure 414, cplx True). The modulus of a complex
product costs the corollary nothing (moduli are upper bounds); the 3L counts cover the complex amplitude
products inside `_apply_string` (four real products, two additions, γ_3 each in modulus), the +3 the final
product with x_j and the complex accumulation. Since W_cplx − 1 ≥ W_real − 1 and the code uses γ_{W+1}, the
bound holds a fortiori. Holds.

(c) *complex spec, real x.* `self.dtype` is complex128, so W = W_cplx; `_rounding_bound`'s cplx is True
(adapter.complex True), gw = γ_{W+1}. Holds a fortiori as in (b).

(d) **real spec, complex-typed x — the earlier finding.** `self.dtype` is float64, so line 125 gives
W = W_real = w_row + L + ρ + 1 and `rounding_width` = W − 2. But in `_rounding_bound`, line 408 sets
`cplx = adapter.complex or np.iscomplexobj(X)` = **True** (the vector is complex), so line 414 uses
gw = γ(width + 3) = γ_{W+1}, **not** γ_{W−1}. That is the resolution: the earlier finding said the second pass
is "1–2 counts short" because it compared against γ_{W−1}; with a complex x the code charges γ_{W+1}, two counts
more. What does the second pass actually cost in case (d)? `modulus_up(x[src])` is an upper bound on |x_j|
(Lemma M (i)) — a complex modulus costs the corollary **nothing**, by the same argument as in thm1 (S2). The
products m_a·m_j are real (both operands are float64 after modulus_up, out_dtype float64 at line 161 since
`absolute` is True), so the tree is the real one of depth w_row + 1, amplitudes rounded ρ times, L products:
depth ≤ W_real − 1 = W − 1 ≤ W + 1. Hence absHX_up_i ≥ (1 − γ_{W+1})(|H_spec|_abs|x|)_i, which is what the code
divides by. **Case (d) holds with two counts of slack.** The earlier GAP is resolved by the combination of
(i) the moduli being upper bounds (no count for the complex modulus of x_j) and (ii) line 408 reading the
vector's type, so that the divisor is γ_{W+1} and not γ_{W−1}.

**The depth of the corollary's tree, stated carefully.** The corollary needs "every path from root to leaf
passes at most d operations". A target entry i receives contributions from distinct monomial passes; within a
pass the targets are distinct (line 156's comment) so each pass contributes at most once per entry, and across
passes the accumulation is a left-to-right chain of at most w_row additions. A leaf (one m_a m_j product) is at
depth ≤ 1 + (number of additions above it) ≤ 1 + w_row. Together with the L amplitude products and ρ rounded
amplitudes inside m_a, d ≤ w_row + L + ρ + 1 = W_real. The code's divisor is γ_{W−1} (real) — **one short of
W_real** if one counts the chain as w_row additions rather than w_row − 1. The first addition is into
`y[rr]` which is exactly 0 at that point (line 162 zeroes y), and adding to an exact zero is exact: so the
number of *inexact* additions on any path is ≤ w_row − 1 and d ≤ w_row + L + ρ = W_real − 1. The bound
(1 − γ_{W−1}) is therefore exactly met, with no slack, in case (a). **This is the tight case** and the one the
adversarial script must probe.

**Lemma N and the widths** are unchanged by the completion; `local_norm_bound` (100–105) applies `up` and an
extra (1 + 8u), and line 135 adds γ_{n_terms+L+2} — all upward.

### Code

| step | code | check |
|---|---|---|
| W, real/complex | matrixfree.py 123–125 | `cplx` is the **operator's** dtype only; case (d) uses W_real |
| `rounding_width` | 126 | W − 2, floored at 1 |
| adapter picks the smaller width | enclosure.py 132–135 | min(3.1 width, W − 2) |
| second pass, moduli | matrixfree.py 182–184 | `modulus_up(a)`, `modulus_up(x[src])` — upper bounds (Lemma M (i)) |
| accumulation | 189 (`y[rr] += contrib`) | one rounded addition per target, first one into exact 0 |
| out dtype of the second pass | 161 | float64 whenever `absolute` — the tree is real in all four cases |
| the divisor | enclosure.py 414 | γ_{W+1} when the operator **or** the vector is complex; γ_{W−1} otherwise |
| the division | 422 | `E /= (1.0 - gw)` |
| ρ, w_row, L | 120, 122, 118 | exact combinatorics, no floating point |

### Comparison with section 2 (read after the above)

The author's Lemma M3 and my four-case analysis agree on the mechanism and disagree on one count, in my favour
nowhere and in the author's favour once.

Agreement. Both take the moduli from `fp.modulus_up` (upper bounds, Lemma M (i), **no rounding charged** by the
corollary), both charge the amplitude roundings through ρ (the author: m(â) ≥ |c_t Π_l â_l|(1 − γ_{L_t+ρ}), real
spec, or (1 − γ_{3L_t+ρ}), complex spec), both charge L (real) or 3L (complex) for the amplitude products, and
both charge the ≤ w_row − 1 additions of non-negative terms. The author's total is m = w_row + L + ρ = W − 1
(real spec) and m = w_row + 3L + ρ = W − 3 (complex spec). My count was d ≤ w_row + L + ρ = W_real − 1 after the
"first addition into an exact zero" argument. **Same m.** The author reaches w_row − 1 additions directly, by
counting the additions of non-negative terms in a sum of w_row terms, without needing the exact-zero argument;
that is the cleaner route and it removes my Finding 2's dependence on line 162. I withdraw the dependence.

The real case. The author is explicit that the real division index equals m, so (Λ5) of the accounting document
— which delivers margin 1 + u — is **not** available, and proves instead

    (Λ5⁰)  (1 − γ_m)(1 − u)³(1 + 4u)/(1 − γ_m(1 − u)²) ≥ 1   for γ_m ≤ 1/4,

with the explicit expansion (P − 1)(1 − γ_m) − 2uγ_m + u²γ_m ≥ u(1 − 3γ_m) − 9u² > 0, P := (1 − u)³(1 + 4u).
This is the step my text called "exactly met, with no slack" and did not prove; (Λ5⁰) proves it, and shows the
margin is ≥ u(1 − 3γ_m) − 9u², i.e. positive but of order u, not of order one. So case (a) is established, and
my AGREES-WITH-REMARKS was right about the tightness and incomplete about the proof. The author names (Λ5⁰) as
the reason negative control NC1 of the accounting document behaves as it does, which matches the run below.

The complex cases. The author states that for complex data (a complex spec **or a complex-typed x**) the
divisor index exceeds m by at least 2 and (Λ5′) applies, giving margin 1 + u. That is my case (d) resolution in
one sentence: `_rounding_bound` reads `adapter.complex or np.iscomplexobj(X)` (enclosure.py 408) while
matrixfree.py 123 reads only the operator's dtype, so a real spec with complex x gets W = W_real and divisor
γ_{W+1} — two counts of slack. The author's phrasing "(a complex spec or a complex-typed x)" confirms the
asymmetry is deliberate, which my Finding 3 could only record as undocumented. Cases (b) and (c) hold a fortiori
in both accounts.

Lemma N. The author's proof (tensor-factor norms, ‖UA‖₂ = ‖A‖₂ for the Jordan–Wigner string, ‖o‖₂ ≤ √(‖o‖₁‖o‖_∞),
the (1 + γ_{T+L+2})(1 + 8u) guard on the sum) is consistent with what I recorded as "unchanged, all upward"; I
derived none of it independently and record agreement without an independent check.

Scope note. The author's "why no model shift" paragraph (matrix-free claims record `model_shift_bound = 0` with
the amplitude hypothesis named, because the amplitude roundings are re-incurred per product and counted in W by
the ρ term) is outside my re-derivation; I did not check S1/S3.

### Runs

D-02 Lemma M3, four type combinations, specs `heisenberg_chain(4,)` and `heisenberg_chain(3,)`: checked 15413,
observations 0, violations 0, exceptions 0. No case gave E_i below (|H_spec|_abs|x|)_i, including the real/real
family the script builds with equal-magnitude contributions to probe the tight case (a).

Negative controls.

- `m3_no_division` (the `E /= (1 − gw)` removed): detected 302 of 302, tightest true/bound = 1. The division is
  load-bearing; (Λ5⁰) has no room to spare without it, exactly as the author's expansion shows (the margin is
  u(1 − 3γ_m) − 9u², which the division supplies).
- `m3_width_minus_two` (the width reduced by one count): detected 0 of 0. **Informational on the complex
  branches, ill-posed on the real one.** On the complex branches the code divides by γ_{W+1} where the real tree
  needs γ_{W−1}: two counts of slack, so a one-count reduction still leaves a valid bound — nothing to detect,
  and the control is informational there. On the real branch a one-count reduction would take the divisor below
  γ_m, where (Λ5⁰) no longer closes and the variant *is* broken; but the run constructed no case for it ("0 of
  0"), so the control is not exercised, not refuted. The right fix is to split this control by type combination
  and to drive the real one with a w_row-term row whose contributions are equal in magnitude, which is where the
  margin u(1 − 3γ_m) is thinnest.

### Findings

1. **Case (d), real spec with complex-typed x — RESOLVED.** enclosure.py 408 reads the vector's type, so the
   divisor is γ_{W+1} against a real tree of depth W − 1: two counts of slack. The author states the same
   ("a complex spec or a complex-typed x" → (Λ5′)). Counterexample: none.
2. **Case (a) is tight, and (Λ5⁰) is the inequality that closes it.** My "first addition into an exact zero"
   argument is **not needed**: the author counts w_row − 1 additions directly for a sum of w_row non-negative
   terms. I withdraw the dependence on line 162. The margin is u(1 − 3γ_m) − 9u² > 0, positive but of order u.
   none.
3. **The `cplx` asymmetry between matrixfree.py 123 and enclosure.py 408 is deliberate**, per the author's
   parenthesis; my Finding 3 recorded it as undocumented in the statement, which remains true of the statement
   text. Observation. none.
4. **`rounding_width = max(1, W − 2)`** (line 126): for w_row = L = ρ = 0 the floor gives γ_2 ≥ γ_0 = 0. Safe.
   none.
5. **`m3_width_minus_two` detected nothing and was never exercised.** On the complex branches it is
   informational (two counts of slack). On the real branch the variant would be genuinely broken by (Λ5⁰), so
   the control is well-posed there but unexercised: a gap in the script, not in the statement. none.

### Verdict

- **Lemma M3, case (a) real spec / real x:** AGREES — the tightness is real and (Λ5⁰) closes it; my exact-zero
  argument is withdrawn as unnecessary.
- **Lemma M3, case (b) complex spec / complex x:** AGREES.
- **Lemma M3, case (c) complex spec / real x:** AGREES.
- **Lemma M3, case (d) real spec / complex x:** AGREES — the earlier GAP is **RESOLVED**.

**Verdict: Lemma M3 AGREES for all four type combinations; the earlier finding is RESOLVED.** UNVERIFIED (D-12)

## Re-derivation of the changes after the last re-derivation (content and mapped functions at 83b6907)

Not a human check. Written from the changed parts, the current section 1, section 3 and the code only; the author's
proof (section 2) not read; the comparison with it follows below once written. UNVERIFIED (D-12).

### Proofs

**The change.** The only change of this document since 036e388 is the last paragraph of the code mapping, which
names six items: `certify._builder_shift`, `construct._apply_string`, `fp.U`, `fp._GUARD`, `fp.abs_up`,
`fp.inf_norm_upper`. The changed part is the claim that Theorem D-02, Lemma N, Lemma M2 and the recorded hypotheses
rely on them. Each is checked below.

**`fp.U` (fp.py:34).** Used by Theorem D-02 (a) through γ_W = Wu/(1 − Wu), by the definition of W itself (the
counting of roundings is a counting of factors (1 + d), |d| ≤ u), by Lemma N's (1 + γ) factor, and by `_GUARD`.
Assumption: U = u = 2⁻⁵³ exactly, the binary64 unit roundoff of the error model named in section 1 ("Standard model
(Higham 2002, eq. 2.4)"). `2.0 ** -53` is an exact binary64 power of two; round to nearest with a 53-bit
significand gives relative error ≤ 2⁻⁵³. **Holds.**

**`fp._GUARD` (fp.py:35).** Used through `fp.up` by Lemma N (`norm_bound()`, the mapping's "upward (`up`,
(1 + γ))") and by `certify._builder_shift`'s return value. Assumption: one `up` absorbs at least the roundings its
call site does not count. 8U = 2⁻⁵⁰ is exact; 1.0 + 2⁻⁵⁰ needs 51 significand bits and is exact. So
_GUARD = 1 + 8u, and up(x) = fl(x(1 + 8u)) ≥ x(1 + 8u)(1 − u) > x(1 + 6.99u) for x ≥ 0 finite. The comment at
certify.py:443 claims "six roundings (product, sqrt, product, 1 − gamma, division, product) covered by
(1 + 4u)(1 + 8u) of up()". Check: six roundings contribute at most (1 + u)⁶ − 1 < 6.001u (for u = 2⁻⁵³,
(1 + u)⁶ = 1 + 6u + 15u² + … and 15u² < 10⁻³¹). The available slack is (1 + 4u)(1 + 8u)(1 − u) − 1 = 12u − u + O(u²)
= 11u + O(u²) > 6.001u. **The claim holds with ≈ 5u to spare.** But note the sqrt: `math.sqrt(row * col)` carries
*two* roundings in the argument sense — the product row·col (one) and the square root (one) — and the square root
*halves* the relative error of its argument, so the chain is even cheaper than counted. **Holds.** Hypothesis, not
stated: x ≥ 0 (up is a lower bound for negative x). At certify.py:444 the argument g·√(row·col)/(1 − γ_W)·(1 + 4u)
is a product of nonnegative quantities (g = γ_W > 0, row, col ≥ 0, 1 − γ_W > 0 since gamma would have raised
otherwise), so the hypothesis is met.

**`fp.abs_up` (fp.py:370–397).** Used by Theorem D-02's second pass — the mapping's "Correction (2026-11-18)" says
"Since 3.3.0.dev0 the passes take the moduli of complex amplitudes and of x_j from `fp.modulus_up`" and the last
paragraph names `fp.abs_up`, the sparse/array front end of `modulus_up` — and by Lemma N's `local_norm_bound`
("Lemma N's |c_t| and the moduli of `local_norm_bound` are upper bounds too, so Lemma N counts no rounding for
them"). Assumption: abs_up(A) ≥ |A| entrywise, exactly, with no rounding charged. Real floating data: line
385–386, `abs(A)` for sparse and `modulus_up` → `np.abs` for dense (line 397 → 296–298), both **exact** (a sign-bit
clear). ✓. Complex data: line 387, `modulus_up` on the data array, which by Lemma M of `fp_modulus-up.md` returns
m ≥ |z| with the (1 + 8u) factor covering its five roundings. ✓. Integer/boolean: lines 299–304, exact below 2⁵³
and stepped up at and above. ✓. **This is exactly what the Correction needs**: with h_a = h_x = 0, the second pass
charges no rounding for the moduli, because the moduli it uses are already upper bounds. The old code used
`numpy.abs` on complex data, whose error is not bounded (2.47u measured per the Correction), and that is precisely
the defect the Correction repairs. **Holds as assumed, and the Correction's claim "h_a = h_x = 0 for every family"
follows**: the second pass computes |H|_abs|x| from upper moduli, so each product of upper moduli is ≥ the product
of exact moduli, and the only roundings left are the w_row + L + ρ (real) or w_row + 3L + ρ + 2 (complex) of the
arithmetic, as Lemma M3 states. Lines 383–384 (summing a non-canonical sparse matrix) matter here only if a
spec-built matrix could carry repeated indices; the matrix-free path does not build a matrix at all, and the dense
path (line 397) has no such issue. ✓.

**`fp.inf_norm_upper` (fp.py:491–508).** Used by Lemma N: `OperatorAdapter` "keeps min(`norm_bound()`, row-sum
bound of Appendix A): both are proven upper bounds", and the row-sum bound is ‖·‖_∞ for a Hermitian operator.
Assumption: inf_norm_upper(A) ≥ ‖A‖_∞ = max_i Σ_j |a_ij| exactly, and for Hermitian A also ≥ ‖A‖₂. The code:
line 498 converts to binary64 exactly and sums repeated entries on a copy; lines 499–503 take absA = abs_up(A)
(upper moduli), the row sums `absA.sum(axis=1)` (each row a sum of at most `width` nonnegative terms, carrying at
most width − 1 roundings), and width = max stored entries per row; lines 504–506 the dense branch with
width = shape[1]; line 507 the max; line 508 returns m·(1 + γ_{width+1})·_GUARD. Check the constant: a sum of k
nonnegative terms computed in any order has fl(Σ) ≥ Σ(1 − γ_{k−1}), so Σ ≤ fl(Σ)(1 + γ_{k−1})/(1 − …) ≤
fl(Σ)(1 + γ_{k−1})·(1 + small). With k ≤ width, γ_{width+1} ≥ γ_{width−1} with two indices to spare, and _GUARD
absorbs the roundings of forming (1 + γ) and the two multiplications at line 508, plus the ≤ 3u shortfall of
`gamma` (Finding 1). Total charged against the 6.99u of _GUARD: 1u (the 1.0 + gamma addition) + 2u (two
multiplications) + 3u (gamma's shortfall) = 6u < 6.99u. **Holds, with ≈ 1u to spare** — tighter than one would
like, but sound. The Hermitian remark at lines 494–496 is the standard ‖A‖₂ ≤ √(‖A‖₁‖A‖_∞) = ‖A‖_∞ for
‖A‖₁ = ‖A‖_∞. ✓. Hypothesis: the moduli come from `abs_up` (line 501) / `modulus_up` (line 505), which are upper
bounds, so the row sums are ≥ the exact ones before the roundings are undone. ✓.

**`construct._apply_string` (construct.py:145–172).** Used by Theorem D-02 (the passes, "same arithmetic as
`construct.SpecOperator._apply`") and by the definitions c(o), w_row, ρ. Assumption: it enumerates exactly the
monomial contributions the definitions count, and performs exactly the roundings W counts. Check against the
definitions. (i) `comps = [local.shift_components(letter) for letter in op]` (line 149) and the Cartesian product
over the components (line 150): one iteration per choice of component per letter, i.e. Π_l (number of components
of o_{t,l}) monomials — and c(o) is defined as the max over target digits of the number of components that can
reach it, so the number of *contributions landing in one output entry* is Π_l c(o_{t,l}), which is what w_row =
Σ_t Π_l c(o_{t,l}) sums. ✓ consistent with Lemma M1. (ii) The amplitude chain: line 152 `amp = full(..., coeff)`,
then line 169 `amp = amp * factor` once per letter — **L multiplications**, matching the L of W = w_row + L + ρ + 1
(real). ✓. (iii) The stored amplitudes `ampvec[digit]` (line 161) carry one rounding each only when the letter is
not exact — ρ counts the letters per term whose amplitudes are not all exact, matching the ρ of W. ✓. (iv) The
Jordan–Wigner sign (lines 162–168): `factor = factor * np.where(...)` multiplies by ±1.0, which is **exact** (a
sign flip of a binary64 number is exact), so it charges no rounding. The document's W does not count it, and it
need not. ✓. (v) `valid` and `ok` (lines 160, 170) gate out-of-range digits and zero factors; the `s = np.where(
valid, s + delta*place, s)` at line 171 is integer index arithmetic, exact. ✓. (vi) The "+1" of W (real) is the
rounding of the accumulation `y[rr] += contrib` named in the error model; with w_row contributions per entry the
summation charges w_row − 1 and the model's "one rounded addition per target entry" plus the product of coeff and
the amplitudes gives the rest. Counting: w_row contributions, each a product of the coupling and L amplitudes
(L multiplications, ρ of which involve an inexact stored amplitude adding ρ roundings), accumulated with at most
w_row − 1 additions — total ≤ w_row − 1 + L + ρ + 1 = w_row + L + ρ, and W = w_row + L + ρ + 1 has **one spare**.
✓. Complex: W = w_row + 3L + ρ + 3, charging 3 roundings per complex multiplication (four real products and two
additions is a chain of depth 3) and 3 spare at the end. ✓ upward. **Holds as assumed: the enumeration matches the
combinatorial definitions and the rounding count of W is an upper bound with one (real) or more (complex) spare.**
Hypothesis needed and present: `local.shift_components` returns, per letter, the complete list of (δ, a) pairs the
definitions quantify over — this is the specification of a function the document does not newly name, and the
check above is relative to it.

**`certify._builder_shift` (certify.py:417–444).** Used by Lemma M2 ("The 3.1 width T·2^L + 2L + 2
(`OperatorAdapter`, `certify._builder_shift`) exceeds W by about a factor 2^L for such specs") and, in the wider
package, as the model shift σ. Assumption, as Lemma M2 uses it: the width it forms is T·2^L + 2L + 2, so that the
comparison with W = w_row + L + ρ + 1 is the stated one. Line 437–438: `max_len = max(len(t.op) …)` = L,
`width = spec.n_terms * (2 ** max_len) + 2 * max_len + 2` = T·2^L + 2L + 2. ✓ **exactly the expression Lemma M2
names.** For a Heisenberg chain (q = 2, L = 2, every letter c(o) = 1, so w_row = T and ρ = 0): W = T + 0 + 0 + 1 =
T + 1 — but Lemma M2 says "Heisenberg chain: 4T + 6 against T + 3". The 3.1 width is T·2² + 2·2 + 2 = 4T + 6 ✓;
W = T + 3 requires w_row + L + ρ + 1 = T + 2 + 0 + 1 = T + 3 ✓ (with L = 2). **Consistent.** The ratio
(4T + 6)/(T + 3) → 4 = 2^L as T grows, matching "about a factor 2^L". ✓.
Beyond Lemma M2's use, the docstring (lines 417–431) claims the returned value bounds ‖H_ref − H_spec‖₂. Checking
that claim: each entry of H_ref is a sum of at most m = T·2^L contributions, each carrying ≤ 2L + 1 roundings
(L amplitudes, L multiplications, one coupling product) plus m − 1 for the sum and one for the symmetrisation,
total ≤ m + 2L + 1, and the docstring's index m + 2L − 1 for the per-contribution θ plus the width m + 2L + 2 at
line 438 bracket this. Then |H_ref − H_spec| ≤ γ_W |H|_abs entrywise and ‖·‖₂ ≤ √(‖·‖₁‖·‖_∞) gives line 444's
g·√(row·col). The row and col at lines 440–441 are computed with `op.abs_matvec(ones)` and `op.abs_rmatvec(ones)`,
which by the docstring are "at least the exact ones times (1 − γ_{m+2Lmax−1})", and the division by (1 − γ_W) at
line 444 undoes that — **requires γ_W ≥ γ_{m+2L−1}, i.e. W ≥ m + 2L − 1, which holds since W = m + 2L + 2.** ✓.
The (1 + 4u) at line 444 and the `up` cover the six roundings per the comment at line 443, checked above.
**Holds.** One hypothesis is unstated: line 442 computes `g = gamma(width)` and line 444 recomputes `gamma(width)`
in the denominator; both calls return the same value (deterministic), so no inconsistency, but `gamma` raises if
width·u ≥ 1/2, i.e. if T·2^L + 2L + 2 ≥ 2⁵², which for L ≥ 52 or large T is reachable — then the function raises
rather than returning a bound. A refusal, not a wrong value. Line 435–436 returns 0.0 for an empty operator or a
spec with no terms: correct, since H_ref = H_spec = 0 there.

**What the six items give Theorem D-02 (b).** The radius of `enclosure.residuals` is evaluated with
`adapter.width = W − 2`, so `gamma_dot(width + 2)` = γ̇_W = γ_W for real data (`gamma_dot(n, False)` = `gamma(n)`,
fp.py:111) and 2γ_{W+4} ≥ γ_W for complex data (since 2γ_{W+4} > γ_W trivially) ✓, and `gamma(width + 1)` =
γ_{W−1} covers the second pass, which by the Correction carries at most w_row + L + ρ = W − 1 roundings for real
data ✓ (and for complex, `_rounding_bound`'s γ_{width+3} = γ_{W+1} against the Correction's w_row + 3L + ρ + 2 =
W − 1 — two spare, as the Correction says). With `fp.abs_up` supplying moduli that are already upper bounds,
absHX_up_i ≥ (|H_spec|_abs|x|)_i holds, which is what (b) needs. ✓.

### Code

| newly named item | definition | statements that use it | role assumed |
|---|---|---|---|
| `fp.U` | fp.py:34 | Theorem D-02 (a) (γ_W), the definition of W, Lemma N | u = 2⁻⁵³ exactly |
| `fp._GUARD` | fp.py:35 | Lemma N (`up` in `norm_bound()`), `_builder_shift`'s return | ≥ (1 + u)⁶ of slack |
| `fp.abs_up` | fp.py:370–397 | Theorem D-02 (the second pass, Correction 2026-11-18), Lemma N (`local_norm_bound`) | entrywise ≥ \|·\|, no rounding charged |
| `fp.inf_norm_upper` | fp.py:491–508 | Lemma N (the Appendix-A row-sum bound kept by `OperatorAdapter`) | ≥ ‖A‖_∞, and ≥ ‖A‖₂ for Hermitian A |
| `construct._apply_string` | construct.py:145–172 | Theorem D-02 (the passes), c(o), w_row, ρ, W | the enumeration and rounding count W assumes |
| `certify._builder_shift` | certify.py:417–444 | Lemma M2 (the 3.1 width T·2^L + 2L + 2) | that expression; and σ ≥ ‖H_ref − H_spec‖₂ |

Rounding directions, line by line:

* fp.py:34 — exact power of two.
* fp.py:35 — `1.0 + 8 * U` exact (8U = 2⁻⁵⁰, 1 + 2⁻⁵⁰ needs 51 bits). Upward for nonnegative arguments.
* fp.py:386 — `abs(A)` real floating sparse: **exact**.
* fp.py:387 — `modulus_up(A.data)` complex sparse: upward (Lemma M).
* fp.py:397 — `modulus_up(A)` dense: exact for real floating (line 297), upward otherwise.
* fp.py:383–384 — summing before the moduli; not exercised by the matrix-free path.
* fp.py:498 — `summed(binary64(...))`: exact widening, repeated entries summed on a copy.
* fp.py:501 — `abs_up(A)`: upper moduli.
* fp.py:502 — `absA.sum(axis=1)`: ≤ width − 1 roundings per row, downward possible.
* fp.py:503, 506 — `width` = max stored per row (sparse) or `shape[1]` (dense): ≥ the terms summed. Upward index.
* fp.py:508 — `m * (1.0 + gamma(width + 1)) * _GUARD`: the index width + 1 is two above the needed width − 1;
  _GUARD covers the 1u + 2u + 3u of the three roundings and `gamma`'s shortfall, leaving ≈ 1u.
* construct.py:152 — `amp = full(..., coeff)`: exact (a copy of the stored coupling).
* construct.py:161 — `factor = ampvec[digit]`: a stored amplitude, exact when the letter is exact (ρ counts the
  rest).
* construct.py:168 — multiplication by ±1.0: **exact**, charges no rounding.
* construct.py:169 — `amp = amp * factor`: one rounding per letter, L in total.
* construct.py:171 — `s + delta * place` on integers: exact.
* certify.py:438 — `width = spec.n_terms * (2 ** max_len) + 2 * max_len + 2`: integer, = T·2^L + 2L + 2.
* certify.py:440–441 — `op.abs_matvec(ones)`, `op.abs_rmatvec(ones)`: row and column sums of nonnegative terms,
  ≥ the exact ones times (1 − γ_{m+2L−1}).
* certify.py:442, 444 — `gamma(width)` twice; the division by (1 − gamma(width)) undoes the shortfall of 440–441
  (needs W ≥ m + 2L − 1 ✓).
* certify.py:444 — `up(... * (1 + 4*U))`: (1 + 4u)(1 + 8u) against six roundings ≤ (1 + u)⁶; ≈ 5u spare.

### Findings

1. **`fp.inf_norm_upper`'s guard has the least slack of the six items.** At fp.py:508 the expression
   `m * (1.0 + gamma(width + 1)) * _GUARD` must absorb: the rounding of `1.0 + gamma(width+1)` (≤ 1u), two
   multiplications (≤ 2u), and the ≤ 3u relative shortfall of `gamma` itself (Finding 2) — total ≤ 6u against
   _GUARD's effective 6.99u. The row-sum rounding itself is covered by the two spare indices (γ_{width+1} against
   the needed γ_{width−1}), which contribute ≥ 2u of margin, so the true slack is ≥ 3u. **No violation**, but the
   margin is a few u, not orders of magnitude. Reported so the next change of `_GUARD` or of the index is checked
   against it.
2. **`fp.gamma` (reached from `inf_norm_upper` at fp.py:508 and `_builder_shift` at certify.py:442, 444) can
   return less than γ_n.** Three roundings (fp.py:97 `n*U`, 99 `1.0 - nu`, 100 the division). Exact
   counterexample: n = 3; nu = 3·2⁻⁵³ exact, 1 − nu exact, and the exact quotient 3/(2⁵³ − 3) exceeds 3·2⁻⁵³ by
   2.25 ulp-units of 2⁻¹⁰⁴, which rounds to nearest even as 2 ulp-units, so `gamma(3)` = 3·2⁻⁵³ + 2⁻¹⁰³ < γ₃ by
   2⁻¹⁰⁶. Relative shortfall ≈ 3.7·10⁻³³ ≪ u. **No statement of D-02 is affected** (every use is inside `up` or
   covered by spare indices), but it is the ≤ 3u charged against `_GUARD` in Finding 1.
3. **`fp.up`'s nonnegativity hypothesis is unstated** by Lemma N and by `_builder_shift`'s docstring.
   up(−1.0) = −(1 + 2⁻⁵⁰) < −1.0. Every argument in D-02 is a norm bound or a product of nonnegative quantities,
   so the hypothesis is met at each call site (certify.py:444; `norm_bound()`). Reported as missing wording.
4. **`certify._builder_shift` can raise rather than return.** `gamma(width)` at certify.py:442 raises ValueError
   when width·u ≥ 1/2, i.e. when T·2^L + 2L + 2 ≥ 2⁵² = 4 503 599 627 370 496. Exact boundary: L = 50, T = 1 gives
   width = 2⁵⁰ + 102 < 2⁵², no raise; L = 52, T = 1 gives width = 2⁵² + 106 ≥ 2⁵², **raise**. Lemma M2 names the
   expression T·2^L + 2L + 2 without a size restriction, so a spec with L ≥ 52 letters in one term makes the
   named quantity undefined in the code. This is a refusal, never a wrong bound, and no physical spec reaches it
   (2⁵² basis states would be needed). Reported as a missing hypothesis of Lemma M2's comparison.
5. **`construct._apply_string`'s Jordan–Wigner factor is exact and W does not count it** — checked, correct.
   construct.py:168 multiplies by ±1.0, a sign flip, exact in binary64 (including for ±0.0 and subnormals). If a
   future change replaced `np.where(..., -1.0, 1.0)` by a computed phase, W would need one more rounding per
   letter. Observation, no violation.
6. **W has one spare rounding for real data and three for complex.** Counting the chain of
   `_apply_string` plus the accumulation: w_row − 1 additions, L multiplications (line 169), ρ inexact stored
   amplitudes (line 161), total w_row + L + ρ − 1, against W = w_row + L + ρ + 1. **Two spare**, in fact. For
   complex, 3L against the 3-deep chain of a complex multiplication and +3 at the end. Slack in the safe
   direction. Observation.
7. **`fp.abs_up`'s repeated-entry summing (lines 383–384) is not exercised by the matrix-free path**, which
   builds no matrix. For the dense branch (line 397) there are no repeated entries by construction. So the
   Correction's reliance on `abs_up`/`modulus_up` rests only on the modulus bound itself, which holds. Observation.
8. **The Correction's "h_a = h_x = 0 for every family" is established by the code**, since `fp.abs_up` and
   `fp.modulus_up` return values ≥ the exact moduli with no rounding left to charge: a product of upper bounds is
   an upper bound on the product of the exact values, so the second pass's absHX_up_i ≥ (|H_spec|_abs|x|)_i needs
   only the arithmetic roundings W − 1 covers. none — no counterexample found.

### Verdict

**`fp.U` (Theorem D-02 (a)'s γ_W, the definition of W, Lemma N):** AGREES — exactly 2⁻⁵³, the unit roundoff of the
standard model section 1 names.
**`fp._GUARD` (Lemma N through `up`, `_builder_shift`'s return at certify.py:444):** AGREES — 1 + 8u exact, giving
> 6.99u of effective slack; the comment at certify.py:443 claiming six roundings covered by (1 + 4u)(1 + 8u) is
correct with ≈ 5u to spare.
**`fp.abs_up` (Theorem D-02's second pass per the Correction of 2026-11-18, Lemma N's `local_norm_bound`):**
AGREES — entrywise ≥ \|·\|, exact for real floating data (fp.py:386, 297) and upward for complex, integer and
boolean data; this is precisely what the Correction needs to set h_a = h_x = 0, and it replaces the unbounded
`numpy.abs` the Correction identifies.
**`fp.inf_norm_upper` (Lemma N's Appendix-A row-sum bound):** AGREES-WITH-REMARKS — ≥ ‖A‖_∞ with the index
width + 1 two above the needed width − 1 and the moduli taken from `abs_up`; the guard's slack is a few u rather
than comfortable (Finding 1), and the Hermitian remark ‖A‖₂ ≤ ‖A‖_∞ at fp.py:494–496 is correct.
**`construct._apply_string` (Theorem D-02's passes, c(o), w_row, ρ, W):** AGREES-WITH-REMARKS — the enumeration at
construct.py:149–150 matches Π_l c(o_{t,l}) per term, the L multiplications at line 169 match the L of W, the ρ
inexact stored amplitudes at line 161 match ρ, and the Jordan–Wigner ±1.0 at line 168 is exact and rightly
uncounted; W has two spare roundings for real data (Finding 6). The check is relative to the specification of
`local.shift_components`, which this document does not name.
**`certify._builder_shift` (Lemma M2's 3.1 width):** AGREES-WITH-REMARKS — certify.py:438 forms exactly
T·2^L + 2L + 2, and the Heisenberg arithmetic of Lemma M2 (4T + 6 against T + 3, L = 2) checks out; the docstring's
further claim that the return value bounds ‖H_ref − H_spec‖₂ is supported by lines 440–444, including the
requirement W ≥ m + 2L − 1 that the division by (1 − γ_W) needs; the function raises for width ≥ 2⁵² (Finding 4),
a case Lemma M2's comparison does not exclude.

**Verdict: AGREES-WITH-REMARKS — all six newly named items do what Theorem D-02, Lemma N and Lemma M2 assume of
them; the remarks are the few-u slack of `fp.inf_norm_upper`'s guard, the two spare roundings in W, the unstated
nonnegativity hypothesis of `fp.up`, and the ValueError of `certify._builder_shift` for a width at or above 2⁵².**

## Further re-derivation of the merged changes: certify.py (content and mapped functions at 3cd2d34)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, for D-02, only the twelve changed module-level items of `certify_ed/certify.py` between
1e0fff0 and 3cd2d34, and every statement or step of D-02 that uses them. The statements of
`docs/proofs/appA_model-shift.md` (Lemmas A1′–A3′) are cited results of D-02's 'rests on' field and are not
re-derived here; they are used only as stated: `_builder_shift` returns an upper bound on
‖H_ref − H_spec‖₂ and on ‖hermitian_part(H_ref) − H_spec‖₂ for entries of any magnitude, provided its
evaluation is upward-rounded in the sense of Lemma A3′, and Hypothesis H (the declared model is Hermitian)
is tested by S1.

### Items D-02 uses

D-02 names `certify._builder_shift` in its 'rests on' field (section 1, closing list) and
`certify.check_model_fidelity` in its code mapping (section 3, last row: "amplitude hypothesis in the record |
`amplitude_hypothesis`; `certify.check_model_fidelity` (matrix-free branch, `Options(matrix_free=True)`)").
Of the twelve changed items, D-02 uses exactly two in a statement or a step:

* `_builder_shift` — used only in Lemma M2, as the 3.1 width T·2^L + 2L + 2 against which W is compared, and
  as the shift that the matrix-free branch avoids (model_shift 0).
* `check_model_fidelity` — used in the mapping of the amplitude hypothesis, through its matrix-free branch.

The remaining ten changed items — `Claim.__post_init__`, `_NORMAL_MIN`, `_NOT_HERMITIAN_ACTION`,
`_builder_underflow_terms`, `_certify`, `_check_model_fidelity`, `_declared_drop`, `_declared_model_crosses`,
`_pair_record`, `_spec_not_hermitian` — are used by no statement and no step of D-02, with two qualifications
recorded below: `_builder_underflow_terms` and `_NORMAL_MIN` enter `_builder_shift`'s value and so enter
Lemma M2's comparison indirectly, and `_check_model_fidelity` carries the body that `check_model_fidelity`
delegated to, so the matrix-free branch that D-02's mapping names now lies in `_check_model_fidelity`.

## Proofs

**Lemma M2 (w_row sharpness for q = 2), the width comparison.** The statement's second sentence compares W with
"the 3.1 width T·2^L + 2L + 2 (`OperatorAdapter`, `certify._builder_shift`)". In the new body the width is
unchanged: `m = spec.n_terms * (2 ** max_len)` and `width = m + 2 * max_len + 2`, i.e. T·2^L + 2L + 2 with
L = max_len = max_t L_t. So the integer the comparison names is the same integer as before; the claim
"exceeds W by about a factor 2^L for such specs (Heisenberg chain: 4T + 6 against T + 3)" is unaffected by the
change. The identity holds verbatim for a spin-1/2 Heisenberg chain: L = 2, so T·2² + 2·2 + 2 = 4T + 6, and
for q = 2, w_row = T (Lemma M2), ρ = 0, so W = T + 0 + 2 + 1 = T + 3. The change splits `width` into
`m` and `width = m + 2*max_len + 2` and adds `_builder_underflow_terms`, but the width integer is untouched.
Lemma M2 therefore still holds with the same constants.

Two further points of the new `_builder_shift` touch Lemma M2 only through the *value* of the shift, not the
width: the early return `0.0` is widened from `n == 0 or spec.n_terms == 0` to include
`all(c == 0 for t in spec.terms for c, _ in t.couplings)`. For an all-zero spec the exact operator is the zero
matrix, every contribution of the build is a product with a factor 0 and hence exactly 0, so H_ref = 0 = H_spec
and the shift 0 is exact. This is sound and does not change the width. The two-branch evaluation
(normal-product branch bit-identical to 3.3.1; otherwise `G·s_r·s_c + E` with every operation one step up) is
Lemma A3′ of Appendix A and is cited, not re-derived; what this leg checks is only that D-02's use of
`_builder_shift` — a width comparison — is unchanged, which it is.

**The matrix-free branch of S1 (D-02's mapping row for `amplitude_hypothesis`).** The step D-02 relies on is:
with `Options(matrix_free=True)` and `claim.operator is None`, S1 is CERTIFIED, `model_shift_bound` is 0.0,
and the record carries `amplitude_hypothesis` (the exact letters, ρ, w_row, L, W). Under the change,
`check_model_fidelity` is a wrapper:

    stmt, H_ref, audit = _check_model_fidelity(claim, spec, opts, H_full_ref)
    shift = stmt["evidence"].get("model_shift_bound")
    if stmt["status"] == "CERTIFIED" and shift is not None and not math.isfinite(float(shift)):
        … INCONCLUSIVE, shift +inf, reason_code NONFINITE_BOUND …
    return stmt, H_ref, audit

and the body moved verbatim into `_check_model_fidelity`. Comparing the moved matrix-free branch line by line
with the branch at 1e0fff0, the diff shows no change inside it: the same `MatrixFreeOperator(spec, claim.states)`,
the same `hyp = mf.amplitude_hypothesis`, the same `ev["model_shift_bound"] = 0.0`, the same
`ev["amplitude_hypothesis"] = hyp`, the same CERTIFIED statement with the same summary and the same 'rests on'
list. The wrapper's post-condition fires only when `shift` is not finite; here `shift = 0.0`, which is finite,
so the branch is left untouched and the returned triple is identical to 1e0fff0's. Hence D-02's statement (b)
("no model shift") and the amplitude hypothesis in the record are unaffected: `_certify` reads
`model_shift_bound` = 0.0 from a CERTIFIED S1, `model_shift = 0.0`, and with `audit is None` also
`eps_shift = 0.0`, so the exported radii equal `enc.radius` as before (`_shift == 0.0` branch:
"adding zero is exact").

One place in `_certify` could in principle reach the matrix-free path with a non-zero shift: the new branch

    elif (spec is not None and statements and statements[0]["status"] == "INCONCLUSIVE"
          and not math.isfinite(float(statements[0]["evidence"].get("model_shift_bound", 0.0)))):
        model_shift = math.inf

which sets an infinite shift when S1 is INCONCLUSIVE with a non-finite recorded shift. On the matrix-free path
S1 is CERTIFIED with shift 0.0, so this branch cannot be taken there, and D-02's (b) keeps its hypothesis-free
form. The branch is safe in direction in any case: replacing a non-finite recorded shift by +inf can only widen
every downstream radius and can only remove CERTIFIED statuses; it never narrows a bound.

**Hypothesis H and the matrix-free path.** `_check_model_fidelity` now calls `_spec_not_hermitian` on two
paths: the sector-isometry path (when `audit_space` was recorded) and the stored-reference path (after
`ev["model_shift_bound"] = _builder_shift(spec, states)`). The matrix-free branch and the
`n_ref > opts.reference_max_dim` branch return before either call, so the matrix-free path of D-02 gets no
Hermiticity test. D-02's own statements do not need one: Theorem D-02 (a) is an entrywise bound on
fl(H x) − (H_spec x) that holds for any spec, Hermitian or not; Lemma N bounds ‖H_spec‖₂ by a triangle
inequality on the terms, again with no Hermiticity hypothesis; and (b) is a residual statement
‖H_spec x − μ x‖/‖x‖ ≤ rel, which is a statement about a possibly non-Hermitian H_spec. What *does* need a
Hermitian operator is everything downstream in `certify` (S2's enclosure, S3, S4), and that is outside D-02's
statements. This leg records the asymmetry as a finding, not as a defect of D-02: a matrix-free S1 is CERTIFIED
without the test that the non-matrix-free paths now perform, so a non-Hermitian declared model can reach S2 by
the matrix-free route and be stopped by the stored-reference route. Theorem D-02 itself remains true in that
case; the downstream statements of `docs/theory.md` are the ones that would need H.

**Direction of the changed roundings inside `_builder_shift` that D-02 touches.** D-02 uses no numerical value
of `_builder_shift` — only the integer width — so no rounding direction of the changed body enters any D-02
bound. For completeness: the second branch rounds every operation upward
(`div_up(nu, 1.0 - nu)` ≥ γ_W; `div_up(g_up, sub_down(1.0, g_up))` ≥ γ_W/(1 − γ_W) since the denominator is
rounded down; `np.nextafter(math.sqrt(add_up(·)), inf)` ≥ √(row + X); `mul_up`, `add_up`), and a nan is mapped
to +inf. The guard conditions of the first branch use `mul_down`, i.e. the test "the additive parts fit inside
the slack" is decided with a *lower* bound on the admissible slack, which is the safe direction: a borderline
case is pushed into the explicitly-additive second branch rather than into the bit-identical-to-3.3.1 branch.
`_NORMAL_MIN = 2.0 ** -1022` is the binary64 normal minimum, exactly representable, and is used only as the
threshold `rc >= _NORMAL_MIN` of that guard.

**`_builder_underflow_terms` as it enters Lemma M2.** The function returns (X, E) and is a cited part of
Lemma A1′; this leg does not re-derive it. Its only contact with D-02 is that it is called inside
`_builder_shift` before the width comparison, which it does not change: `m` and `max_len` are passed in and
used only to size the geometric sum and the counts, never to alter `width`. One structural remark that does
not invalidate any bound: `F` is taken as the maximum of `modulus_up` over the stored amplitudes of the
letters that appear in the spec's terms (`sorted(set(term.op))`), which for D-02's families (spin, fermion,
boson) is a finite maximum; if a spec's `local.shift_components(letter)` returned an empty list for every
letter of every term, `F` stays 0.0, `geo` becomes max_len (the sum of max_len ones with p = 1 then
p = mul_up(1, mul_up(0, 1+2u)) = 0 after the first step, so geo = 1), and X, E are small multiples of u_min —
harmless, since an operator with no amplitudes is the zero operator.

## Findings

**F1 (matrix-free S1 performs no Hermiticity test).** `_check_model_fidelity` tests Hypothesis H of Appendix A
(`_spec_not_hermitian`) on the sector path and on the stored-reference path only. The matrix-free branch
(`opts.matrix_free and op is None`) returns CERTIFIED before any such test, and so does the
`n_ref > opts.reference_max_dim` branch. D-02's own statements need no Hermiticity hypothesis, so this is not
an error of D-02; it is an asymmetry between S1 routes that the downstream statements of `docs/theory.md`
inherit.
Counterexample (an instance, not a violation of a D-02 statement): a one-site spin-1/2 spec with the single
term `'+'` and coupling 1 (i.e. H = σ⁺, not Hermitian). Under `Options(matrix_free=True)` with no producer
operator, S1 returns CERTIFIED with `model_shift_bound` 0.0 and the amplitude hypothesis; the same spec with
`Options(matrix_free=False)` and n = 2 ≤ `exact_max_dim` reaches `_spec_not_hermitian`, whose exact test
(`checker.is_hermitian_exact`) reports the pair (0, 1) and makes S1 FAILED with `_NOT_HERMITIAN_ACTION`.
Theorem D-02 (a) and (b) hold for this spec in both cases (they are statements about the exact spec operator,
Hermitian or not); only `docs/theory.md`'s S2–S4 would need H.

**F2 (D-02's mapping row names a function that is now a wrapper).** Section 3's last row maps the amplitude
hypothesis to "`certify.check_model_fidelity` (matrix-free branch)". At 3cd2d34 that branch lives in
`_check_model_fidelity`; `check_model_fidelity` delegates and only post-processes a non-finite shift. The
behaviour on the matrix-free path is identical, so the mapping is still correct in substance and stale in
wording.
Counterexample: none.

**F3 (the all-zero-couplings early return).** `all(c == 0 for t in spec.terms for c, _ in t.couplings)` returns
the shift 0.0. This is exact (every build contribution has a factor 0, hence is exactly 0, so H_ref = H_spec =
0) and is in the safe direction. It does not touch D-02's width comparison. One edge: a spec with
`spec.terms` non-empty but every term having an empty `couplings` list makes `all(...)` vacuously True and
returns 0.0; then `op.abs_matvec(ones)` would also be 0, so the 3.3.1 formula would return 0.0 as well
(`g*0/(1-g)*(1+4u)` = 0). The two agree.
Counterexample: none (no D-02 bound is below the exact quantity).

**F4 (`model_shift = math.inf` cannot be reached on the matrix-free path).** The new INCONCLUSIVE branch of
`_certify` requires `statements[0]["status"] == "INCONCLUSIVE"`; the matrix-free S1 is CERTIFIED with shift
0.0. So D-02's statement (b) keeps the form "no model shift", with `eps_shift` 0.0 and the exported radii equal
to `enc.radius`.
Counterexample: none.

**F5 (ten changed items unused by D-02).** `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_declared_drop`,
`_declared_model_crosses`, `_pair_record`, `_spec_not_hermitian` and the S3/S4/S7/S8 non-finite-shift branches
of `_certify` appear in no statement and no step of D-02; `_NORMAL_MIN` and `_builder_underflow_terms` enter
`_builder_shift`'s value but not the width that Lemma M2 names; `_check_model_fidelity` holds the body of the
function D-02's mapping names.
Counterexample: none.

## Verdict

* `_builder_shift` (Lemma M2's width comparison, the 'rests on' field): **AGREES** — `width = m + 2*max_len + 2`
  with `m = n_terms·2^max_len` is the same integer T·2^L + 2L + 2 as at 1e0fff0; the Heisenberg identity
  4T + 6 against T + 3 is unchanged, and the added early return and the second evaluation branch change only
  the value, which no D-02 statement uses.
* `check_model_fidelity` (mapping of `amplitude_hypothesis`, matrix-free branch): **AGREES-WITH-REMARKS** —
  the matrix-free branch is moved verbatim into `_check_model_fidelity` and reached unchanged through the
  wrapper, whose non-finite post-processing cannot fire at shift 0.0; the remark is that section 3's row now
  names a wrapper (F2) and that the matrix-free route performs no Hypothesis-H test (F1), which D-02's own
  statements do not require.
* `_check_model_fidelity`, `_NORMAL_MIN`, `_builder_underflow_terms` (indirect, through `_builder_shift`'s
  value only): **AGREES-WITH-REMARKS** — no D-02 statement or step uses the value.
* `Claim.__post_init__`, `_NOT_HERMITIAN_ACTION`, `_certify`, `_declared_drop`, `_declared_model_crosses`,
  `_pair_record`, `_spec_not_hermitian`: **AGREES** — used by no statement and no step of D-02.

**Verdict: AGREES-WITH-REMARKS — every D-02 statement and step that uses a changed item (Lemma M2's width, the
matrix-free S1 branch) is unchanged in constants and in behaviour; the remarks are the stale mapping wording
and the absence of a Hypothesis-H test on the matrix-free route, neither of which invalidates a D-02 bound.**

## Further re-derivation of the changes at 218ff9c (content and mapped functions at 218ff9c)

Not a human check. UNVERIFIED (D-12).

The change to D-02 is the same added paragraph at the end of section 1, "**Complex data (Assumption C).**", with
the same wording as in C-04 and without the pointer to H-cdot. No statement, constant or code mapping of D-02 is
changed.

### Proofs

**Part 1 (the added hypothesis is what D-02's complex constants need).** D-02 is the matrix-free document: the
operator is applied letter by letter, and the statement S1 named in the changed context records that "every local
amplitude of the letters … is exactly representable in binary64; the letters … have amplitudes rounded once each,
counted in W". The constants that carry the rounding of the application are the γ̇ of `fp.gamma_dot` with an index
counted in W (the number of rounded amplitudes per output entry) plus the per-entry term count of Lemma M1
("contributions per output entry"). For complex amplitudes, each contribution to an output entry is a complex
product amplitude × input component, and the output entry is the sum of the contributions.

The re-derivation of the needed constant: an output entry is Σ_{j≤k} a_j z_j with k the number of monomials
contributing to that entry; this is exactly a complex inner product of k terms in the sense of Assumption C, and
the error is c_k Σ_j |a_j||z_j| with c_k depending on the kernel's evaluation order. The three orders and their
constants are as re-derived in the C-04 section: (i) product-first, c_1 = √2γ₂ and c_k ≤ √2γ₂ + γ_{k−1} +
√2γ₂γ_{k−1} ≤ γ_{k+2} ≤ √2γ_{k+1} for k ≥ 2; (ii) four separate real accumulations, c_k ≤ √2γ_{k+1}; (iii) one
chained real evaluation per component, c_k = √2γ_{2k}. Since γ̇_k = 2γ_{k+4} and √2γ_{k+1} ≤ 2γ_{k+4} (√2 ≤ 2, γ
increasing), orders (i) and (ii) give c_k ≤ γ̇_k, which is exactly what D-02's bounds assume; order (iii) gives
√2γ_{2k} > γ̇_k for k ≥ 10 (√2·10 = 14.142… > 14 = 10 + 4, and 12.728… < 13 at k = 9), so the hypothesis is not
vacuous. The added paragraph is therefore precisely the hypothesis D-02 needs for complex data, no more and no
less, and for real data it is vacuous (c_k = γ_k = γ̇_k in any order, with or without FMA).

One point specific to D-02: the matrix-free application is **not** always a BLAS or SciPy sparse product. The
contributions to one output entry may be accumulated by the package's own loop over letters, in which case the
evaluation order is the package's, not the kernel's. The paragraph names only "the sparse and BLAS kernels". For a
loop that forms each complex contribution as a complex product and adds it to a complex accumulator, the order is
order (i) and the constant is c_k ≤ √2γ_{k+1} ≤ γ̇_k, so the conclusion is unchanged; but the hypothesis as worded
does not literally cover that path. The re-derivation records this as a finding on the scope of the wording, not
as a failure of a bound: the package's own complex accumulation in NumPy is a complex add of a complex product,
which is order (i).

**Part 2 (placement).** D-02's γ̇ constants appear in its section-1 statements (the per-entry error of the
matrix-free application, with its index counted in W), so the hypothesis belongs in section 1. It is placed at the
end of section 1, immediately before "## 2 Proof", after the paragraph on S1's amplitudes — that is, next to the
statement whose constants it qualifies. Correct placement. No constant changes, so no bound moves; the paragraph
strengthens the hypotheses of the complex case and is vacuous for the real case.

### Findings

**F1 (the wording names only the sparse and BLAS kernels).** D-02's own application path may be a loop of the
package over letters rather than a sparse or BLAS product; the paragraph names "the sparse and BLAS kernels". The
re-derivation finds the constant unchanged on that path (a complex product formed and rounded, then added to a
complex accumulator, is order (i), with c_k ≤ √2γ_{k+1} ≤ γ̇_k), so no bound is affected; the remark is that the
sentence's subject is narrower than the set of evaluations D-02 relies on. Counterexample: none.

**F2 (the threshold m ≥ 10 is not stated).** As in C-04, the clause "would need √2γ_{2m} for m terms instead" does
not record that √2γ_{2m} exceeds γ̇_m only from m ≥ 10. Exact instance of the crossing: at m = 9, √2γ₁₈ =
√2·18u/(1 − 18u) < 2·13u/(1 − 13u) = γ̇₉ (since √2·18 = 25.4558… < 26); at m = 10, √2γ₂₀ = √2·20u/(1 − 20u) >
2·14u/(1 − 14u) = γ̇₁₀ (since √2·20 = 28.284… > 28 and the denominators differ by O(u)). The clause is true as a
statement of the constant required; the comparison is in `labels_underflow.md`. Counterexample: none.

### Verdict

* Added hypothesis paragraph (Assumption C, end of section 1): AGREES-WITH-REMARKS — the hypothesis is exactly
  c_k ≤ √2γ_{k+1} ≤ γ̇_k, which is what D-02's complex per-entry constants need, and it is placed in section 1 next
  to the statement whose constants it qualifies; the remarks F1 (the wording names only sparse and BLAS kernels,
  while the matrix-free path may be the package's own complex accumulation, which satisfies the same constant) and
  F2 (the omitted threshold m ≥ 10) do not affect any bound.

**Verdict: AGREES-WITH-REMARKS — the added hypothesis is exactly what D-02's complex γ̇ constants require and is
correctly placed; the only remarks are that the wording names a narrower set of kernels than D-02's matrix-free
path uses (the package's own complex accumulation satisfies the same constant) and that the threshold m ≥ 10 is
not recorded.**

## Further re-derivation of the changes at 78eb202 (content and mapped functions at 78eb202)

Not a human check. UNVERIFIED (D-12).

The change to D-02 is one name inserted into the list of functions and module-level constants of section 3:
`certify._NORMAL_MIN`, placed after `certify._builder_shift` and before `construct._apply_string`, with the list
re-wrapped over two lines. Nothing else in the mapping, in the statements or in the Assumption C paragraph moves.

### Proofs

**The named constant is the one the mapped function uses.** `certify._builder_shift` is already named in D-02's
list; the constant it reads at module level is `_NORMAL_MIN = 2.0 ** -1022`, used once, in the branch test

    if not math.isfinite(rc) or (rc >= _NORMAL_MIN and X <= float(mul_down(U, min(row, col)))
                                 and E <= float(mul_down(U * U, ...))):

where `rc = row * col` is the computed product of the row-sum and column-sum maxima. No other module-level
constant of `certify.py` enters `_builder_shift`: the remaining names it uses are `U` (already named as `fp.U` in
D-02's list), the imported `div_up`, `gamma`, `mul_down`, `mul_up`, `sub_down`, `add_up`, `up`, and the helper
`_builder_underflow_terms`. So the constant named is exactly the one the mapped function uses, and it is the only
unnamed module-level constant that path had, which is what D-62 requires.

**Its value is what the statements need.** `_NORMAL_MIN = 2.0 ** -1022` is the smallest positive *normal*
binary64 number. The branch it guards is branch (a), the "formula of 3.3.1, bit for bit", whose validity the
docstring ties to the slack of `up()`: six roundings (product, sqrt, product, 1 − γ, division, product) are
covered by the factor (1 + 4u)(1 + 8u) that `up()` supplies, and the additive parts X and E must lie inside the
remaining slack. Every one of those six roundings is a *relative* perturbation of at most u only when the result
is a normal number; in the subnormal range the rounding of a product or a quotient is an absolute 2⁻¹⁰⁷⁵, which
no factor of the form (1 + ku) bounds, since a relative bound on a subnormal result would have to be a bound on
2⁻¹⁰⁷⁵/|result|, which is unbounded as the result approaches 0. Requiring the computed `rc` to be at or above
2⁻¹⁰²² is exactly the condition that `rc` is normal (or, at `rc = _NORMAL_MIN`, the smallest normal), hence that
the first of the six operations lands in the normal range; and since √(rc) ≥ √(2⁻¹⁰²²) = 2⁻⁵¹¹ and the subsequent
operations only multiply by factors of order γ_W/(1 − γ_W) ≥ u, the remaining results stay far above 2⁻¹⁰²²·2⁻⁵³
for the widths W the guards admit. So the threshold is the right one in kind (normality of fl(r̂ĉ)) and the right
one in value (2⁻¹⁰²² is the normal minimum, not 2⁻¹⁰⁷⁴, which would admit subnormal products and break the
relative accounting). The direction is safe: the test is `rc >= _NORMAL_MIN`, so a product at or below the normal
minimum falls to the else-branch, where every operation is taken one step outward explicitly (`div_up`,
`sub_down`, `mul_up`, `add_up`, `nextafter(..., +∞)` on both square roots) and the additive terms X and E are
added rather than absorbed into slack. Raising the threshold would move more cases to the explicit branch (safe);
lowering it below 2⁻¹⁰²² would admit subnormal `rc` into the slack-based branch, which is precisely the failure
the constant prevents. The two further conjuncts, X ≤ u·min(r, c) and E ≤ u²·√(rc) rounded down, are the two
conditions under which the additive parts fit in the slack; they are already covered by the named
`_builder_underflow_terms` and the named `fp.U`.

**What D-02 needs it for.** D-02 is the matrix-free document; `_builder_shift` is the model-shift σ that D-02's
statements carry alongside the matrix-free application, and its value enters the bounds D-02 states for the
reference build against the spec. The hypothesis that branch (a)'s bit-for-bit formula is valid is exactly the
hypothesis that fl(r̂ĉ) is normal, i.e. the test against `_NORMAL_MIN`; naming the constant makes that hypothesis
visible in the mapping instead of hiding it inside a numeral. The value needed is the normal minimum of binary64,
and 2.0 ** -1022 is that number exactly (a power of two, exactly representable, no rounding in its literal).

**Nothing else in the mapping changed.** The diff replaces one line by two, inserting `certify._NORMAL_MIN` and
re-wrapping; the other five names (`certify._builder_shift`, `construct._apply_string`, `fp.U`, `fp._GUARD`,
`fp.abs_up`, `fp.inf_norm_upper`) are unchanged, in the same order, and the sentence that introduces them is
unchanged. The paragraph above it (`_rounding_bound`'s `gamma(width + 3)` and the h_a = h_x = 0 remark) and
section 4 are untouched. No statement, constant or bound of D-02 moves.

### Findings

**F1 (the constant is a threshold on the computed product, not on the exact one).** The test reads `rc = row *
col`, a binary64 product that is itself rounded; the exact r·c may be just below 2⁻¹⁰²² while fl(r·c) rounds up to
2⁻¹⁰²², admitting branch (a) on a case whose exact product is subnormal. The re-derivation finds no unsoundness
there: what branch (a) needs is that the *computed* intermediates be normal, since the six roundings it absorbs
are roundings of computed quantities, and fl(r·c) ≥ 2⁻¹⁰²² is exactly that. Exact instance of the gap between
exact and computed: r = c = 2⁻⁵¹¹·(1 − 2⁻⁵³) gives exact r·c = 2⁻¹⁰²²(1 − 2⁻⁵²+2⁻¹⁰⁶) < 2⁻¹⁰²², while the computed
product rounds to 2⁻¹⁰²²(1 − 2⁻⁵²), still below the threshold, so this instance falls to the explicit branch; the
boundary is crossed only when the rounding carries the value up to the normal minimum itself, where branch (a)'s
first operand is normal by construction. Counterexample: none.

**F2 (`_NORMAL_MIN` is private, and D-02 names it as such).** The list names `certify._NORMAL_MIN` with the
leading underscore, matching the module attribute; the same convention is used for `certify._builder_shift`,
`construct._apply_string` and `fp._GUARD` already in the list. Counterexample: none.

**F3 (the branch also fires on a non-finite product).** The test is `not math.isfinite(rc) or (rc >= _NORMAL_MIN
and ...)`, so an overflowing or nan `rc` takes branch (a), which then returns `up(...)` and converts a nan to
+∞ (`math.inf if math.isnan(val) else val`). The constant plays no role there; the parenthesis it guards is only
reached for finite `rc`. The description "whose bound needs fl(r̂ĉ) normal" is therefore about the finite case,
which is the case the constant decides. Counterexample: none.

### Verdict

* Added name `certify._NORMAL_MIN` in the section-3 list: AGREES — it is the only module-level constant
  `_builder_shift` reads, it is used exactly in the branch test that selects the bit-for-bit formula of 3.3.1, and
  its value 2⁻¹⁰²² is the normal minimum of binary64, which is precisely the condition fl(r̂ĉ) normal that the
  slack-based branch needs; the other names and the rest of D-02 are unchanged.

**Verdict: AGREES — `certify._NORMAL_MIN = 2⁻¹⁰²²` is the constant `_builder_shift` tests `rc` against and is
exactly the normality threshold branch (a) requires, with the non-normal case falling to the explicitly outward
branch and nothing else in the mapping changed.**

## Further re-derivation of the changes of review round 17b: H-uf, the adapter width, the S1 string and the mapping (content and mapped functions at 24b72fa)

Not a human check. UNVERIFIED (D-12).

This leg re-derives, from section 1 of `D-02_matrix-free.md`, its section 3 mapping, the diff of review round 17b
and the code quoted with it, the three changed parts that touch this document: (1) the adapter width for a
matrix-free operator, (2) the error model with hypothesis H-uf, the theorem stated under it, and the three added
rows of section 3, (3) the assumption string of `certify._check_model_fidelity`. Section 2 of the document was not
given and is not reconstructed; only the passages of it quoted in the diff are used. Throughout, u = 2⁻⁵³,
γ_k = ku/(1 − ku) for ku < 1, γ̇_k = γ_k for real data and 2γ_{k+4} for complex data (`fp.gamma_dot`), and
"rounding" means one application of round-to-nearest-even in binary64.

### Proofs

**Part (2a): the error model and hypothesis H-uf.** The standard model fl(a ∘ b) = (a ∘ b)(1 + δ), |δ| ≤ u, holds
for binary64 round-to-nearest only when the exact result a ∘ b does not fall in the subnormal range; for a result
of magnitude below 2⁻¹⁰²² the error is bounded absolutely by 2⁻¹⁰⁷⁵ = u·2⁻¹⁰²² and not relatively. For addition
the restriction is vacuous in the direction the document needs: if a and b are binary64 numbers and |a + b| <
2⁻¹⁰²², then a and b are themselves integer multiples of 2⁻¹⁰⁷⁴ (any binary64 number of magnitude below 2⁻¹⁰²¹
is such a multiple, and if |a| or |b| were ≥ 2⁻¹⁰²¹ then |a + b| < 2⁻¹⁰²² would force the other to be ≥ 2⁻¹⁰²² −
2⁻¹⁰²¹ in magnitude, a contradiction), so a + b is a multiple of 2⁻¹⁰⁷⁴ of magnitude below 2⁻¹⁰²² and is exactly
representable; fl(a + b) = a + b, δ = 0. This is exactly the parenthesis of the new error model ("a sum with a
result below 2⁻¹⁰²² is exact"), and it is correct as stated: it needs no hypothesis. For products no such
argument exists — the exact product of two binary64 numbers of magnitude ≥ 2⁻¹⁰²² each can be an arbitrary
real multiple of a subnormal — so the hypothesis H-uf ("every nonzero product formed in the passes has magnitude
at least 2⁻¹⁰²²") is precisely what restores the relative model for every operation of the passes. The passes of
`MatrixFreeOperator._apply` form, per monomial contribution, the products `amp = amp * factor` (coupling times
local amplitudes, L of them at most) and `a * x[src]` (one), and then the additions `y[rr] += contrib`. Under
H-uf every one of these products satisfies the relative model, and by the paragraph above every addition does too
(either the exact sum is ≥ 2⁻¹⁰²² in magnitude, where the model holds, or it is below and the addition is exact,
δ = 0 ≤ u). Hence H-uf is sufficient for the standard model on every operation of the passes, and the document's
wording — products hypothesised, sums not — is the correct minimal split. This leg confirms the necessity side
as well: the document's own counterexample is sound. Take q = 2, L = 1, one term with letter `z` (exact
amplitudes ±½ in the non-Pauli convention, or ±1 with `pauli`), one coupling c = 2⁻¹⁰⁷⁴, and x with x_j = 1 for
the single source digit. The exact entry of H_spec x is ±2⁻¹⁰⁷⁵ (non-Pauli) and the computed `amp * factor` is
fl(2⁻¹⁰⁷⁴·0.5) = fl(2⁻¹⁰⁷⁵), which rounds to even: 2⁻¹⁰⁷⁵ is exactly half of the smallest subnormal 2⁻¹⁰⁷⁴, so
round-to-nearest-even returns 0. The computed entry is 0, the exact entry is 2⁻¹⁰⁷⁵, the absolute error is
2⁻¹⁰⁷⁵, and the right side of (a) is γ_W·2⁻¹⁰⁷⁵ < 2⁻¹⁰⁷⁵ for every W with Wu < ½. So (a) fails without H-uf,
exactly as the new text says ("a coupling of 2⁻¹⁰⁷⁴ makes an entry of (a) fail by 2⁻¹⁰⁷⁵"). The statement that
the code does not check H-uf is confirmed against the mapping: `certify`'s scan covers the norm bound and one
probe matvec; neither inspects the couplings nor any partial product, and `MatrixFreeOperator.__init__` as quoted
computes `exact_letters`, `rho`, `terms_per_row`, `W`, `rounding_width`, `_norm` and nothing that compares a
coupling or a product against `fp.UNDERFLOW_THRESHOLD` or `certify._NORMAL_MIN`. The sentence that
`enclosure.residuals` adds the INT-05 terms "as for a stored matrix, and no claim is made here that they cover a
violation of H-uf" is the honest reading: those terms (`residual_additive_term`, `norm2_upper`) are additive
quantities tied to the residual and norm stages, derived in `int05_underflow.md` for a stored matrix, and nothing
in the statement of (a) or (b) couples them to a subnormal product inside the passes. This leg assumes of
`int05_underflow.md` only that its additive terms are non-negative and are upper bounds on the quantities they
stand for in those stages; it does not re-derive them. Under this reading the disclaimer is not a weakening of
any bound but a scoping of what is claimed, and it is accurate.

**Part (2b): Theorem D-02 (a) under H-uf.** Fix an output entry i. Write the exact spec entry as
(H_spec x)_i = Σ_{m ∈ M_i} c_{t(m)} (Π_{l ≤ L_{t(m)}} a_{m,l}) x_{s(m)}, the sum over the monomial contributions m
that land in row i; |M_i| ≤ w_row by Lemma M1 (assumed, not re-derived here: w_row = Σ_t Π_l c(o_{t,l}) with c(o)
the per-target-digit component count of `letter_counts`, and `terms_per_row` of `MatrixFreeOperator.__init__`
evaluates Σ_t (Π_{ch ∈ t.op} counts[ch])·|t.couplings|, which is that sum with the couplings of a term counted
separately — consistent with the definition when "term" is read as a term-coupling pair). The computed value
differs from the exact one in three ways. (i) The stored local amplitudes may differ from the exact amplitudes:
by the definition of ρ, at most ρ of the ≤ L factors of any one monomial are inexact, and each such stored
amplitude is one rounding of its exact value, so Π_l â_{m,l} = (Π_l a_{m,l})(1 + θ_ρ) with |θ_ρ| ≤ γ_ρ. The
added section-3 row names `localops.LocalSpace.shift_components` as the place where these amplitudes are formed;
the quoted code confirms the claim in that row, "one square root of an exactly representable argument per rounded
amplitude, amplitudes real or purely imaginary": for spin, `raise_amp` and `lower_amp` are `np.sqrt` of
S(S+1) − m(m±1), which for S a half-integer and m = k − S is a quarter-integer, hence exactly representable (and
the `np.maximum(·, 0.0)` makes the argument non-negative); the subsequent scalings by `xyz_scale·0.5`, `pm_scale`
or `±0.5j` are multiplications by powers of two and by ±i, exact and preserving "real or purely imaginary"; `z`
gives `xyz_scale * m`, exact; fermion letters give entries in {0, ±½, 1}, exact; boson `+`/`-` give
`np.sqrt(k+1)`, `np.sqrt(k)` of exactly representable integers, and `n` gives integers. So each inexact amplitude
carries exactly one rounding (IEEE `sqrt` is correctly rounded), which is what ρ counts, and `_exact_components`'
classification (spin-½ and fermion letters, spin-S S^z, boson n exact; spin ≥ 1 ladder/x/y and boson ladders
rounded once) matches the quoted formulas: for S = ½, S(S+1) − m(m±1) = 1 for the one nonzero entry, whose square
root is exact; for S ≥ 1 the values 2, 4, … are not all perfect squares. (ii) The arithmetic of the first pass:
per monomial, the running product `amp = amp * factor` over the ≤ L letter amplitudes together with the coupling
costs at most L roundings for real data, and the final `a * x[src]` one more: L + 1 roundings, i.e. a factor
(1 + θ_{L+1}). With (i) this gives per-contribution a factor (1 + θ_{L+ρ+1}). (iii) The accumulation
`y[rr] += contrib` over the ≤ w_row contributions landing in row i costs at most w_row − 1 roundings, each
applying to a partial sum; by the standard inner-product argument (Higham 2002, §3.1 — assumed, not re-derived)
the total is bounded entrywise by replacing every contribution by its modulus and the factors by γ of the summed
count. Collecting, for real data every contribution carries at most (L + ρ + 1) + (w_row − 1) = w_row + L + ρ
roundings, so

    |fl(H x)_i − (H_spec x)_i| ≤ γ_{w_row+L+ρ} Σ_m |c_{t(m)}| Π_l |a_{m,l}| |x_{s(m)}| = γ_{w_row+L+ρ} (|H_spec|_abs |x|)_i,

since the right-hand sum is exactly the i-th entry of |H_spec|_abs |x| when |H_spec|_abs is read entrywise as the
sum of the moduli of the monomial contributions to each matrix entry (the triangle inequality makes this an upper
bound on the moduli of the entries themselves, which is the direction needed). With W = w_row + L + ρ + 1 for
real data the claimed γ_W is one count larger than needed, so (a) holds with one spare count. For complex data
each complex product is four real products and two additions, which the standard model makes a factor
(1 + θ) with |θ| ≤ √2γ_2 ≤ 2γ_2 per complex multiplication under Assumption C (each complex product formed and
rounded before it is added); counting 3 real-equivalent roundings per complex factor is the document's
convention, giving 3L for the ≤ L letter factors and the coupling, +2 for the final product by x and the complex
sum structure, and W = w_row + 3L + ρ + 3. This leg verifies that W is at least w_row + L + ρ + 1 in both cases
and that the complex count exceeds the real count by 2L + 2 ≥ 2, so the complex W is not smaller than the real
one for the same spec; the fine constant 3 per complex factor is taken from Assumption C as the document states
it, and this leg does not re-derive Assumption C. Under H-uf every one of the counted roundings satisfies the
relative model and the collection above is valid; without H-uf one of the products can be exactly zero where the
exact product is nonzero, and the relative form of (a) is lost, as the counterexample of part (2a) shows. **(a)
holds under H-uf with the stated constant γ_W, with one spare count for real data.**

**Part (1) and part (2c): the adapter width and consequence (b).** The changed code is

```
            if hasattr(op, "rounding_width"):
                self.width = int(op.rounding_width)
```

replacing `self.width = min(self.width, int(op.rounding_width))`. Write W₃ := `spec.n_terms · 2^max_len +
2·max_len + 2` (the 3.1 spec count) and W₂ := `rounding_width` = max(1, W − 2). The consequence (b) of the
theorem requires the Theorem 1-fl radius to be evaluated with a width w such that the rounding factors of
`_rounding_bound` dominate the roundings actually committed by the two passes. Those factors are
`gamma_dot(w + 2)` (Step 3 of thm1) and `gamma(w + 1)` for real data, `gamma(w + 3)` for complex data (Step 2).
With w = W − 2 one has `gamma_dot(w + 2)` = γ_W for real data, and for complex data `gamma_dot(W, cplx)` =
2γ_{W+4} ≥ γ_W since γ is increasing in its index and 2γ_{W+4} ≥ γ_{W+4} ≥ γ_W. This is exactly the document's
parenthesis and it is correct. Likewise `gamma(w + 1)` = γ_{W−1} must cover the second pass |H|_abs|x|, which by
the Correction of 2026-11-18 carries at most w_row + L + ρ = W − 1 roundings (real spec) or w_row + 3L + ρ + 2 =
W − 1 roundings (complex spec), the moduli themselves costing none because they come from `fp.modulus_up` /
`fp.abs_up`, which return values ≥ the exact moduli (Lemma M of `fp_modulus-up.md`, assumed here: this leg uses
only that `modulus_up(z) ≥ |z|` and `abs_up(A) ≥ |A|` entrywise). So γ_{W−1} is exactly the count needed, with no
spare, for real data; for complex data the code uses `gamma(width + 3)` = γ_{W+1}, two counts above W − 1, which
is the "two spare counts" the Correction records. **Both requirements are monotone in w**: γ_k increases with k,
hence `gamma_dot(w + 2)` and `gamma(w + 1)`/`gamma(w + 3)` increase with w, hence so does the Step-2/Step-3
bound and so does the resulting radius `rel`. Therefore any w ≥ W − 2 establishes (b), and a w < W − 2 is not
established by this accounting. This is the whole content of the change: the old `min(W₃, W₂)` could return
W₃ < W₂, in which case the radius was computed with a width below what the D-02 accounting requires and (b) was
not established. This leg confirms that W₃ < W₂ is reachable, with an exact instance. Take q = 3 (spin 1), a
complex spec with one term of op = "xy" (L = max_len = 2) and one coupling, so `n_terms` = 1 and
`t.couplings` has one entry. Then c(x) = c(y) = 2, so `terms_per_row` = 2·2·1 = 4 = w_row. Both x and y are
inexact for spin 1 (the amplitudes √2/2 are irrational), so ρ = 2. The data are complex (y has amplitudes ±i/2),
so W = w_row + 3L + ρ + 3 = 4 + 6 + 2 + 3 = 15 and W₂ = 13. Meanwhile W₃ = 1·2² + 2·2 + 2 = 10 < 13. Under the
old code the adapter width was 10 and `gamma_dot(12)` = 2γ_16 was used where the D-02 accounting needs
`gamma_dot(15)` = 2γ_19 for a complex spec, i.e. a factor below what (a) requires; under the new code the width
is 13 and (b) holds. So the change is necessary, and it is in the safe direction. **(b) holds with
`adapter.width` = W − 2, and holds a fortiori for any larger width.** One remark on the code: the width used is
`max(1, W − 2)` (the `max` is in `MatrixFreeOperator.__init__`), not W − 2 literally. W − 2 = w_row + L + ρ − 1
(real) and w_row + 3L + ρ + 1 (complex); with w_row ≥ 1 for a nonempty spec and L ≥ 0, ρ ≥ 0, the real case
gives W − 2 ≥ 0 and equals 0 exactly when w_row = 1, L = 0, ρ = 0, i.e. a spec whose terms have empty strings. In
that degenerate case the `max(1, ·)` raises the width from 0 to 1, which is larger and hence safe by the
monotonicity above; in every other case `max(1, W − 2)` = W − 2 and the document's identification is literal.
This is a remark, not a gap.

**Part (2c), continued: the norm row and Lemma N under the change.** The section-3 Lemma N row says the adapter
takes the minimum with the Appendix-A row-sum bound, "its γ index raised to `width + 2` ≥ W − 1 for this
operator". The quoted code is `g_norm = gamma(self.width + 2) if hasattr(op, "rounding_width") else
gamma(self.width)` and `self._norm = up(float(np.max(op.abs_matvec(ones)))) * (1 + g_norm)`, then
`self._norm = min(self._norm, float(op.norm_bound()))`. With width = W − 2 the index is W, and the claim
"≥ W − 1" is satisfied with one to spare: the row sums of |H|_abs are what `abs_matvec(ones)` returns, carrying
at most W − 1 roundings by the Correction's count (the second pass with x = 1, whose moduli are exact), and
γ_W ≥ γ_{W−1} covers them; `up` multiplies by `_GUARD` = 1 + 8u upward and `np.max` is exact. Under the **old**
code with width = min(W₃, W₂) = W₃ the index was W₃ + 2, which in the instance above is 12 < W − 1 = 14: the
norm bound too was below what the accounting requires. The change repairs this line as well, and the row's
inequality "`width + 2` ≥ W − 1" is true only under the new code. Note also that the row is stated for the
matrix-free branch only; `hasattr(op, "rounding_width")` is exactly the discriminator the code uses, and
`SpecOperator` (no such attribute) keeps `gamma(self.width)` with the 3.1 width, which this leg does not revisit.
The `min` with `op.norm_bound()` is safe because both arguments are proven upper bounds on ‖H_spec‖₂ — the first
by the row-sum argument of Appendix A (assumed), the second by Lemma N — and the minimum of two upper bounds is
an upper bound. **The Lemma N row is correct as written, and was not correct before the change.**

**Part (2d): the three added mapping rows.** (i) The γ_W row now reads `width = rounding_width` = W − 2 "in every
case; before, `min(3.1 count, rounding_width)`, which fell below W − 2 for complex specs with spin-1 x and y
strings". The code matches line for line, and the instance above (op = "xy", spin 1, complex) is a witness that
the parenthetical description of the old failure is accurate. (ii) The amplitude-hypothesis row now names
`certify._check_model_fidelity` in addition to `certify.check_model_fidelity`, and names
`certify._NOT_HERMITIAN_ACTION` as "the text of its next action for a non-Hermitian term". The quoted body of
`_check_model_fidelity` contains two occurrences of `ev["next_action"] = _NOT_HERMITIAN_ACTION`, both on the
FAILED path of a non-Hermitian spec; the mapping is accurate. Neither occurrence is on the matrix-free branch
(which is reached only when `opts.matrix_free and op is None` and returns before any Hermiticity test), so the
row names a constant that the matrix-free branch does not use; this is a mapping completeness entry, not a claim
that D-02 depends on it, and no bound of D-02 changes. (iii) The new row for stored amplitudes and letter
matrices names `localops.LocalSpace.shift_components` and `LocalSpace.matrix` with direction "rounded once where
irrational". Part (2b)(i) above verified this for `shift_components`. For `matrix` the quoted code builds `Sp`
from `np.sqrt(Sfl*(Sfl+1) − mk*(mk+1))` (one rounding of an exactly representable argument), `Sm` as its
conjugate transpose (exact), `Sz` from the exactly representable m (exact), `Sx = (Sp + Sm)/2` and
`Sy = (Sp − Sm)/2j` (division by 2 and by 2j exact; the sums of Sp and Sm are exact because their supports are
disjoint — Sp is strictly lower and Sm strictly upper triangular — so each entry of Sx, Sy is one stored
amplitude times ±½ or ∓½i, exact), and the convention factors 2 (exact). Fermion and boson entries are as in
`shift_components`. So `matrix` likewise carries one rounding per irrational amplitude and none elsewhere, and
Lemma N's use of it (through `local_norm_bound`) is covered by one rounding per amplitude; the direction column
is correct. **The three rows describe the code accurately.**

**Part (3): the assumption string of `certify._check_model_fidelity`.** The change replaces the assumption entry
`"docs/proofs/D-02_matrix-free.md (derived, independent re-derivation pending)"` by
`"docs/proofs/D-02_matrix-free.md (derived; no product of the matrix-free passes below 2^-1022, assumed and not
scanned; independent re-derivations: docs/proofs/VERDICTS.md)"`. This is a string in the `assumptions` list of a
`_stmt(...)` record. The question put to this leg is whether any statement or step of D-02, C-04, c12, E-04, E-07
or int05 uses the text of this string. For D-02: no bound, no definition and no step of section 1 refers to the
record's assumption text; the document refers to the function (section 3, the amplitude-hypothesis row) as the
place where the hypothesis is recorded, and to `amplitude_hypothesis` for the content of the hypothesis
(`hyp["statement"]`, which is unchanged by this diff and is what the summary line concatenates). The new string
is a faithful restatement of the new error model: "no product of the matrix-free passes below 2^-1022" is H-uf
verbatim, and "assumed and not scanned" is the document's own sentence that the code does not check it. So the
string is now consistent with section 1, where before it was silent about H-uf; the change is an improvement in
accuracy and changes no numerical value. For the other five documents: none of the passages given to this leg
quotes, parses or branches on this string. E-04's statements concern Lemma 3, `term_norm_bound`, `h1_norm_bound`,
`affinity_defect`, `tube_at`, `certified_crossing_interval` and `certified_sweep`; the only contact with
`certify` is through `certify()`'s S2/S3 records and `certify._builder_shift`, neither of which reads an
assumption string. E-07's Proposition 2 and c12's Lemma D and Corollary C12 take numerical arguments (s, η, ‖S‖₂,
c, J, sep, g, n, w_S) and a validity flag; the c12 passage names the recorded hypothesis ‖[A, S]‖₂ ≤ c and the
tests of `tests/test_c12_labels_fp.py`, none of which inspects this string. The `fp_modulus-up` table and the
int05 additive terms are numerical. C-04 was not given here beyond its mention in the `fp_modulus-up` table
(`correlations.compress_operator`, Lemma 1), which is a modulus bound. **No statement or step of D-02, C-04, c12,
E-04, E-07 or int05 uses the text of the string; the change is text only and cannot alter any bound, status or
numerical field.** One remark: the string is an element of `assumptions`, which is part of the certificate
record, so a consumer that compared certificates byte for byte across versions would see a difference; that is a
record-format observation, not a statement of any of the six documents.

**Part (1), the question on the other documents.** Whether any passage given of E-04, E-05, E-07,
`fp_modulus-up` or c12 relies on the adapter width being the *smaller* of the two counts. E-05 is the only one
that names the width: "w the largest number of nonzeros in a row of H (`adapter.width`)". Read as a definition
for a stored matrix this is the `kind == "matrix"` branch (`max_nnz_per_row`), which the change does not touch;
for a spec operator the quantity w is whatever the adapter holds, and every bound of E-05 that uses w does so
through γ_w or γ̇_w, which increase with w, so a larger w only enlarges the bound. E-04 names the adapter only
indirectly: `h1_norm_bound` and `term_norm_bound` are built from `inf_norm_upper` of letter and coupling moduli,
B is a norm bound, and the sweep reads S2 radii from `certify()`; a larger radius at a grid point can only widen
a tube (`tube_at` line 358 onward) and can only make the separation criterion of Lemma 3,
max(m(c_i), m(c_{i+1})) + B D < 0, harder to satisfy — it can turn a CERTIFIED crossing interval into a
not-separated run, never the reverse. E-07's Proposition 2 and c12's Lemma D / Corollary C12 take s, η, c, J,
sep, ‖S‖₂ as arguments; the width enters only through whatever produced those arguments upstream, and all of
them are upper bounds whose enlargement enlarges D and t['bound'] monotonically (Corollary C12 states this
monotonicity explicitly for ‖S‖₂ and γ_true). `fp_modulus-up` lists which quantities are rounded in which
direction and names `enclosure.OperatorAdapter` in its first row; it asserts "upper" for |A|, |X|, |x_i|, a
direction that does not involve the width at all. **No passage given relies on the width being the smaller of the
two counts; every one of them is monotone in the width in the safe direction, and a larger γ_width only enlarges
the bound, widens the enclosure, or makes a separation criterion harder to meet.** The one place where a larger
width could change an *outcome* rather than a bound is a CERTIFIED → INCONCLUSIVE/not-separated transition
(a wider radius failing a gap test, a tube overlapping, a crossing interval not certified); that is a loss of
conclusiveness, never an unsound certification, and no given passage states a lower bound that a larger width
would violate.

### Findings

**F1 (H-uf is necessary, and the document's instance is exact).** The new error model's claim that (a) fails
without H-uf is correct. Counterexample to (a) without H-uf: spin-½ chain, `convention` not `pauli` so that `z`
has amplitudes ∓½ exactly; spec with one term, op = "z", one coupling c = 2⁻¹⁰⁷⁴ = `float.fromhex('0x0.0000000000001p-1022')`,
on one site (q = 2, L = 1, w_row = 1, ρ = 0, real data, W = 1 + 1 + 0 + 1 = 3). Take x = (1, 0) in the basis
where the digit 0 carries amplitude +½. Exact: (H_spec x)_0 = 2⁻¹⁰⁷⁴·½ = 2⁻¹⁰⁷⁵. Computed: `amp = amp * factor`
evaluates fl(2⁻¹⁰⁷⁴ · 0.5); the exact value 2⁻¹⁰⁷⁵ is the midpoint between 0 and the smallest subnormal 2⁻¹⁰⁷⁴,
and round-to-nearest-even returns 0 (0 has even significand). Then `a * x[src]` = 0 and `y[0] += 0` leaves 0.
Left side of (a): |0 − 2⁻¹⁰⁷⁵| = 2⁻¹⁰⁷⁵. Right side: γ_3 (|H_spec|_abs|x|)_0 = γ_3·2⁻¹⁰⁷⁵ = 3u/(1 − 3u)·2⁻¹⁰⁷⁵,
which is about 3.3·10⁻¹⁶ · 2⁻¹⁰⁷⁵ ≪ 2⁻¹⁰⁷⁵. So (a) fails by a factor 1/γ_3 ≈ 3·10¹⁵. This is **inside** the old
statement's hypotheses (which named none) and **outside** the new one's, which is exactly why the new hypothesis
is needed; it is reported as a confirmation of the change, not as a violation of the document as it now stands.
Counterexample to (a) **under H-uf**: none found.

**F2 (the old width was below the required count; the change is necessary).** Counterexample to (b) under the
code **before** the change: complex spin-1 spec, `local` a spin-1 space (q = 3), one term with op = "xy" and one
coupling c = 1 (complex dtype, since the `y` amplitudes are ±i/2 scaled). Then `letter_counts` gives c(x) =
c(y) = 2, `terms_per_row` = 4, `exact_letters[x] = exact_letters[y] = False` so ρ = 2, L = max_len = 2, cplx =
True, W = 4 + 3·2 + 2 + 3 = 15, `rounding_width` = 13. The 3.1 count is `n_terms·2^max_len + 2·max_len + 2` =
1·4 + 4 + 2 = 10. Old code: `width = min(10, 13) = 10`, so `_rounding_bound` used `gamma_dot(12, cplx)` = 2γ₁₆
where the D-02 accounting needs γ₁₅ at least and the code's identity needs `gamma_dot(15)` = 2γ₁₉; and
`g_norm = gamma(width + 2)` = γ₁₂ where the row sums carry up to W − 1 = 14 roundings, i.e. γ₁₄ is required. Both
lines were below the proven requirement. New code: `width = 13`, `gamma_dot(15)` = 2γ₁₉ ≥ γ₁₅ and
`gamma(15)` = γ₁₅ ≥ γ₁₄. The gap in the norm line is the sharper of the two (γ₁₂ < γ₁₄ strictly, so the
pre-change `_norm` could be below ‖H_spec‖₂ once the `min` with `op.norm_bound()` does not bind). Counterexample
to (b) **after** the change: none.

**F3 (`max(1, W − 2)` versus W − 2).** The code sets `self.rounding_width = max(1, self.W - 2)`, while the
document writes `rounding_width` := W − 2 without the clamp. Exact instance where they differ: a spec all of
whose terms have an empty string (`t.op` = ""), real data. Then `max_len` = 0, `rho` = 0, `terms_per_row` =
Σ_t (empty product = 1)·|t.couplings| = number of coupling entries; with a single term carrying a single coupling
this is 1, so W = 1 + 0 + 0 + 1 = 2 and W − 2 = 0, while `rounding_width` = 1. The clamp raises the width, which
by the monotonicity of γ_k is the safe direction, so no bound is affected; the document's identity
`rounding_width` = W − 2 is literally false on this input. Counterexample to any bound: none.

**F4 (the `_NOT_HERMITIAN_ACTION` row names a constant the matrix-free branch does not reach).** In the quoted
body, both assignments `ev["next_action"] = _NOT_HERMITIAN_ACTION` are inside the `claim.sector_isometry is not
None` branch and the bitwise branch respectively; the matrix-free branch (`opts.matrix_free and op is None`)
returns before either. So the mapping row attaches a constant to the amplitude-hypothesis object that the
matrix-free path never sets. Counterexample to any bound: none — this is a mapping-completeness remark.

**F5 (the assumption string is text only).** No statement or step of D-02, C-04, c12, E-04, E-07 or int05 reads,
parses or branches on the text of the assumption string; every certificate field that any of those documents
constrains is numerical or a status enum. Counterexample: none.

**F6 (the error model's split between products and sums).** The claim that sums need no hypothesis is proved
above (a binary64 sum whose exact result has magnitude below 2⁻¹⁰²² is exactly representable). An attempt to find
a sum of two binary64 numbers with |a + b| < 2⁻¹⁰²² and fl(a + b) ≠ a + b fails: both operands must be integer
multiples of 2⁻¹⁰⁷⁴ and so is their sum, and every such multiple of magnitude below 2⁻¹⁰²² is a binary64 number.
Counterexample: none.

**F7 (one spare count in the real case of (a)).** The derivation of part (2b) yields γ_{w_row+L+ρ} = γ_{W−1} for
real data, where the theorem claims γ_W. The statement is therefore true with slack of one count. Exact instance
of the slack: the spin-½ single-`z` spec of F1 with a normal coupling, where W = 3 and the derived count is 2.
Counterexample: none (slack is in the safe direction).

### Verdict

- Error model with H-uf, and the sums-are-exact parenthesis (part 2a): **AGREES** — H-uf is exactly what the
  standard model needs for the products, sums need nothing, and the document's underflow instance is exact.
- Theorem D-02 (a) under H-uf (part 2b): **AGREES-WITH-REMARKS** — established with constant γ_W; the real-data
  count is γ_{W−1}, so the stated constant carries one spare count (F7), and the complex per-factor count of 3
  is taken from Assumption C, which this leg does not re-derive.
- Consequence (b) with `adapter.width` = W − 2, and the change (1) of `OperatorAdapter.__init__`:
  **AGREES-WITH-REMARKS** — the identities `gamma_dot(width + 2)` = γ_W (real), 2γ_{W+4} ≥ γ_W (complex) and
  `gamma(width + 1)` = γ_{W−1} hold; the change is necessary (F2) and in the safe direction, every bound being
  monotone in the width; the code's width is `max(1, W − 2)`, equal to W − 2 except on the degenerate empty-string
  spec, where it is larger and hence safe (F3).
- Lemma N row of section 3 ("γ index raised to `width + 2` ≥ W − 1"): **AGREES** — true under the new width,
  false under the old one, so the row and the code change stand together.
- Added mapping rows (`_check_model_fidelity`, `_NOT_HERMITIAN_ACTION`, `shift_components`, `matrix`):
  **AGREES-WITH-REMARKS** — the rounding descriptions match the quoted code (one rounding per irrational
  amplitude, amplitudes real or purely imaginary, exact elsewhere); `_NOT_HERMITIAN_ACTION` is not reachable on
  the matrix-free branch it is listed with (F4).
- Assumption string of `_check_model_fidelity` (part 3): **AGREES** — text only; it now states H-uf accurately
  and no statement or step of D-02, C-04, c12, E-04, E-07 or int05 uses its text (F5).
- Effect of a larger width on E-04, E-05, E-07, `fp_modulus-up`, c12: **AGREES** — no given passage relies on the
  width being the smaller of the two counts; all are monotone in the safe direction.

**Verdict: AGREES-WITH-REMARKS — every changed part of D-02 is established with the stated constants under H-uf; the remarks are the one spare count in the real case of (a), the `max(1, W − 2)` clamp that the statement writes as W − 2, and the `_NOT_HERMITIAN_ACTION` row that names a constant the matrix-free branch does not reach.**

## Re-derivation of 23 and 24 December 2026

By an automated reader that had not written the document; not a human check. Sections 1 and 3 and the code were read and the statement derived before section 2 was read.

Derived W (real w_row+L+rho+1, complex w_row+3L+rho+3), Lemma M3 with (Lambda5^0), the second-order inequality of the erratum, Lemma N. Tested: both inequalities in exact rationals at 335 widths, 0 failures; 176 radii (spin 1 and 1/2, bosons, complex hopping) against the exact spec operator at 60 digits: 0 violations, largest ratio 0.198.

| content of commit | verdict |
|---|---|
| bb87e0a | AGREES-WITH-REMARKS |
| 8ba080c | AGREES |
| ab7d1d7 | AGREES |

The reading at ab7d1d7 compared the text word by word with the content read before; only labels and sentences about closed open items differ.

## Re-derivation of 24 December 2026, version 3.5.0

By automated readers that had not written the document; not a human check. The changes of 3.5.0 (the sharper radii of clusters, projectors and
labels) were derived before section 2 was read; at the later commits only the differences were read, and what had not changed carries the earlier verdict.

The two paths found before are closed, but a third is open: `Options(matrix_free=True, only=("S2",))` without a producer operator gives S2 CERTIFIED with S1 NOT_CHECKED, and neither the amplitude hypothesis nor H-uf is in the certificate, against section 1 (certify.py:1481-1483); the theorem and the radius are unaffected.

| content of commit | verdict |
|---|---|
| 63d4826 | GAP |
| 33c1719 | GAP |
| d854f86 | AGREES |

The GAPs concern the record and not the theorem: a certificate of the matrix-free operator could lack the hypotheses H-uf and on the amplitudes on three paths. S2 now names both whenever its operator is the matrix-free one.
