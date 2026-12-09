# Independent re-derivation, eighteenth round: the answers to the seventeenth round

Fresh context, written from the seventeenth round (`appA_model-shift_r16p.md`), the answer to each of its points, the
code they name (the shift formation in `_certify`, `_stmt`, the function ranges of `davis_kahan.py` and
`eigenspace.py` at the head, the head of `checker.py`) and the diff e3de7c1..46ed5dc; not a human check. UNVERIFIED
(D-12). The text below is the re-derivation as written; what was done with its findings is in
`docs/proofs/VERDICTS.md`.

## Items from round 17

**R-7: JUSTIFIED.**
- Round 17 was wrong on this point. Both branches of the shown shift formation read `.get("model_shift_bound", 0.0)`,
  so a missing key gives 0.0. That value is finite, so `model_shift` stays 0, and no `float(None)` is reached.
- The wrapper's `None` test follows from its `.get` without a default. The wrapper body is not shown, so that part
  rests on the disposition.

**R-8 (residual): RESOLVED.**
- appA §1 now reads "S2 to S4, S7 and S8 concern the producer's sector block", which matches what §3 cites.

**R-11 remarks: JUSTIFIED.**
- After a load, the evidence values are the `_jsonable` strings, and `crossings` reads the npz arrays. Leaving them as
  strings is a documented choice.
- The docstring explanation for the missing matrix-free case is not in the material. The coverage gap itself remains
  as a remark.

**Finding 1: RESOLVED.**
- The shown `_stmt` always creates `evidence` and puts `reason_code` only there. `_code` now reads only that location.
- That the wrapper also stores it in the evidence rests on the disposition.

**Finding 2: RESOLVED.**
- For a caller-supplied `H_full_ref`, the limitations bullet now names Hypothesis H alongside the leak and the
  provenance.
- It also says the reported shift bounds CERTIFY-ED's build of the full space, not the caller's matrix.

**Finding 3: RESOLVED (with a remark, see new finding 2).**
- The limitations bullet now says that neither the leak nor H is tested on the D-02 and `reference_max_dim` paths.
- Corollary C12′ now limits the H test to the paths where S1 builds a stored reference.

**Finding 4: JUSTIFIED.**
- Every range the disposition cites matches the head listing: davis_kahan.py 52-72, 191-301, 129-172, 387-426,
  306-340, 351-368 and eigenspace.py 101-123. The listing also confirms 191-301 for `approximate_symmetry_label`.
- The E-07 text itself is not in the diff, so the citation there rests on the disposition.

## New findings

1. **The limitations bullet gives the consequence of the untested leak but not of the untested H.**
   - By labels_underflow (Theorem A4 of Appendix A), σ bounds the distance only under Hypothesis H.
   - On the paths where H is not tested, the reported model shift therefore rests on it.
   - One clause would say so.

2. **Corollary C12′ leaves the caller-supplied `H_full_ref` path unclear.**
   - C12′ says H is not tested "on the paths without one (section 1 of Appendix A)". The diff to appA §1 does not list
     those paths, so that cross-reference cannot be checked here.
   - The caller-supplied path is also not clearly "without a stored reference", yet H is untested on it, as the
     limitations bullet now says.
   - C12′ should name that path, or §1 should list it explicitly.

3. **Remark (N-4 of round 17):** the first 30 lines of checker.py import python-flint only lazily, inside `_arb()`.
   Within the lines shown, there is no module-level import.

## Verdict

**AGREES-WITH-REMARKS**

- **Change 1 (non-finite model shift): AGREES-WITH-REMARKS.** The round 17 R-7 objection does not hold. Remaining
  remarks: no matrix-free test case, and new findings 1 and 2.
- **Change 2 (exact commutation test): AGREES-WITH-REMARKS.** The declared-model case still rests on the documented,
  unenforced R-5 hypothesis √(1 + η) + δ < 2.5. Finding 4 is settled against the head listing.
