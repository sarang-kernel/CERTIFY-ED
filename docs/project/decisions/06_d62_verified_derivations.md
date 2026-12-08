# Decision D-62: the status "Verified under D-62" of a derivation document

Adopted on 3 December 2026 by Sarang Vehale. It replaces the requirement of rule D-12 that new mathematics counts as
established only after his own re-derivation, and it supersedes the proposal of 18 November 2026
([05_proposed_d62_lean.md](05_proposed_d62_lean.md)), which concerned Lean theorems only.

## The rule

A derivation document in `docs/proofs/` is verified under D-62 when three kinds of evidence exist for the commit that
cites it. First, a machine check: an exact-arithmetic verify script with negative controls, each of which is detected,
and a run record in `docs/proofs/runs/` at a commit where the checked functions are those of the cited version.
Second, an independent re-derivation: a derivation written in a fresh context from the statement and the code before
the original proof was read, with an adversarial script, whose verdict in `docs/proofs/VERDICTS.md` is AGREES or
AGREES-WITH-REMARKS, or whose verdict GAP or ERROR was resolved in the document and the code and the resolution
checked again by a further independent re-derivation. Third, a review round of the code and the document by three
reviewers that ended with three APPROVE verdicts, recorded in the review ledger. A Lean theorem at level K2 or K+ is
reported next to this evidence and does not replace any part of it.

## What changes

The status line of a document that meets the rule says "Verified under D-62 on <date>" and names the run record, the
verdicts and the review round. A document that does not meet it keeps the wording "UNVERIFIED (D-12)" and the
CHANGELOG of every release names it. None of the three kinds of evidence is a re-derivation by an author, and the
documents say so.

## Alternatives considered

Keeping D-12 unchanged would have released 3.4.0 and the paper with about 25 documents marked as not established,
although each has a machine check and an independent re-derivation. Option B of the proposal of 18 November (a review
of the Lean statement) covers only the statements that have a Lean theorem. Counting a machine check alone was
rejected, because the independent re-derivations found statements that were false as written while their verify
scripts passed (the underflow gaps of Lemma 5 (b) of E-07 and of the C-12 corollary).

## When it is reopened

The decision is reopened if a document verified under D-62 is found to be false for a reason that its verify script, its
independent re-derivation and its review all missed, or if an author's own check finds an error in such a
document.
