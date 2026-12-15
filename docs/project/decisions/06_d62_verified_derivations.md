# Decision D-62: the status `Verified under D-62` of a derivation document

Adopted on 3 December 2026 by Sarang Vehale and entered in the decision log on 8 December 2026 (version 1.20). The
wording below makes the conditions of the rule precise; it was settled in review on 8 December 2026, adopted by Sarang
Vehale on 8 December 2026, and entered there as an amendment in four parts (versions 1.21 to 1.24 of the same day). For
the derivation documents in `docs/proofs/` it replaces the requirement of rule D-12 that new mathematics counts as
established only after his own re-derivation. It supersedes the proposal of 11 November 2026 (last changed on 18
November 2026) ([05_proposed_d62_lean.md](05_proposed_d62_lean.md)), which concerned Lean theorems only.

## The rule

Three terms are used below. The content of a derivation document is its statement, its proof and its code mapping:
sections 1 to 3 of the D-59 form (for a document in another form, the paragraphs that give the statement, the proof and
the mapping), compared up to line wrapping, line numbers, dates of corrections and status labels (any wording that marks
a result as UNVERIFIED or as waiting for Sarang's check under D-12, and the status name that replaces it; the test of
the Status lines, `tests/test_d62_records.py`, which comes with the first Status line, fixes the patterns). The mapped
functions are the functions and module-level constants that the code mapping names; a mapping that names a file or a
class means every function and module-level constant in it. The code mapping names every function and module-level
constant of the package that a statement or a step of the proof relies on, and the review checks that it does. The
source of a mapped function is compared up to the same status labels where they stand in a comment, a docstring or an
assumption string. The evidence commit is the commit named in the run record of the machine check. A derivation document
in `docs/proofs/` has the status `Verified under D-62` at a commit (the carrying commit) when its content and the source
of every mapped function are the same at the carrying commit as at the evidence commit, and when three kinds of evidence
exist.

First, a machine check. A verify script that computes its reference values in exact rational arithmetic, or with at
least 50 significant digits where a reference value is irrational (the precision named in the run record), exercises
every numbered statement of the document and has at least one detected negative control for each statement and for each
term added or corrected after a GAP or ERROR. An exception is a statement that is not exercised or a term without a
control, never a control that was not detected, and each exception is named with its reason in the Status line. The
script has a run record in `docs/proofs/runs/`, made from a clean checkout; where a document has several run records,
the Status line names the one it rests on. The record names the commit at which it was made, which is the evidence
commit, and the environment; the machine check is evidence for that environment, and library behaviour that a proof
models is a hypothesis of the document.

Second, an independent re-derivation. A derivation was written from the statement and the code before the original proof
was read, in a context that did not contain that proof, together with an adversarial script; a control of that script
that is not detected, or cannot fire, is reported in the VERDICTS.md row and does not count. Independent means only this
order and this separation of context; it does not mean that a different person wrote it. Its verdict in
`docs/proofs/VERDICTS.md` is AGREES or AGREES-WITH-REMARKS. A verdict GAP or ERROR counts only after the gap or error
was resolved in the document, in the code or in both, and the resolution was checked by a further independent
re-derivation whose own verdict is AGREES or AGREES-WITH-REMARKS. The re-derivation was written for the content and the
mapped functions as they are at the evidence commit, or every later change of them was checked by a further independent
re-derivation of the changed part and of every statement and step that uses it; the VERDICTS.md row or the independent
document it names gives the commit of each re-derivation. A change that was not so checked needs a renewed re-derivation
of the whole document before it has the status.

Third, a review. A review round whose task named the document and its mapped functions, and in which three reviewers
read both in full (or a named part, with the earlier round that read the rest, which is unchanged since the head of that
round), ended with three APPROVE verdicts for a head at which the content of the document and the source of the mapped
functions are the same as at the carrying commit. A change made for a nit of the approving round that changes the
content or a mapped function needs the next round. The round is recorded in the review ledger of the private record (see
`docs/project/README.md`). Each round that a Status line cites is also listed, with its head, its three verdicts and the
documents it covered, in `docs/proofs/REVIEW_ROUNDS.md`, so that a reader can check the citation without the ledger.

Every remark of the re-derivations and the review, nits of the approving round included, is either resolved or named in
the Status line as an open condition, and the Status line or the VERDICTS.md row says so. A remark is resolved when the
document or the code was changed for it, or when the VERDICTS.md row (for a review remark, the response to it) records
that it needs no change and why. A condition may be named only if it is a hypothesis stated in the document's statement
that the code does not enforce or checks only in part. A statement that is false without a hypothesis the document does
not yet state has a GAP until that hypothesis is stated, and a document with an open GAP or ERROR does not have the
status. The status belongs to the document as a whole. A statement that a proof or the code mapping uses from another
derivation document is either covered by that document's status at the same carrying commit, or named in a 'rests on'
field of the Status line with its document; the status then says nothing about that statement. Both cases are evaluated
at every commit: a named statement ends the status when the content of its document changes after the evidence commit of
this status, or when the statement gets a counterexample, and the field names the document at that commit. Wherever the
status of a document with a non-empty 'rests on' field is reported outside its Status line (a VERDICTS.md row, a table,
or the code marker that replaces UNVERIFIED), the statements it rests on are named there too. A later change of the
content or of the source of a mapped function ends the status until the evidence is renewed. A counterexample to a
statement ends the status of its document at once. A Lean theorem at any level K is reported next to this evidence and
does not replace any part of it.

No person has checked any of the three kinds of evidence. None of them is a check by Sarang Vehale, and level H of
`docs/project/README.md` (checked by a named person) is not claimed.

## What changes

The Status section of a document that meets the rule (section 6 of the D-59 form, or the paragraph directly under the
title where a document has no such section) opens with a line of this form (the bracketed part may repeat; the date is
the day the last of the three kinds of evidence was complete):

```
Status: Verified under D-62 on <date>; content and mapped functions identical to <evidence commit> (machine check:
docs/proofs/runs/<file>; independent re-derivation: VERDICTS.md row <document>, <verdict> at <commit>[; further
re-derivation: <file>, <verdict> at <commit>]...; machine-check exceptions: <none, or each named with its reason>;
review: round <n>[, <earlier round> for <part>]; rests on: <none, or each statement with its document at <commit>>;
remarks: all resolved except the open conditions; open conditions: <none, or each one named>).
Not a human check.
```

A document that does not meet the rule keeps the wording `UNVERIFIED (D-12)`, names the missing kind of evidence in one
sentence, and the CHANGELOG of every release lists it. This sentence is required from the release that first gives a
document the status; the change that relabels the documents adds it to every document without the status, and until then
the Status sections keep their text. A test, added with the first Status line, checks the mechanical conditions of every
Status line: the sameness of content and mapped functions with the evidence commit, the run record and its result, the
VERDICTS.md row, and the round in `docs/proofs/REVIEW_ROUNDS.md`.

Until a document is relabelled, the wording of D-12 stays wherever it describes that document: in README.md,
CONTRIBUTING.md, GOVERNANCE.md, `docs/theory.md`, `docs/what_certified_means.md`, `docs/SCOPE_MATRIX.md`,
`docs/limitations.md`, comments of the code and the assumption strings of certificates. Relabelling an assumption string
changes the text of a certificate, not its status or its numbers; such a change is made in a release whose CHANGELOG
names the statements whose text changes. The same change rewrites the statement of the rule in CONTRIBUTING.md and
`docs/theory.md`. The decision concerns the derivation documents of `docs/proofs/`; the rule of `GOVERNANCE.md` that a
contribution by others needs a second reader is not changed by it.

## Alternatives considered

Keeping D-12 unchanged would have released 3.4.0 and the paper with all 28 derivation documents of 3 December 2026
marked as not established, although each had a machine check and 26 had an independent re-derivation. Option B of the
proposal of 11 November 2026 (a review of the Lean statement) covers only the statements that have a Lean theorem.
Counting a machine check alone was rejected, because the independent re-derivations found statements or code that were
wrong as written while their verify scripts passed: the corollary of C-12 without an underflow hypothesis, Theorem U5 of
`int05_underflow.md`, and the crossing interval of `E-04_parameter_intervals.md`.

## When it is reopened

The decision is reopened if a document with the status is found to be false for a reason that its verify script, its
independent re-derivation and its review all missed, or if an author's own check finds an error in such a document.
