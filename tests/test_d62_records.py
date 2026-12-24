"""The records of the proof-gap track of 3.4.0 (branch docs/d62-proofs) and the gate of decision D-62.

The ten GAP and ERROR rows of docs/proofs/VERDICTS.md carry their resolution and the verdict of its re-derivation;
C-07b and D-03 have rows, independent re-derivations, adversarial scripts and run records. The status phrase of D-62
stands only in a Status line of the form the decision gives, and every Status line in that form, or in the form that
names legs (1) and (2), is checked by tools/run_record.py: the run record (made by the tool from a clean checkout of
the named commit, exit status 0, its reference arithmetic named, the summary line of a run without violations, every
counted negative control detected), the fingerprints of the verify script, of the content (sections 1 to 3 up to
wrapping, line numbers, dates and status labels) and of the mapped functions and constants against the tree, the
verdict against the VERDICTS row (a GAP or ERROR only with a further re-derivation that agrees), the commit of each
re-derivation (given by the row or the independent document; the content and the mapped functions at the last one
equal those of the tree) and, for the full form, the round in docs/proofs/REVIEW_ROUNDS.md with three APPROVE verdicts
for a head with the same content and mapped functions and with the document among those it covered. Round, date and
commits are read from the Status line, not fixed here."""
import importlib.util
import os
import re
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROOFS = os.path.join(ROOT, "docs", "proofs")
TRACK = ["C-04_correlation_lift", "C-07b_spectral_bounds", "D-02_matrix-free", "D-03_ozaki_draft",
         "E-04_parameter_intervals", "E-05_variational", "E-07_davis_kahan", "fp_modulus-up", "int05_underflow",
         "s4_quantum-numbers", "thm1_fp-accounting", "c12_labels"]
E04 = "docs/proofs/E-04_parameter_intervals.md"
# module-level constants that mapped functions use but no statement or step relies on, with the reason (D-62: the code
# mapping names every function and constant that a statement or a step relies on)
NOT_RELIED_ON = {
    "_CHUNK": "chunk size of a loop; the result does not depend on it",
    "_SCAN_CHUNK_BYTES": "chunk size of the underflow scan; the result does not depend on it",
    "EXACT_GRAM_BUDGET": "a work budget that decides whether a path runs, not what it computes",
    "DEFAULT_MAX_DIM": "a size limit that refuses large inputs, not a bound",
    "DEFAULT_BLOCK_MB": "memory per block of columns; the bounds hold for every division into blocks",
    "MPS_MAX_DIM": "a size limit that refuses large inputs, not a bound",
    "DEFAULT_MAX_SLICES": "a default of an argument, passed explicitly where a bound depends on it",
    "NONHERMITIAN_KINDS": "the names of the accepted claim kinds",
    "UNVERIFIED": "a status label written into records",
    "STANDARD_MODEL": "text of an assumption string",
    "UNDERFLOW_MODEL": "text of an assumption string",
    "DERIVATION": "text of an assumption string",
    "CLUSTER_RECORD": "a record layout",
    "NONFINITE_NOTE": "text of a note",
    "_SEP_NOTE": "text of a note",
    "RECORD_STATUSES": "the names of record statuses",
}
NOT_RELIED_ON_SUFFIX = ("_SCHEMA", "_STATEMENT_IDS")


def _tool():
    spec = importlib.util.spec_from_file_location("run_record", os.path.join(ROOT, "tools", "run_record.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git_history():
    """True when ROOT is the top of a git checkout with its full history: the checks of the Status lines read the
    commits they name. A copy of the tracked files without git (the copies of the E6 mutation run) has neither. git is
    found as tools/run_record.py finds it (the variable GIT, else git on the PATH)."""
    try:
        out = subprocess.run([os.environ.get("GIT", "git"), "-C", ROOT, "rev-parse", "--show-toplevel",
                              "--is-shallow-repository"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False
    lines = out.stdout.split("\n")
    return (out.returncode == 0 and len(lines) >= 2 and lines[1].strip() == "false"
            and os.path.normcase(os.path.realpath(lines[0].strip())) == os.path.normcase(os.path.realpath(ROOT)))


# CERTIFY_ED_REQUIRE_HISTORY=1 (set in CI and in the test step of an evidence run) turns the skip into a run, so that a
# checkout without history fails these tests instead of skipping them silently
needs_history = pytest.mark.skipif(not _git_history() and os.environ.get("CERTIFY_ED_REQUIRE_HISTORY") != "1",
                                   reason="needs a git checkout with its history (the Status lines name commits)")


RR = _tool()


def _read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read().replace("\r\n", "\n")


def _rows():
    return [line for line in _read("docs/proofs/VERDICTS.md").splitlines() if line.startswith("| ") and ".md |" in line]


def test_gap_and_error_rows_carry_their_resolution():
    docs = ["C-04_correlation_lift.md", "E-04_parameter_intervals.md", "E-07_davis_kahan.md", "int05_underflow.md",
            "thm1_fp-accounting.md", "E-05_variational.md", "D-02_matrix-free.md", "fp_modulus-up.md",
            "s4_quantum-numbers.md", "c12_labels.md"]
    rows = _rows()
    for doc in docs:
        row = [r for r in rows if r.startswith("| " + doc + " |")]
        assert len(row) == 1, doc
        assert ("| GAP |" in row[0] or "| ERROR |" in row[0]), doc        # the old verdict stays
        assert "re-derived" in row[0] or "Re-derivation of the completion" in row[0], doc


def test_c07b_and_d03_have_rows_and_files():
    rows = _rows()
    for doc, script in (("C-07b_spectral_bounds", "adversarial_C-07b_spectral_bounds"),
                        ("D-03_ozaki_draft", "adversarial_D-03_ozaki_draft")):
        row = [r for r in rows if r.startswith("| " + doc + ".md |")]
        assert len(row) == 1 and "| AGREES-WITH-REMARKS |" in row[0], doc
        for path in (os.path.join(PROOFS, "independent", doc + ".md"),
                     os.path.join(PROOFS, "independent", script + ".py"),
                     os.path.join(PROOFS, "runs", script + ".txt")):
            assert os.path.exists(path), path
        text = _read(f"docs/proofs/independent/{doc}.md")
        assert "UNVERIFIED (D-12)" in text and "## Comparison with section 2" in text


def _proof_documents():
    out = []
    for folder, _, files in os.walk(PROOFS):
        out += [os.path.relpath(os.path.join(folder, name), ROOT).replace(os.sep, "/") for name in files
                if name.endswith(".md")]
    return sorted(out)


@needs_history
def test_the_phrase_of_d62_stands_only_in_status_lines_that_pass_the_check():
    for document in _proof_documents():
        form, problems = RR.check_document(document)
        assert problems == [], (document, problems)
        if RR.PHRASE in " ".join(_read(document).split()).lower():
            assert form == "final", document


@needs_history
def test_each_document_of_the_track_states_its_d62_form():
    """Each of the twelve documents names legs (1) and (2) of D-62 or carries the full status line (c12_labels too
    since stage 2 of 3.4.0: Lemma F of labels_underflow.md replaced the no-underflow hypothesis INT-01, which the code
    checked in part, by a condition the code enforces)."""
    for doc in TRACK:
        document = f"docs/proofs/{doc}.md"
        form, problems = RR.check_document(document)
        assert problems == [], (doc, problems)
        assert form in ("final", "interim"), doc


def test_each_document_of_the_track_has_mapped_functions_and_a_record_for_each():
    for doc in TRACK:
        text = _read(f"docs/proofs/{doc}.md")
        assert len(RR.mapped_functions(text)) >= 5, doc
        run = re.search(r"machine check: docs/proofs/runs/(\S+?)[;)]", RR.status_paragraph(text)).group(1)
        rec = RR.parse_record(_read("docs/proofs/runs/" + run))
        expected = {"script " + rec["command"].split()[1], f"content docs/proofs/{doc}.md"}
        assert set(rec["fingerprints"]) == expected | {"function " + f for f in RR.mapped_functions(text)}, doc


def test_the_mappings_name_the_constants_their_functions_use():
    """Every module-level constant that a mapped function of its own module uses is named too, unless it is listed
    above as one on which no statement or step relies."""
    for doc in TRACK:
        mapped = set(RR.mapped_functions(_read(f"docs/proofs/{doc}.md")))
        for entry in sorted(mapped):
            path, qual = entry.split("::")
            source = _read(path)
            constants = {n for n, kind in RR._module_definitions(source) if kind == "constant"}
            body = RR.definition_source(source, qual) or ""
            for name in sorted(set(re.findall(r"\b[A-Za-z_]\w*\b", body)) & constants - {qual}):
                if name in NOT_RELIED_ON or name.endswith(NOT_RELIED_ON_SUFFIX):
                    continue
                assert f"{path}::{name}" in mapped, (doc, entry, name)


def _e04():
    text = _read(E04)
    assert RR.check_document(E04)[1] == []
    run = re.search(r"machine check: docs/proofs/runs/(\S+?);", RR.status_paragraph(text)).group(1)
    return text, _read("docs/proofs/runs/" + run)


def test_the_gate_rejects_the_phrase_outside_its_status_line():
    """Review round 17: a corollary of c12 called verified, a document outside the track calling itself verified, a
    status line without evidence (C F33-4 g1 and g2, B F33-2)."""
    c12 = _read("docs/proofs/c12_labels.md") + "\nCorollary C12 is verified under D-62.\n"
    assert RR.check_document("docs/proofs/c12_labels.md", text=c12)[1]
    thm2 = _read("docs/proofs/thm2_polar-factor.md") + "\nThis document is Verified under D-62.\n"
    assert RR.check_document("docs/proofs/thm2_polar-factor.md", text=thm2)[1]
    appa = _read("docs/proofs/appA_model-shift.md") + "\nStatus: Verified under D-62 on 2026-12-08 (no record).\n"
    assert RR.check_document("docs/proofs/appA_model-shift.md", text=appa)[1]


@needs_history
def test_the_gate_reads_the_result_of_the_record():
    """A violation in the summary, a control detected in no case, a run with tracked changes (C F33-4 g3, A F33-7)."""
    text, record = _e04()
    seven = re.sub(r"(?m)^TOTAL: (\d+) cases, 0 violations", r"TOTAL: \1 cases, 7 violations", record)
    assert seven != record and RR.check_document(E04, text=text, record=seven)[1]
    missed = re.sub(r"detected in \d+ cases", "detected in 0 cases", record, count=1)
    assert missed != record and RR.check_document(E04, text=text, record=missed)[1]
    dirty = record.replace("tracked changes: none", "tracked changes: yes")
    assert RR.check_document(E04, text=text, record=dirty)[1]
    unnamed = re.sub(r"(?m)^reference arithmetic: .*$", "reference arithmetic: not named", record)
    assert unnamed != record and RR.check_document(E04, text=text, record=unnamed)[1]


@needs_history
def test_the_gate_compares_the_verdict_and_the_re_derivations_with_the_row():
    """A verdict word that is not the row's (C F33-4 g4), an ERROR without a further re-derivation, a last
    re-derivation at a commit whose content is not that of the tree, and a GAP that no later re-derivation follows."""
    text, record = _e04()
    wrong = re.sub(r"(row\s+E-04_parameter_intervals,\s+)ERROR(\s+at)", r"\1AGREES\2", text)
    assert wrong != text and RR.check_document(E04, text=wrong, record=record)[1]
    alone = re.sub(r";\s+further\s+re-derivation:\s+\S+,\s+[A-Z-]+\s+at\s+[0-9a-f]+", "", text)
    assert alone != text and RR.check_document(E04, text=alone, record=record)[1]
    fields = RR.parse_status(RR.status_paragraph(text))
    last = fields["further"][-1][2]
    stale = re.sub(r"at\s+" + last + ";", "at 036e388;", text)
    problems = RR.check_document(E04, text=stale, record=record)[1]
    assert stale != text and any("differs at the last re-derivation" in p for p in problems), problems
    gap = re.sub(r"(further\s+re-derivation:\s+\S+,\s+)[A-Z-]+(\s+at\s+" + last + ";)", r"\1GAP\2", text)
    problems = RR.check_document(E04, text=gap, record=record)[1]
    assert gap != text and any("not followed by a further re-derivation that agrees" in p for p in problems), problems


@needs_history
def test_the_gate_ties_the_record_to_the_content_and_the_mapped_functions():
    text, record = _e04()
    assert RR.check_document(E04, text=text, record=record)[1] == []
    changed = text.replace("## 1 Statement\n", "## 1 Statement\n\nAn added sentence.\n", 1)
    assert changed != text
    assert any("fingerprint content" in p for p in RR.check_document(E04, text=changed, record=record)[1])
    key = "fingerprint function certify_ed/sweep.py::certified_crossing_interval: "
    line = next(item for item in record.split("\n") if item.startswith(key))
    forged = record.replace(line, key + "0" * 64)
    assert any("certified_crossing_interval" in p for p in RR.check_document(E04, text=text, record=forged)[1])
    key = "fingerprint function certify_ed/fp.py::_GUARD: "
    line = next(item for item in record.split("\n") if item.startswith(key))
    assert any("_GUARD" in p for p in RR.check_document(E04, text=text, record=record.replace(line, key + "0" * 64))[1])


def test_the_content_is_sections_1_to_3_up_to_wrapping_line_numbers_dates_and_labels():
    text = _read("docs/proofs/E-07_davis_kahan.md")
    text = text.replace("(b): `commutator_bound` (since", "(b): `commutator_bound` (davis_kahan.py 55–80) (since", 1)
    base = RR.content_fingerprint(text)
    assert "(davis_kahan.py 55–80)" in text
    assert RR.content_fingerprint(text.replace("(davis_kahan.py 55–80)", "(davis_kahan.py 56–82)")) == base
    head, sep, _ = text.partition("## 4 Computational verification")
    assert RR.content_fingerprint(head + sep + "\n\nAnything.\n") == base
    k = text.index("\n", text.index("**Lemma 3"))
    assert RR.content_fingerprint(text[:k] + " " + text[k + 1:]) == base
    assert "2026-11-18" in head
    labelled = text.replace("**Correction (2026-11-18), complex moduli.**", "**Correction (2026-11-18), complex moduli; UNVERIFIED (D-12).**", 1)
    assert labelled != text and RR.content_fingerprint(labelled) == RR.content_fingerprint(labelled.replace("UNVERIFIED (D-12)", "Verified under D-62"))
    assert RR.content_fingerprint(text.replace("2026-11-18", "2026-12-24", 1)) == base
    assert RR.content_fingerprint(text.replace("every bound is rounded up", "every bound is rounded down", 1)) != base


def test_a_file_named_in_a_mapping_maps_every_function_in_it():
    mapped = set(RR.mapped_functions(_read("docs/proofs/E-07_davis_kahan.md")))
    module = _read("certify_ed/davis_kahan.py")
    functions = {n for n, kind in RR._module_definitions(module) if kind == "function"}
    assert {f"certify_ed/davis_kahan.py::{n}" for n in functions} <= mapped
    assert "certify_ed/fp.py::_GUARD" in mapped and "certify_ed/fp.py::up" in mapped


def _evidence(fields):
    """The evidence part of a Status line from its parsed fields, the same in the interim and in the full form."""
    chain = "".join(f"; further re-derivation: {f}, {v} at {c}" for f, v, c in fields["further"])
    return (f"content and mapped functions identical to {fields['commit']} (machine check: docs/proofs/runs/"
            f"{fields['run']}; independent re-derivation: VERDICTS.md row {fields['row']}, {fields['verdict']} at "
            f"{fields['at']}{chain}; machine-check exceptions: {fields['exceptions']}")


def _with_status(text, line):
    """The document with its Status line (interim or full, wrapped over several lines) replaced by line."""
    lines = text.split("\n")
    after = text[:text.index("## 6")].count("\n")
    start = next(k for k, s in enumerate(lines) if s.startswith("Status:") and k > after)
    end = next(k for k in range(start, len(lines) + 1) if k == len(lines) or not lines[k].strip())
    return "\n".join(lines[:start] + [line] + lines[end:])


def _final_e04(rests, round_="T1"):
    """The Status line of E-04, interim or full in the tree (reviewers A and C, round 17b), turned into a full one
    that cites a round of the test's own table."""
    text, record = _e04()
    fields = RR.parse_status(RR.status_paragraph(text))
    line = (f"Status: Verified under D-62 on 2026-12-09; {_evidence(fields)}; review: round {round_}; rests on: "
            f"{rests}; remarks: all resolved except the open conditions; open conditions: none). Not a human check.")
    rounds = (f"| {round_} | docs/d62-proofs | {fields['commit']} | E-04_parameter_intervals | APPROVE | APPROVE | "
              "APPROVE | 2026-12-09 |")
    return _with_status(text, line), record, rounds, fields["commit"]


def _without_status(name):
    """The document as it would stand without the status of D-62; every document of the tree has it since 3.5.0, so the
    negative controls of the 'rests on' field remove it."""
    return _with_status(_read(f"docs/proofs/{name}.md"), "Status: derived; the evidence of D-62 is not complete.")


def _all_rests(name, commit, documents=None):
    """A 'rests on' field that names every document the content of name names, and every cited THEORY_ONLY label. A
    named document whose content changed after commit cannot be named there; it stands in documents (when given) with
    a full Status line, the other way the check accepts (review round 17c changed fp_modulus-up.md)."""
    text = _read(f"docs/proofs/{name}.md")
    parts = []
    for n in RR.named_documents(text, RR.ROOT, name):
        other = _read(f"docs/proofs/{n}.md")
        if documents is not None and RR._content_at(RR.ROOT, n, commit) != RR.content_fingerprint(other):
            f = RR.parse_status(RR.status_paragraph(other))
            documents[n] = _with_status(other, f"Status: Verified under D-62 on 2026-12-12; {_evidence(f)}; review: "
                                        "round T1; rests on: none; remarks: all resolved except the open conditions; "
                                        "open conditions: none). Not a human check.")
            continue
        parts.append(f"the statements used of {n}.md at {commit}")
    parts += [f"{label} of docs/theory.md (no derivation document)" for label in RR.cited_labels(text)
              if label in RR.THEORY_ONLY]
    return ", ".join(parts)


@needs_history
def test_the_full_status_line_needs_a_listed_round_with_three_approvals_covering_the_document():
    commit = RR.parse_status(RR.status_paragraph(_e04()[0]))["commit"]
    final, record, _, _ = _final_e04(_all_rests("E-04_parameter_intervals", commit), "99")
    approved = (RR._git(ROOT, "rev-parse", "HEAD") or "0000000").strip()
    table = ("| Round | Branch | Approved head | Documents covered | Reviewer A | Reviewer B | Reviewer C | Date |\n"
             "|---|---|---|---|---|---|---|---|\n")
    form, problems = RR.check_document(E04, text=final, record=record, rounds=table)
    assert form == "final" and any("round 99 is not listed" in p for p in problems)
    row = (f"| 99 | docs/d62-proofs | {approved} | E-04_parameter_intervals | APPROVE | APPROVE | REQUEST_CHANGES "
           "| x |\n")
    assert any("three APPROVE" in p for p in RR.check_document(E04, text=final, record=record, rounds=table + row)[1])
    three = table + row.replace("REQUEST_CHANGES", "APPROVE")
    assert RR.check_document(E04, text=final, record=record, rounds=three)[1] == []
    other = three.replace("| E-04_parameter_intervals |", "| E-05_variational |")
    assert any("among the documents" in p for p in RR.check_document(E04, text=final, record=record, rounds=other)[1])
    # the cell is a list of names, not a string to search (review round 17c, reviewer B): a longer name that contains
    # the document's name does not count, a list with the document does
    longer = three.replace("| E-04_parameter_intervals |", "| E-04_parameter_intervals_appendix, E-05_variational |")
    assert any("among the documents" in p for p in RR.check_document(E04, text=final, record=record, rounds=longer)[1])
    listed = three.replace("| E-04_parameter_intervals |", "| E-05_variational.md, E-04_parameter_intervals.md |")
    assert RR.check_document(E04, text=final, record=record, rounds=listed)[1] == []


def test_the_documents_cell_of_a_round_is_split_into_names():
    assert RR.round_documents("C-04_correlation_lift, D-02_matrix-free.md and s4_quantum-numbers") == [
        "C-04_correlation_lift", "D-02_matrix-free", "s4_quantum-numbers"]
    assert RR.round_documents("E-04_parameter_intervals") == ["E-04_parameter_intervals"]


def test_an_apostrophe_s_is_not_a_prime():
    """Review round 17c, reviewer C: "Theorem 2's bound" cites Theorem 2, not Theorem 2′; an apostrophe that no letter
    follows is still read as a prime."""
    assert RR.cited_labels("## 2 Proof\n\nBy Theorem 2's bound.\n") == ["Theorem 2"]
    assert RR.cited_labels("## 2 Proof\n\nBy Proposition 16' and Theorem 8's corollary.\n") == ["Proposition 16′", "Theorem 8"]
    assert RR.cited_labels("## 2 Proof\n\nBy Lemmas 3 and 5, and Theorem 2's form.\n") == ["Theorem 2"]


@needs_history
def test_the_rests_on_field_is_checked():
    """Reviewer C F34-C-14: every derivation document named in the content of a document with the status has the
    status in the same tree or is named under 'rests on'; each commit there is the evidence commit; the content of each
    named document is unchanged since then. Negative controls: a named document left out, another commit, a changed
    document; and the other branch: a named document that has the status needs no entry."""
    probe = _final_e04("x")[3]
    named = RR.named_documents(_read(E04), RR.ROOT, "E-04_parameter_intervals")
    assert {"appA_model-shift", "cor5_pairing", "fp_modulus-up"} <= set(named), named
    rests = ", ".join(f"the statements used of {n}.md at {probe}" for n in named)
    full, record, rounds, ev = _final_e04(rests)
    assert RR.check_document(E04, text=full, record=record, rounds=rounds) == ("final", [])
    left = full.replace(f"the statements used of appA_model-shift.md at {ev}, ", "")
    problems = RR.check_document(E04, text=left, record=record, rounds=rounds,
                                 documents={"appA_model-shift": _without_status("appA_model-shift")})[1]
    assert any("appA_model-shift.md is named in the content but neither" in p for p in problems), problems
    other = full.replace(f"appA_model-shift.md at {ev}", "appA_model-shift.md at a787a29")
    problems = RR.check_document(E04, text=other, record=record, rounds=rounds)[1]
    assert any("not at the evidence commit" in p for p in problems), problems
    changed = _read("docs/proofs/appA_model-shift.md").replace("## 1 ", "## 1 Changed. ", 1) + "\n"
    changed = changed.replace("\n## 2", "\nA sentence added to the statement.\n\n## 2", 1)
    problems = RR.check_document(E04, text=full, record=record, rounds=rounds,
                                 documents={"appA_model-shift": changed})[1]
    assert any("appA_model-shift.md, named under 'rests on', changed after" in p for p in problems), problems
    carried = full.replace(f", the statements used of fp_modulus-up.md at {ev}", "")
    assert RR.check_document(E04, text=carried, record=record, rounds=rounds,
                             documents={"fp_modulus-up": _without_status("fp_modulus-up")})[1]
    status = "Status: Verified under D-62 on 2026-12-09; " + RR.status_paragraph(full).split("2026-12-09; ", 1)[1]
    fp_text = _with_status(_read("docs/proofs/fp_modulus-up.md"), status)
    assert RR.parse_status(RR.status_paragraph(fp_text))["form"] == "final"
    assert RR.check_document(E04, text=carried, record=record, rounds=rounds,
                             documents={"fp_modulus-up": fp_text})[1] == []


# (document, the entry left out of its 'rests on' field, the problem the check must report)
CITED = [
    ("D-03_ozaki_draft", "thm2_polar-factor.md", "thm2_polar-factor.md is named in the content (as Theorem 2)"),
    ("int05_underflow", "thm8_rho.md", "thm8_rho.md is named in the content (as Theorem 8)"),
    ("E-04_parameter_intervals", "cor5_pairing.md", "cor5_pairing.md is named in the content (as Corollary 5)"),
    ("E-05_variational", "cor5_pairing.md", "cor5_pairing.md is named in the content (as Corollary 5)"),
    ("C-04_correlation_lift", "thm6_projector.md", "thm6_projector.md is named in the content"),
]


@needs_history
def test_the_rests_on_field_sees_statements_cited_by_label():
    """Reviewers A, B and C, round 17b: a statement of another document cited by its label (Theorem 2, Theorem 2′,
    Theorem 8, Corollary 5, Proposition 15, ...) counts like its file, and a statement of docs/theory.md without a
    derivation document is named under 'rests on' by its label. Five negative controls: each omission of round 17b."""
    for name, entry, problem in CITED:
        path = f"docs/proofs/{name}.md"
        text = _read(path)
        commit = RR.parse_status(RR.status_paragraph(text))["commit"]
        documents = {}
        rests = _all_rests(name, commit, documents)
        fields = {"commit": commit, "rests": rests, "rests_on": RR._REST.findall(rests)}
        assert RR.check_rests_on(path, fields, text, documents=documents) == [], name
        kept = [p for p in rests.split(", ") if entry not in p]
        assert len(kept) == len(rests.split(", ")) - 1, (name, entry)
        less = ", ".join(kept)
        fields = {"commit": commit, "rests": less, "rests_on": RR._REST.findall(less)}
        other = entry[:-len(".md")]
        assert RR.check_rests_on(path, fields, text, documents=documents) == [], (name, entry)       # it has the status
        documents[other] = _without_status(other)
        assert any(problem in p for p in RR.check_rests_on(path, fields, text, documents=documents)), (name, entry)


def test_documents_named_only_as_users_are_declared_as_such():
    """Reviewer A, round 17b: fp_modulus-up names the documents that use the upper moduli; a 'rests on' field can
    declare them as users only, and without the declaration the check reports them."""
    path = "docs/proofs/fp_modulus-up.md"
    text = _read(path)
    commit = RR.parse_status(RR.status_paragraph(text))["commit"]
    named = RR.named_documents(text, RR.ROOT, "fp_modulus-up")
    assert "C-07_moments" in named and "thm2_polar-factor" not in named
    users = ", ".join(f"{n}.md" for n in named)
    rests = f"none ({users} are named in the content as users of this document only)"
    fields = {"commit": commit, "rests": rests, "rests_on": RR._REST.findall(rests)}
    assert RR.check_rests_on(path, fields, text) == []
    fewer = rests.replace("C-07_moments.md, ", "")
    fields = {"commit": commit, "rests": fewer, "rests_on": RR._REST.findall(fewer)}
    problems = RR.check_rests_on(path, fields, text, documents={"C-07_moments": _without_status("C-07_moments")})
    assert any("C-07_moments.md is named in the content but neither" in p for p in problems), problems


def test_a_comparison_that_cannot_be_made_is_a_problem():
    """Reviewer A, round 17b: without the commit in the repository the check reports that it could not compare."""
    current = {"content docs/proofs/E-04_parameter_intervals.md": "0"}
    problems = RR._same_at(RR.ROOT, "0123456789abcdef0123456789abcdef01234567", current, "the last re-derivation")
    assert problems and "not checked" in problems[0]
    fields = {"commit": "0123456", "rests": "the statements used of cor5_pairing.md at 0123456",
              "rests_on": [("cor5_pairing", "0123456")]}
    assert any("not checked" in p for p in RR.check_rests_on(E04, fields, _read(E04)))
