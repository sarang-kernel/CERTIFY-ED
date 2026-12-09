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
    "MPS_MAX_DIM": "a size limit that refuses large inputs, not a bound",
    "DEFAULT_MAX_SLICES": "a default of an argument, passed explicitly where a bound depends on it",
    "NONHERMITIAN_KINDS": "the names of the accepted claim kinds",
    "UNVERIFIED": "a status label written into records",
    "STANDARD_MODEL": "text of an assumption string",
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


def test_the_phrase_of_d62_stands_only_in_status_lines_that_pass_the_check():
    for document in _proof_documents():
        form, problems = RR.check_document(document)
        assert problems == [], (document, problems)
        if RR.PHRASE in " ".join(_read(document).split()).lower():
            assert form == "final", document


def test_each_document_of_the_track_states_its_d62_form():
    """Eleven documents name legs (1) and (2) of D-62 or carry the full status line; c12_labels keeps UNVERIFIED (D-12),
    names the missing leg (2) and cites a record of its machine check that passes."""
    for doc in TRACK:
        document = f"docs/proofs/{doc}.md"
        form, problems = RR.check_document(document)
        assert problems == [], (doc, problems)
        if doc == "c12_labels":
            status = RR.status_paragraph(_read(document))
            assert form == "none" and status.startswith("Status: UNVERIFIED (D-12). Leg (2) of D-62 is missing:")
            run = re.search(r"machine check: docs/proofs/runs/(\S+?)\)", status).group(1)
            assert RR.check_record(document, run)[0] == [], run
        else:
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
    base = RR.content_fingerprint(text)
    assert "(davis_kahan.py 53–78)" in text
    assert RR.content_fingerprint(text.replace("(davis_kahan.py 53–78)", "(davis_kahan.py 54–80)")) == base
    head, sep, _ = text.partition("## 4 Computational verification")
    assert RR.content_fingerprint(head + sep + "\n\nAnything.\n") == base
    k = text.index("\n", text.index("**Lemma 1"))
    assert RR.content_fingerprint(text[:k] + " " + text[k + 1:]) == base
    assert "UNVERIFIED (D-12)" in head and "2026-11-18" in head
    assert RR.content_fingerprint(text.replace("UNVERIFIED (D-12)", "Verified under D-62", 1)) == base
    assert RR.content_fingerprint(text.replace("2026-11-18", "2026-12-24", 1)) == base
    assert RR.content_fingerprint(text.replace("Frobenius form", "spectral form", 1)) != base


def test_a_file_named_in_a_mapping_maps_every_function_in_it():
    mapped = set(RR.mapped_functions(_read("docs/proofs/E-07_davis_kahan.md")))
    module = _read("certify_ed/davis_kahan.py")
    functions = {n for n, kind in RR._module_definitions(module) if kind == "function"}
    assert {f"certify_ed/davis_kahan.py::{n}" for n in functions} <= mapped
    assert "certify_ed/fp.py::_GUARD" in mapped and "certify_ed/fp.py::up" in mapped


def test_the_full_status_line_needs_a_listed_round_with_three_approvals_covering_the_document():
    text, record = _e04()
    status = RR.status_paragraph(text)
    evidence = status[status.index("content and mapped functions identical to"):status.index("). Leg (3) is missing")]
    line = (f"Status: Verified under D-62 on 2026-12-09; {evidence}; review: round 99; remarks: all resolved except "
            "the open conditions; open conditions: none). Not a human check.")
    head, sep, _ = text.partition("## 6 Status")
    final = head + sep + "\n\n" + line + "\n"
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


def _final_e04(rests):
    """The interim Status line of E-04 turned into a full one that cites a round of the test's own table."""
    text, record = _e04()
    fields = RR.parse_status(RR.status_paragraph(text))
    head = re.search(r"Status: UNVERIFIED \(D-12\)\.\s+Legs\s+\(1\)\s+and\s+\(2\)\s+of\s+D-62\s+hold;", text)
    tail = re.search(r"\)\.\s+Leg\s+\(3\)\s+is\s+missing:[^.]*\.", text)
    full = (text[:head.start()] + "Status: Verified under D-62 on 2026-12-09;" + text[head.end():tail.start()]
            + f"; review: round T1; rests on: {rests}; remarks: all resolved except the open conditions; open "
            + "conditions: none). Not a human check." + text[tail.end():])
    rounds = (f"| T1 | docs/d62-proofs | {fields['commit']} | E-04_parameter_intervals | APPROVE | APPROVE | APPROVE "
              "| 2026-12-09 |")
    return full, record, rounds, fields["commit"]


def test_the_rests_on_field_is_checked():
    """Reviewer C F34-C-14: every derivation document named in the content of a document with the status has the
    status in the same tree or is named under 'rests on'; each commit there is the evidence commit; the content of each
    named document is unchanged since then. Negative controls: a named document left out, another commit, a changed
    document; and the other branch: a named document that has the status needs no entry."""
    probe = _final_e04("x")[3]
    named = RR.named_documents(_read(E04), RR.ROOT, "E-04_parameter_intervals")
    assert named == ["appA_model-shift", "fp_modulus-up"], named
    rests = ", ".join(f"the statements used of {n}.md at {probe}" for n in named)
    full, record, rounds, ev = _final_e04(rests)
    assert RR.check_document(E04, text=full, record=record, rounds=rounds) == ("final", [])
    left = full.replace(f"the statements used of appA_model-shift.md at {ev}, ", "")
    problems = RR.check_document(E04, text=left, record=record, rounds=rounds)[1]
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
    assert RR.check_document(E04, text=carried, record=record, rounds=rounds)[1]
    status = "Status: Verified under D-62 on 2026-12-09; " + RR.status_paragraph(full).split("2026-12-09; ", 1)[1]
    fp_text = re.sub(r"(?m)^Status: .*$", status, _read("docs/proofs/fp_modulus-up.md"), count=1)
    assert RR.parse_status(RR.status_paragraph(fp_text))["form"] == "final"
    assert RR.check_document(E04, text=carried, record=record, rounds=rounds,
                             documents={"fp_modulus-up": fp_text})[1] == []
