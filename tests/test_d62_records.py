"""The records of the proof-gap track of 3.4.0 (branch docs/d62-proofs): the ten GAP and ERROR rows of
docs/proofs/VERDICTS.md carry their resolution and the verdict of its re-derivation, and C-07b and D-03 have rows,
independent re-derivations, adversarial scripts and run records."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROOFS = os.path.join(ROOT, "docs", "proofs")


def _rows():
    with open(os.path.join(PROOFS, "VERDICTS.md"), encoding="utf-8") as fh:
        return [line for line in fh.read().splitlines() if line.startswith("| ") and ".md |" in line]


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
        with open(os.path.join(PROOFS, "independent", doc + ".md"), encoding="utf-8") as fh:
            text = fh.read()
        assert "UNVERIFIED (D-12)" in text and "## Comparison with section 2" in text


D62_STATUS = re.compile(r"Status: Verified under D-62 on 2026-12-08 \(machine check: "
                        r"docs/proofs/runs/(\S+); independent re-derivation: VERDICTS\.md row (\S+), [^;]+; "
                        r"review: round 17\)\. None of these is a re-derivation by an author\.")


def test_changed_documents_carry_the_d62_status():
    """Every derivation document changed on the branch states its status in the form of D-62 (legs (1) and (2) named,
    the run record and the VERDICTS row exist), or keeps UNVERIFIED (D-12) and names the missing leg."""
    verified = ["C-04_correlation_lift", "C-07b_spectral_bounds", "D-02_matrix-free", "D-03_ozaki_draft",
                "E-04_parameter_intervals", "E-05_variational", "E-07_davis_kahan", "fp_modulus-up", "int05_underflow",
                "s4_quantum-numbers", "thm1_fp-accounting"]
    rows = _rows()
    for doc in verified + ["c12_labels"]:
        with open(os.path.join(PROOFS, doc + ".md"), encoding="utf-8") as fh:
            text = " ".join(fh.read().split())
        found = D62_STATUS.findall(text)
        if doc == "c12_labels":
            assert not found and "Status: UNVERIFIED (D-12). Leg (2) of D-62 is missing:" in text, doc
            continue
        assert len(found) == 1, doc
        run, row = found[0]
        assert row == doc and [r for r in rows if r.startswith("| " + doc + ".md |")], doc
        with open(os.path.join(PROOFS, "runs", run), encoding="utf-8") as fh:
            record = fh.read()
        assert "at 19dd855" in record.splitlines()[0] and "control" in record.lower(), (doc, run)
