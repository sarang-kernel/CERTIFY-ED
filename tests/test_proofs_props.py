"""Pinning tests for the derivations in docs/proofs (D-59): Lemma 17, Propositions 14, 15, 16, and the status
lines / VERDICTS.md of all 17 derivation documents (independent re-derivation, D-12).

Each verification script exposes run(n_random, seed); the tests run it at reduced size (the documents record
the full runs) and pin the code facts the proofs rely on: the series argument range and the exp argument
guards of ivl.py, the rigorous modulus bound of correlations.py, the open-interval wording of the S8
statement. Negative controls show that the verification harnesses detect a false enclosure.
"""
import importlib.util
import math
import os
import re
from fractions import Fraction

import numpy as np
import pytest

from certify_ed import ivl
from certify_ed.correlations import combine_certified, modulus_upper
from certify_ed.thermo import thermodynamics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROOFS = os.path.join(ROOT, "docs", "proofs")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROOFS, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("script,n", [("verify_L17", 60), ("verify_P16", 4), ("verify_P14", 200), ("verify_P15", 40),
                                      ("verify_C06", 6), ("verify_C16", 10)])
def test_verification_scripts_report_zero_violations(script, n):
    pytest.importorskip("mpmath")
    if script == "verify_C16":
        pytest.importorskip("flint")
    r = _load(script).run(n, seed=1)
    assert r["violations"] == 0, r
    assert r["random_cases"] > 0 and r["adversarial_cases"] > 0


PROOF_DOCUMENTS = ("thm2_polar-factor", "thm2prime_eps-star", "cor5_pairing", "thm8_rho", "appA_model-shift",
                   "thm1_fp-accounting", "int05_underflow", "L17_dyadic_exp_ln", "P16_thermo_intervals",
                   "P14_degeneracy_bracketing", "P15_summed_bounds", "C06_truncated_thermodynamics", "C16_exact_bracket",
                   "C-03_entanglement", "C-04_correlation_lift", "E-04_parameter_intervals", "E-07_davis_kahan",
                   "E-05_variational", "E-03_generalized", "C-07_moments", "D-01_sparse-residual", "D-02_matrix-free")
ORIGINAL_SIX = ("L17_dyadic_exp_ln", "P14_degeneracy_bracketing", "P15_summed_bounds", "P16_thermo_intervals",
                "C06_truncated_thermodynamics", "C16_exact_bracket")
VERDICTS = ("AGREES", "AGREES-WITH-REMARKS", "GAP", "ERROR")
STATUS_RE = re.compile(r"independent re-derivation: done 2026-10-30 \(written before the original proof was read, "
                       r"not a human check; verdict ("
                       + "|".join(re.escape(v) for v in VERDICTS) + r"), docs/proofs/VERDICTS\.md\); "
                       r"Sarang's check \(D-12\): pending\.")



def _d62_status_line():
    spec = importlib.util.spec_from_file_location("run_record", os.path.join(ROOT, "tools", "run_record.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.FINAL


D62_FINAL = _d62_status_line()      # the status line of decision D-62 in the form the decision gives


def _without_d62_status(text):
    """The text on one line without the status lines of D-62 in full form, so that the word check below still finds
    the phrase anywhere else (tests/test_d62_records.py checks each such line against its evidence)."""
    return D62_FINAL.sub("", " ".join(text.split()))


@pytest.mark.parametrize("name", PROOF_DOCUMENTS)
def test_proof_documents_exist_with_the_six_sections(name):
    """Every derivation document has the six sections, the 'Derived on' / 'machine-checked' status, the
    independent re-derivation status line in the fixed format (one of the four verdicts, pointing at VERDICTS.md,
    Sarang's check still pending) and nowhere the word 'verified' for these results (D-12/D-59)."""
    text = open(os.path.join(PROOFS, name + ".md"), encoding="utf-8").read()
    for num, title in enumerate(("Statement", "Proof", "Where the code implements it", "Computational verification",
                                 "Analytic cross-check", "Status"), start=1):
        assert re.search(rf"^## {num}\.? {re.escape(title)}", text, flags=re.M), (name, title)
    assert "Derived on 20" in text
    assert "machine-checked (" in text or "machine-checked: NOT RUN" in text      # appA's status line may say NOT RUN
    status = text[text.index("Status", text.rindex("## 6")):]
    assert len(STATUS_RE.findall(status)) == 1, (name, status[-400:])
    assert "independent re-derivation: pending" not in text
    # the status section never calls these results 'verified'; the six D-59 documents nowhere in the text
    scope = text if name in ORIGINAL_SIX else status
    cleaned = _without_d62_status(scope).lower().replace("unverified", "").replace("not_verified", "")
    assert "verified" not in cleaned.replace("machine-checked", ""), name


def test_verdicts_table_lists_every_document_with_its_status_line_verdict():
    """docs/proofs/VERDICTS.md has one row per document and the verdict there matches the document's status line."""
    table = open(os.path.join(PROOFS, "VERDICTS.md"), encoding="utf-8").read()
    for name in PROOF_DOCUMENTS:
        text = open(os.path.join(PROOFS, name + ".md"), encoding="utf-8").read()
        verdict = STATUS_RE.search(text).group(1)
        rows = [line for line in table.splitlines() if line.startswith("|") and f"{name}.md" in line.split("|")[1]]
        assert len(rows) == 1, (name, rows)
        assert f"| {verdict} |" in rows[0], (name, verdict, rows[0])
    independent = os.path.join(PROOFS, "independent")
    for name in PROOF_DOCUMENTS:
        assert os.path.exists(os.path.join(independent, name + ".md")), name
        assert os.path.exists(os.path.join(independent, "adversarial_" + name + ".py")), name


def test_s4_quantum_numbers_document_has_the_format_and_its_independent_files():
    """docs/proofs/s4_quantum-numbers.md (2026-12-01): the six sections, the UNVERIFIED (D-12) marking, the status line
    with the independent re-derivation and its verdicts, Sarang's check pending, nowhere 'verified' in the status; the
    independent derivation, its adversarial script and run, and one VERDICTS.md row with the verdict GAP."""
    text = open(os.path.join(PROOFS, "s4_quantum-numbers.md"), encoding="utf-8").read()
    for num, title in enumerate(("Statement", "Proof", "Where the code implements it", "Computational verification",
                                 "Analytic cross-check", "Status"), start=1):
        assert re.search(rf"^## {num}\.? {re.escape(title)}", text, flags=re.M), title
    assert "**UNVERIFIED (D-12):**" in text and "machine-checked (" in text
    status = " ".join(text[text.index("Status", text.rindex("## 6")):].split())
    paragraphs = text[text.rindex("## 6"):].split("\n\n")
    assert paragraphs[1].startswith("Status: ")
    assert paragraphs[2].startswith("Derived on 2026-12-01; machine-checked (")
    assert ("independent re-derivation: done 2026-12-01 (written before the original proof was read, not a human "
            "check; verdict GAP on Lemma V") in status
    assert "docs/proofs/independent/s4_quantum-numbers.md, docs/proofs/VERDICTS.md)" in status
    assert "Sarang's check (D-12): pending." in status and "UNVERIFIED (D-12) until that check." in status
    cleaned = _without_d62_status(status).lower().replace("unverified", "").replace("machine-checked", "")
    assert "verified" not in cleaned
    independent = os.path.join(PROOFS, "independent")
    for f in ("s4_quantum-numbers.md", "adversarial_s4_quantum-numbers.py"):
        assert os.path.exists(os.path.join(independent, f)), f
    assert os.path.exists(os.path.join(PROOFS, "runs", "adversarial_s4_quantum-numbers.txt"))
    assert os.path.exists(os.path.join(PROOFS, "runs", "s4_quantum-numbers.txt"))
    table = open(os.path.join(PROOFS, "VERDICTS.md"), encoding="utf-8").read()
    rows = [line for line in table.splitlines() if line.startswith("| s4_quantum-numbers.md |")]
    assert len(rows) == 1 and "| GAP |" in rows[0]


def test_c12_labels_document_has_the_format_and_its_independent_files():
    """docs/proofs/c12_labels.md (2026-12-02): the six sections, the UNVERIFIED (D-12) marking, the status line
    with the independent re-derivation and its verdicts, Sarang's check pending, nowhere 'verified' in the status; the
    independent derivation, its adversarial script and run, and one VERDICTS.md row with the verdict GAP."""
    text = open(os.path.join(PROOFS, "c12_labels.md"), encoding="utf-8").read()
    for num, title in enumerate(("Statement", "Proof", "Where the code implements it", "Computational verification",
                                 "Analytic cross-check", "Status"), start=1):
        assert re.search(rf"^## {num}\.? {re.escape(title)}", text, flags=re.M), title
    assert "**UNVERIFIED (D-12):**" in text and "machine-checked (" in text
    status = " ".join(text[text.index("Status", text.rindex("## 6")):].split())
    paragraphs = text[text.rindex("## 6"):].split("\n\n")
    assert paragraphs[1].startswith("Status: ")
    assert paragraphs[2].startswith("Derived on 2026-12-02; machine-checked (")
    assert ("independent re-derivation: done 2026-12-02 (written before the original proof was read, not a human "
            "check; verdict GAP on Corollary C12") in status
    assert "docs/proofs/independent/c12_labels.md, docs/proofs/VERDICTS.md)" in status
    assert "Sarang's check (D-12): pending." in status and "UNVERIFIED (D-12) until that check." in status
    cleaned = _without_d62_status(status).lower().replace("unverified", "").replace("machine-checked", "")
    assert "verified" not in cleaned
    independent = os.path.join(PROOFS, "independent")
    for f in ("c12_labels.md", "adversarial_c12_labels.py"):
        assert os.path.exists(os.path.join(independent, f)), f
    assert os.path.exists(os.path.join(PROOFS, "runs", "adversarial_c12_labels.txt"))
    assert os.path.exists(os.path.join(PROOFS, "runs", "c12_labels.txt"))
    table = open(os.path.join(PROOFS, "VERDICTS.md"), encoding="utf-8").read()
    rows = [line for line in table.splitlines() if line.startswith("| c12_labels.md |")]
    assert len(rows) == 1 and "| GAP |" in rows[0]

def test_fp_modulus_up_document_has_the_format_and_its_independent_files():
    """docs/proofs/fp_modulus-up.md (2026-11-18): the six sections, the UNVERIFIED (D-12) marking, the status line
    ('Derived on', machine-checked, an independent re-derivation done on 2026-11-18 with its verdicts, Sarang's check
    pending), nowhere 'verified' in the status; the independent derivation and its adversarial script exist."""
    text = open(os.path.join(PROOFS, "fp_modulus-up.md"), encoding="utf-8").read()
    for num, title in enumerate(("Statement", "Proof", "Where the code implements it", "Computational verification",
                                 "Analytic cross-check", "Status"), start=1):
        assert re.search(rf"^## {num}\.? {re.escape(title)}", text, flags=re.M), title
    assert "**UNVERIFIED (D-12):**" in text and "machine-checked (" in text
    status = text[text.index("Status", text.rindex("## 6")):]
    paragraphs = text[text.rindex("## 6"):].split("\n\n")
    assert paragraphs[1].startswith("Status: ")
    assert paragraphs[2].startswith("Derived on 2026-11-18; machine-checked (")
    assert ("independent re-derivation: done 2026-11-18 (written before the original proof was read, not a human "
            "check; verdict AGREES on Lemma M and GAP on the corollary, docs/proofs/independent/fp_modulus-up.md, "
            "docs/proofs/VERDICTS.md)") in status
    assert "Sarang's check (D-12): pending." in status and "UNVERIFIED (D-12) until that check." in status
    cleaned = _without_d62_status(status).lower().replace("unverified", "").replace("machine-checked", "")
    assert "verified" not in cleaned
    independent = os.path.join(PROOFS, "independent")
    for f in ("fp_modulus-up.md", "adversarial_fp_modulus-up.py"):
        assert os.path.exists(os.path.join(independent, f)), f
    assert "UNVERIFIED (D-12)" in open(os.path.join(independent, "fp_modulus-up.md"), encoding="utf-8").read()


@pytest.mark.parametrize("name,verdict,date,first", [
    # the VERDICTS row carries the verdict of the fourth round (round 16): the premise of Corollary C12' rests on the
    # correction of Appendix A (2026-12-08), and the GAP of the third round is resolved
    ("labels_underflow", "AGREES-WITH-REMARKS", "2026-12-08", "verdict AGREES-WITH-REMARKS on Lemmas X, A, I, K and F"),
    ("moments_underflow", "GAP", "2026-12-08",
     "verdict GAP on Lemma M5, AGREES-WITH-REMARKS on Lemmas P, V, W and M1")])
def test_underflow_documents_have_the_format_and_their_independent_files(name, verdict, date, first):
    """docs/proofs/labels_underflow.md and moments_underflow.md (2026-12-03, amended 2026-12-08): the six sections, the
    UNVERIFIED (D-12) marking, the status line with the independent re-derivation and its verdicts, Sarang's check
    pending, nowhere 'verified' in the status; the verify script and its run, the independent derivation, its
    adversarial script and run, and one VERDICTS.md row with the verdict."""
    text = open(os.path.join(PROOFS, name + ".md"), encoding="utf-8").read()
    for num, title in enumerate(("Statement", "Proof", "Where the code implements it", "Computational verification",
                                 "Analytic cross-check", "Status"), start=1):
        assert re.search(rf"^## {num}\.? {re.escape(title)}", text, flags=re.M), title
    assert "**UNVERIFIED (D-12):**" in text and "machine-checked (" in text
    status = " ".join(text[text.index("Status", text.rindex("## 6")):].split())
    assert status.startswith("Status Derived on 2026-12-03, amended on 2026-12-08; machine-checked (")
    assert (f"independent re-derivation: done {date} (written before the original proof was read, not a human "
            f"check; {first}") in status
    assert f"docs/proofs/independent/{name}.md, docs/proofs/VERDICTS.md)" in status
    assert "Sarang's check (D-12): pending." in status and "UNVERIFIED (D-12) until that check." in status
    cleaned = status.lower().replace("unverified", "").replace("machine-checked", "")
    assert "verified" not in cleaned
    for f in (os.path.join("independent", name + ".md"), os.path.join("independent", f"adversarial_{name}.py"),
              f"verify_{name}.py", os.path.join("runs", f"{name}.txt"),
              os.path.join("runs", f"adversarial_{name}.txt")):
        assert os.path.exists(os.path.join(PROOFS, f)), f
    table = open(os.path.join(PROOFS, "VERDICTS.md"), encoding="utf-8").read()
    rows = [line for line in table.splitlines() if line.startswith(f"| {name}.md |")]
    assert len(rows) == 1 and f"| {verdict} |" in rows[0]


# ------------------------------------------------------------------------------------------- Lemma 17 pins
def test_atanh_series_argument_range_is_enforced():
    with pytest.raises(ValueError):
        ivl._atanh2_series(0, ivl._U_MAX + 1)
    assert ivl._U_MAX >= -((-ivl.ONE) // 3)          # ceil(ONE/3) is admitted (u_hi of ln at m -> 2)
    assert Fraction(ivl._U_MAX, ivl.ONE) <= Fraction(7, 20)


def test_exp_argument_guards():
    lo, hi = ivl.exp_interval(ivl.from_fraction(Fraction(-1001))).lo, ivl.exp_interval(ivl.from_fraction(Fraction(-1001))).hi
    assert lo == 0 and hi == 1                          # [0, 2^-PREC] encloses exp(-1001) ~ 1e-435
    with pytest.raises(OverflowError):
        ivl.exp_interval(ivl.from_fraction(Fraction((1 << 16) + 1)))
    e = ivl.exp_interval(ivl.from_fraction(Fraction(1 << 16)))      # the limit itself is formed
    assert e.lo > 0


def test_exp_of_ln_contains_the_argument():
    for z in (Fraction(1), Fraction(2), Fraction(7, 3), Fraction(2 * ivl.ONE - 1, ivl.ONE), Fraction(10) ** 30,
              Fraction(1, 10 ** 30)):
        Z = ivl.from_fraction(z)
        back = ivl.exp_interval(ivl.ln_interval(Z))
        lo, hi = back.fractions()
        assert lo <= z <= hi


# ------------------------------------------------------------------------------------------- Prop 15 pins
def test_modulus_upper_is_an_upper_bound_without_libm():
    for z in (3 + 4j, 0.6 + 0.8j, 1e-160 + 1j, 2.0 ** -501 + 1j, 1 + 0j, 0 + 1j, 1e153 + 1e153j, 5e-324 + 1j):
        m = modulus_upper(z)
        assert Fraction(m) ** 2 >= Fraction(z.real) ** 2 + Fraction(z.imag) ** 2
    assert modulus_upper(3 + 4j) <= 5 * (1 + 1e-14)


def test_combine_certified_bound_grows_with_m_and_covers_cancellation():
    val, b1 = combine_certified([1.0], [1.0], [0.0])
    val2, b2 = combine_certified([1.0] * 100, [1.0] * 100, [0.0] * 100)
    assert b2 > b1 > 0 and val == 1 and val2 == 100
    val, bound = combine_certified([1 + 1j, 1 - 1j, -2.0], [3.7, 3.7, 3.7], [0.0, 0.0, 0.0])
    assert abs(val) <= bound                           # exact cancellation: val is rounding noise inside the bound
    # the certified deviation dominates the rounding term for ordinary inputs
    val, bound = combine_certified([0.5, 0.5], [1.0, 2.0], [1e-10, 1e-10])
    assert 1e-10 <= bound <= 1e-10 * (1 + 1e-4)        # rounding term 2 gamma_4 * 1.5 ~ 1.3e-15


# ------------------------------------------------------------------------------------------- Prop 16 pins
def test_thermo_refuses_sub_grid_temperature():
    with pytest.raises(ZeroDivisionError):
        thermodynamics([{"lo": 0.0, "hi": 0.0, "count": 1}], [1e-300])


def test_thermo_harness_detects_a_false_enclosure():
    """Negative control of verify_P16: a spectrum with an eigenvalue outside the enclosure is outside the
    thermodynamic intervals at some temperature."""
    mp = pytest.importorskip("mpmath")
    v16 = _load("verify_P16")
    ivs = [{"lo": 0.0, "hi": 0.0, "count": 1}, {"lo": 1.0, "hi": 1.0, "count": 1}]
    res = thermodynamics(ivs, [0.3, 1.0])
    wrong = [0.0, 1.001]                               # the second eigenvalue is NOT in its interval
    hits = [v16._inside(row, *v16.exact_thermo(wrong, row["T"])) for row in res["rows"]]
    assert not all(hits)
    good = [0.0, 1.0]
    assert all(v16._inside(row, *v16.exact_thermo(good, row["T"])) for row in res["rows"])
    del mp


# ------------------------------------------------------------------------------------------- Prop 14 pins
def test_s8_statement_names_the_open_interval_and_the_proof():
    import scipy.sparse as sp
    from certify_ed.degeneracy import degeneracy_counts
    from certify_ed.enclosure import OperatorAdapter, enclose
    d = np.array([0.0, 1.0, 1.0, 2.5])
    A = sp.diags(d).tocsr()
    enc = enclose(OperatorAdapter(A), d, np.eye(4))
    r = degeneracy_counts(A, enc, [[1, 2]], method="dense")[0]
    assert r["status"] == "CERTIFIED" and "open interval (" in r["statement"]
    assert "docs/proofs/P14_degeneracy_bracketing.md" in r["statement"] and "UNVERIFIED" in r["statement"]
    lo, hi = r["bracket_inner"]
    assert int(np.sum((d > lo) & (d < hi))) == 2


def test_p14_harness_detects_a_wrong_count():
    """Negative control of verify_P14 part A: a count that is off by one violates (b) or (c)."""
    v14 = _load("verify_P14")
    lam = [Fraction(0), Fraction(1), Fraction(1), Fraction(3)]
    s_lo, s_hi, b = Fraction(1, 2), Fraction(2), Fraction(1, 100)
    nu_lo, nu_hi = 1, 3                                 # correct
    n_in = v14._in_open(lam, s_lo + b, s_hi - b)
    assert n_in <= nu_hi - nu_lo <= v14._in_closed(lam, s_lo - b, s_hi + b)
    assert not (n_in <= (nu_hi - 1) - nu_lo)            # an undercount breaks (b)
    assert math.isfinite(float(b))


@pytest.mark.parametrize("script,cases", [("verify_c12_labels", 8000), ("verify_s4_quantum-numbers", 4000)])
def test_the_label_verify_scripts_pass_at_reduced_size(script, cases, capsys):
    """verify_c12_labels.py and verify_s4_quantum-numbers.py at reduced size (the documents record the full runs):
    0 violations and every negative control detected."""
    assert _load(script).main(["--cases", str(cases), "--seed", "7"]) == 0
    assert capsys.readouterr().out.rstrip().endswith("OK")
