"""Helpers of experiments/make_numbers.py and make_numbers_apps.py that the v4 manuscript macros rely on.

The scripts run on import (they read a results directory), so the tests execute only their helper
prefix (everything above the first experiment section) in a namespace pointed at an empty directory.
"""
import glob
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
MARKERS = {"make_numbers.py": "# ============================================================== environment / provenance",
           "make_numbers_apps.py": "SKIPPED = []"}


def load_helpers(script, tmp_path):
    path = os.path.join(EXP, script)
    if not os.path.exists(path):
        pytest.skip(f"{script} not in this checkout")
    with open(path, encoding="utf-8") as f:
        src = f.read()
    marker = MARKERS[script]
    assert marker in src, f"{script}: helper prefix marker missing"
    prefix = src[: src.index(marker)]
    ns = {"__file__": path, "__name__": "helpers_under_test"}
    argv, env = sys.argv, dict(os.environ)
    sys.argv = [path, str(tmp_path / "paper")]
    os.environ["CERTIFY_RESULTS"] = str(tmp_path / "results")
    try:
        exec(compile(prefix, path, "exec"), ns)
    finally:
        sys.argv = argv
        os.environ.clear()
        os.environ.update(env)
    return ns


@pytest.fixture
def mn(tmp_path):
    return load_helpers("make_numbers.py", tmp_path)


@pytest.fixture
def ma(tmp_path):
    return load_helpers("make_numbers_apps.py", tmp_path)


# ---------------------------------------------------------------- make_numbers.py
def test_code_lines_skips_blanks_comments_and_docstrings(mn, tmp_path):
    p = tmp_path / "m.py"
    p.write_text('"""module doc\nsecond line"""\n'
                 '# a comment\n'
                 'import os  # trailing comment counts as code\n'
                 '\n'
                 'class C:\n'
                 '    """class doc"""\n'
                 '    def f(self):\n'
                 '        """f doc\n'
                 '        more"""\n'
                 '        s = """not a docstring:\n'
                 '        assigned"""\n'
                 '        return (1 +\n'
                 '                2)\n'
                 '\n'
                 '# end\n', encoding="utf-8")
    # import, class, def, s = (2 lines), return (2 lines) = 7
    assert mn["code_lines"](str(p)) == 7


def test_code_lines_on_the_exact_layer(mn):
    for f in ("checker.py", "exact_sectors.py"):
        path = os.path.join(ROOT, "certify_ed", f)
        n = mn["code_lines"](path)
        with open(path, encoding="utf-8") as fh:
            raw = sum(1 for line in fh if line.strip() and not line.strip().startswith("#"))
        assert 0 < n < raw          # docstrings are excluded, so strictly fewer than the non-blank non-comment lines


def test_parse_collected(mn):
    assert mn["parse_collected"]("tests/test_a.py::test_x\n\n510 tests collected in 14.09s\n") == 510
    assert mn["parse_collected"]("1 test collected in 0.1s") == 1
    assert mn["parse_collected"]("3/5 tests collected (2 deselected)") == 3
    assert mn["parse_collected"]("no tests collected") is None
    assert mn["parse_collected"]("") is None


def test_duplicate_macros(mn, tmp_path):
    a, b, c = tmp_path / "numbers.tex", tmp_path / "numbers_apps.tex", tmp_path / "numbers_todo.tex"
    a.write_text("\\newcommand{\\Alpha}{1}\n\\newcommand{\\Beta}{2}  % note\n", encoding="utf-8")
    b.write_text("\\providecommand{\\Alpha}{1}\n\\newcommand{\\Gamma}{3}\n\\newcommand{\\Beta}{2}\n", encoding="utf-8")
    c.write_text("% nothing\n", encoding="utf-8")
    assert mn["duplicate_macros"]([str(a), str(b), str(c)]) == {"Beta": ["numbers.tex", "numbers_apps.tex"]}
    b.write_text("\\providecommand{\\Alpha}{1}\n\\providecommand{\\Beta}{2}\n", encoding="utf-8")
    assert mn["duplicate_macros"]([str(a), str(b), str(c)]) == {}


@pytest.mark.parametrize("p1,p2,expect", [
    (True, True, False),      # F0: neither flags
    (True, False, True),      # P2 flags
    (False, True, True),      # P1 flags
    (False, False, True),     # both flag
    (True, None, None),       # F12: P2 not applicable, P1 passes -> no verdict
    (False, None, True),      # P2 not applicable but P1 flags
    (None, None, None),
])
def test_flagged_by_either(mn, p1, p2, expect):
    assert mn["flagged_by_either"]({"P1_residual_only": p1, "P2_recomputation": p2}) is expect


def test_macro_notes_are_single_line(mn):
    mn["macro"]("Foo", 3, note="first line\n   second   line")
    assert mn["MACROS"]["Foo"] == "3"
    assert mn["NOTES"]["Foo"] == "first line second line"
    mn["macro"]("Bar", "x")
    assert "Bar" not in mn["NOTES"]


# ---------------------------------------------------------------- make_numbers_apps.py
LOG = ("[  0.6s]   star: floating-point eta 0.1110430220 (published 0.1110430220)\n"
       "[  0.6s]   largest symmetry-adapted bordered blocks [70, 70, 42, 42] (unreduced max 70)  [0s]\n"
       "[  0.6s] star: eta <= 0.1110430220 (published 0.1110430220); criterion holds: True\n"
       "[184.3s]   decorated_square: floating-point eta 0.2203543174 (published 0.2203543174)\n"
       "[187.4s]   largest symmetry-adapted bordered blocks [4034, 4034, 3959, 3959] (unreduced max 8842)  [3s]\n")


def test_unreduced_block_from_log(ma):
    assert ma["unreduced_block"](LOG, "decorated_square") == 8842
    assert ma["unreduced_block"](LOG, "star") == 70
    assert ma["unreduced_block"](LOG, "cross") is None
    # a lattice whose block line is missing must not pick up the next lattice's number
    log = LOG.replace("[  0.6s]   largest symmetry-adapted bordered blocks [70, 70, 42, 42] (unreduced max 70)  [0s]\n", "")
    assert ma["unreduced_block"](log, "star") is None
    assert ma["unreduced_block"]("", "star") is None


def test_symveig_outside_count(ma):
    assert ma["symveig_outside_count"]("field (0.05) on the L = 6 chain, 58 of 64 true eigenvalues lie outside every") == (58, 64)
    assert ma["symveig_outside_count"]("nothing here") is None
    assert ma["symveig_outside_count"]("") is None


def test_symveig_audit_note_states_the_count(ma):
    path = os.path.join(ROOT, "docs", "symveig_audit.md")
    if not os.path.exists(path):
        pytest.skip("docs/symveig_audit.md not in this checkout")
    with open(path, encoding="utf-8") as f:
        r = ma["symveig_outside_count"](f.read())
    assert r is not None and r[1] == 64 and 0 < r[0] <= 64


def test_write_pending(ma, tmp_path):
    p = tmp_path / "numbers_todo.tex"
    ma["write_pending"](str(p), {"CrownOneNamedSectorB": "E9 named-sector step pending (B)",
                                 "CrownOneNamedSectorA": "E9 named-sector step pending (A)"})
    txt = p.read_text(encoding="utf-8")
    assert txt.startswith("% generated by experiments/make_numbers_apps.py")
    lines = [line for line in txt.splitlines() if not line.startswith("%")]
    assert lines == ["\\newcommand{\\CrownOneNamedSectorA}{\\todo{E9 named-sector step pending (A)}}",
                     "\\newcommand{\\CrownOneNamedSectorB}{\\todo{E9 named-sector step pending (B)}}"]
    ma["write_pending"](str(p), {})
    txt = p.read_text(encoding="utf-8")
    assert "\\newcommand" not in txt and "no pending macros" in txt


def test_pending_and_provide_bookkeeping(ma):
    ma["macro"]("FlintCVersion", "3.3.1", note="env", provide=True)
    ma["macro"]("CrownOneRingEzero", -8.5, note=" a  note ")
    ma["pending"]("CrownOneNamedSectorA", "E9 named-sector step pending\n(3.1.0 final run)")
    assert ma["PROVIDE"] == {"FlintCVersion"}
    assert ma["M"]["CrownOneRingEzero"] == "-8.5" and ma["NOTES"]["CrownOneRingEzero"] == "a note"
    assert ma["PENDING"] == {"CrownOneNamedSectorA": "E9 named-sector step pending (3.1.0 final run)"}


def test_literature_constants_are_marked(ma):
    lit = ma["LITERATURE"]
    assert set(lit) == {"CrownHalfReducedPaper", "CrownHalfHeadlinePaper"}
    for val, src in lit.values():
        assert src.startswith("literature:") and "arXiv:2601.07800" in src
        assert val.startswith("-0.5") and val.endswith(")")


def test_thin(ma):
    assert ma["thin"](51315) == "51\\,315" and ma["thin"](999) == "999" and ma["thin"](1116229) == "1\\,116\\,229"


_SECTION = """## Run run_full_X (3.3.0), record e6_mutation_X

Source `abc123`, tests `def456`; commit `0000000`. 64 mutants.

| id | site | site index | function | mutation | verdict | reading | test |
|---|---|---|---|---|---|---|---|
| 330-01 | `fp.py:543` | 601 | `f` | constant 3->4 | equivalent | V01 | none |
| 330-02 | `certify.py:849` | 212 | `g` | And->Or | soundness-relevant | V02 | `test_a`<br>`test_b` (test_e6_pins) |

After the table.

## Run run_full_Y (3.2.1), record e6_mutation_Y

Source `999`, tests not recorded here.
"""


def test_e6_verdict_table_reads_one_section(ma):
    head, rows = ma["e6_verdict_table"](_SECTION, "e6_mutation_X")
    assert head == {"version": "3.3.0", "source_hash": "abc123", "tests_hash": "def456"}
    assert [(r["id"], r["module"], r["line"], r["site"], r["mutation"], r["verdict"], r["tests"]) for r in rows] == [
        ("330-01", "fp.py", 543, 601, "constant 3->4", "equivalent", []),
        ("330-02", "certify.py", 849, 212, "And->Or", "soundness-relevant", ["test_a", "test_b"])]
    head, rows = ma["e6_verdict_table"](_SECTION, "e6_mutation_Y")
    assert head["tests_hash"] is None and rows == []
    assert ma["e6_verdict_table"](_SECTION, "e6_mutation_Z") is None


@pytest.mark.parametrize("record, n", [("e6_mutation_20261022_205005", 15), ("e6_mutation_20261105_154612", 18),
                                       ("e6_mutation_20261113_083548", 19), ("e6_mutation_20261128_074815", 10)])
def test_e6_verdicts_file_has_a_verdict_per_survivor(ma, record, n):
    """docs/results/E6_verdicts.md: one row per survivor of the run's 'needs inspection' class, each verdict one of the
    four classes, a test for every test gap and soundness-relevant row."""
    with open(os.path.join(ROOT, "docs", "results", "E6_verdicts.md"), encoding="utf-8") as f:
        head, rows = ma["e6_verdict_table"](f.read(), record)
    assert len(rows) == n and len({r["id"] for r in rows}) == n
    assert all(r["verdict"] in ma["E6_VERDICT_CLASSES"] for r in rows)
    assert all(r["tests"] for r in rows if r["verdict"] in ("test gap", "soundness-relevant"))
    defined = set()
    for path in glob.glob(os.path.join(ROOT, "tests", "*.py")):
        with open(path, encoding="utf-8") as f:
            defined |= set(re.findall(r"^def (test_\w+)", f.read(), re.M))
    assert {name for r in rows for name in r["tests"]} <= defined


def _pin(outcome="killed", named_failed=("tests/test_e6_verdicts.py::test_a",), survivors="3.3.0:849"):
    return {"mutants": [{"module": "certify.py", "survivors": survivors, "outcome": outcome,
                         "named_failed": list(named_failed)}]}


def test_e6_rows_closed_needs_a_failed_named_test(ma):
    _, rows = ma["e6_verdict_table"](_SECTION, "e6_mutation_X")
    closed = ma["e6_rows_closed"]
    assert [r["id"] for r in closed(rows, "3.3.0", _pin())] == ["330-02"]
    assert [r["id"] for r in closed(rows, "3.3.0", _pin(named_failed=("tests/x.py::test_b[1-False]",)))] == ["330-02"]
    assert closed(rows, "3.3.0", _pin(named_failed=("tests/test_e6_verdicts.py::test_other",))) == []
    assert closed(rows, "3.3.0", _pin(outcome="not killed")) == []
    assert closed(rows, "3.3.0", _pin(survivors="3.2.3:849")) == []
    assert closed(rows, "3.3.0", {}) == []


def test_e6_pin_record_current_compares_with_the_tree(ma):
    cur = ma["e6_pin_record_current"]
    tree = {"source_hash": "s1", "tests_hash": "t1"}
    pin = {"provenance": {"source_hash": "s1", "tests_hash": "t1", "source_dirty": False, "tests_dirty": False},
           "baseline": {"returncode": 0}}
    assert cur(pin, tree)
    assert not cur(pin, {"source_hash": "s2", "tests_hash": "t1"})
    assert not cur(pin, {"source_hash": "s1", "tests_hash": "t2"})
    assert not cur(dict(pin, provenance=dict(pin["provenance"], tests_dirty=True)), tree)
    assert not cur(dict(pin, provenance=dict(pin["provenance"], source_dirty=None)), tree)
    assert not cur(dict(pin, baseline={"returncode": 1}), tree)
    assert not cur({}, tree)


def _run_numbers_apps(tmp_path, manifest=None, e9=None):
    """make_numbers_apps.py on a results directory holding only the given manifest and E9 record: (return code,
    output lines, the text of numbers_todo.tex or '')."""
    res = tmp_path / "results"
    res.mkdir()
    if manifest is not None:
        (res / "manifest.json").write_text(json.dumps(manifest))
    if e9 is not None:                 # with the environment record of a clean run at the source of _RAN
        (res / "e9_pyrochlore_20261209_000000").mkdir()
        (res / "e9_pyrochlore_20261209_000000" / "data.json").write_text(json.dumps(e9))
        (res / "e9_pyrochlore_20261209_000000" / "environment.json").write_text(
            json.dumps({"source_hash": "0123456789abcdef", "source_dirty": False}))
    paper = tmp_path / "paper"
    p = subprocess.run([sys.executable, os.path.join(EXP, "make_numbers_apps.py"), str(paper)], cwd=ROOT,
                       env=dict(os.environ, CERTIFY_RESULTS=str(res)), capture_output=True, text=True)
    todo = paper / "numbers_todo.tex"
    return p.returncode, (p.stdout + p.stderr).splitlines(), todo.read_text() if todo.exists() else ""


_RAN = {"status": "ok", "returncode": 0, "seconds": 1.0, "source_hash": "0123456789abcdef", "script": "e1.py"}
_TESTS = {"returncode": 0, "summary": "1 passed in 1.0s"}


@pytest.mark.parametrize("mode", ["quick", "full"])
def test_the_steps_of_the_full_mode_are_skipped_in_a_quick_run_not_failed(tmp_path, mode):
    """A quick run (`certify-ed reproduce` without --full) skips E2, E4 and E5 with the reason 'full mode only'; the
    manifest checks of make_numbers_apps.py leave them out there, and fail on them in a full run (found in the dry run
    of the 3.4.0 evidence job, where the quick mode reported FAILED for a correct run)."""
    steps = {"tests": _TESTS, "E1": _RAN, "E2": {"status": "skipped", "reason": "full mode only"}}
    rc, out, _ = _run_numbers_apps(tmp_path, {"mode": mode, "steps": steps})
    failed = [line for line in out if line.startswith("CHECK FAILED run manifest")]
    if mode == "quick":
        assert failed == [] and rc == 0, out
    else:
        assert len(failed) == 2 and rc != 0


def test_a_step_skipped_for_another_reason_fails_a_quick_run(tmp_path):
    """Only the reason 'full mode only' is left out in a quick run (reviewer B, F21-3)."""
    steps = {"tests": _TESTS, "E1": _RAN, "E2": {"status": "skipped", "reason": "full mode only"},
             "E3": {"status": "skipped", "reason": "needs python-flint"}}
    rc, out, _ = _run_numbers_apps(tmp_path, {"mode": "quick", "steps": steps})
    assert "CHECK FAILED run manifest: every experiment step ok" in out and rc != 0


def _e9(mode, largest):
    """The E9 record of the quick dry run of the 3.4.0 evidence job (tests/fixtures/e9_quick_record.json), with its
    mode set (None: no mode key) and, if largest, the all-S~=2 class of the full landscape appended."""
    with open(os.path.join(ROOT, "tests", "fixtures", "e9_quick_record.json"), encoding="utf-8") as f:
        e9 = json.load(f)
    e9.pop("mode", None)
    if mode is not None:
        e9["mode"] = mode
    if largest:
        e9["spin1_landscape"]["classes"].append({"energy": -1.5, "pair_spins2": [4] * 6, "dim": 1116229,
                                                 "multiplicity": 1})
    return e9


_LARGEST = "E9 landscape: the largest class is the all-S~=2 class"


@pytest.mark.parametrize("manifest_mode, record_mode, largest, expected", [
    ("quick", "quick", False, "skipped"),      # the dry run itself
    (None, "quick", False, "skipped"),         # a quick record outside a run directory: its own mode decides
    ("quick", None, False, "skipped"),         # a record without a mode takes the manifest's
    ("quick", "full", True, "checked"),        # a full record is checked whatever the manifest says
    ("full", None, False, "failed"),           # a full run whose landscape lacks the largest class fails
    ("full", "quick", False, "inconsistent"),  # a quick E9 record in a full run fails (reviewer C, F37-C-3)
    (None, None, False, "failed"),             # as before outside a run directory
])
def test_the_largest_class_of_the_e9_landscape_is_skipped_only_for_a_quick_record(tmp_path, manifest_mode,
                                                                                  record_mode, largest, expected):
    """The quick mode of e9_pyrochlore.py evaluates the small classes only (33 of 92), which hold neither the
    minimising nor the largest class of the full scan, so the statements about them (a check and four macros) are
    skipped for a quick record and checked otherwise (reviewer B, F21-1 and F21-2; reviewer C, F37-C-1)."""
    steps = {"tests": _TESTS, "E9": dict(_RAN, script="e9_pyrochlore.py")}
    manifest = None if manifest_mode is None else {"mode": manifest_mode, "steps": steps}
    rc, out, todo = _run_numbers_apps(tmp_path, manifest, _e9(record_mode, largest))
    # every other check passes on this directory, so the failed checks are exactly those of the case (reviewer B,
    # F21-9: no other check may fire for a quick record)
    failed = [line for line in out if line.startswith("CHECK FAILED")]
    skipped = "skipped E9 landscape: the minimising and the largest class (full mode)" in out
    four = ("CrownOneLandscapeMin", "CrownOneMinClassDim", "CrownOneBigClassDim", "CrownOneBigClassAbove")
    pending = all(k in todo for k in four)
    if expected == "skipped":         # nothing of the landscape's minimum or largest class from the partial scan
        written = (tmp_path / "paper" / "numbers_apps.tex").read_text()
        assert skipped and pending and failed == [] and rc == 0, failed
        assert not any(f"\\newcommand{{\\{k}}}" in written for k in four)
    elif expected == "checked":
        written = (tmp_path / "paper" / "numbers_apps.tex").read_text()
        assert not skipped and not any(k in todo for k in four) and failed == [] and rc == 0, failed
        assert all(f"\\newcommand{{\\{k}}}" in written for k in four) and "1\\,116\\,229" in written
    elif expected == "inconsistent":
        assert skipped and pending and failed == ["CHECK FAILED E9 record of the full mode in a full run"] and rc != 0
    else:
        assert not skipped and failed == [f"CHECK FAILED {_LARGEST}"] and rc != 0, failed


def test_the_landscape_of_a_quick_record_must_be_sorted(tmp_path):
    """The sortedness check stays for a quick record, whose four macros stay pending (reviewer B, F21-8)."""
    e9 = _e9("quick", False)
    cls = e9["spin1_landscape"]["classes"]
    cls[0], cls[1] = cls[1], cls[0]
    rc, out, todo = _run_numbers_apps(tmp_path, {"mode": "quick", "steps": {"tests": _TESTS}}, e9)
    assert "CHECK FAILED E9 landscape: classes are sorted by energy" in out and rc != 0
    assert all(k in todo for k in ("CrownOneLandscapeMin", "CrownOneMinClassDim", "CrownOneBigClassDim",
                                    "CrownOneBigClassAbove"))


def test_an_aborted_e6_record_fails_a_check_not_the_script(tmp_path):
    """An E6 step that aborted (its unmutated suite failed in the copy, as in the 3.4.0 evidence run) leaves a record
    without a summary; make_numbers_apps.py reports a failed check naming the reason instead of stopping with a
    KeyError."""
    res = tmp_path / "results"
    e6 = res / "e6_mutation_20261215_232149"
    e6.mkdir(parents=True)
    (e6 / "data.json").write_text(json.dumps({"baseline": {"status": "killed", "seconds": 95.1},
                                              "_aborted": "SystemExit: baseline test run fails; aborting"}))
    (e6 / "environment.json").write_text(json.dumps({"source_hash": "0123456789abcdef", "source_dirty": False}))
    paper = tmp_path / "paper"
    p = subprocess.run([sys.executable, os.path.join(EXP, "make_numbers_apps.py"), str(paper)], cwd=ROOT,
                       env=dict(os.environ, CERTIFY_RESULTS=str(res)), capture_output=True, text=True)
    out = (p.stdout + p.stderr).splitlines()
    assert not any("KeyError" in line for line in out), out[-5:]
    assert any(line.startswith("CHECK FAILED E6 wrote its summary") and "baseline test run fails" in line
               for line in out), out[-5:]
    assert p.returncode != 0
