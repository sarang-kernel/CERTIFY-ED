"""Tests of paper/make_paper_numbers.py: the outward rounding of printed bounds and the macro parser."""

import importlib.util
import os
import random
from fractions import Fraction

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "paper", "make_paper_numbers.py")

pytestmark = pytest.mark.skipif(not os.path.exists(PATH), reason="the paper folder is not in this checkout")


def _load():
    spec = importlib.util.spec_from_file_location("make_paper_numbers", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_directed_rounds_outward_at_the_printed_digit():
    m = _load()
    x = 4 * Fraction(0.11104302202338649)  # the star criterion of E10, an upper bound
    assert m.directed(x, 5, "up", fixed=True) == "0.44418"
    assert m.directed(x, 5, "down", fixed=True) == "0.44417"
    assert m.directed(-1.638023901605359, 7, "up", fixed=True) == "-1.6380239"
    assert m.directed(-1.638023901605359, 7, "down", fixed=True) == "-1.6380240"
    assert m.directed(Fraction(1, 3), 5, "up", fixed=True) == "0.33334"
    assert m.directed(9.9996, 4, "up") == "10.00"
    assert m.directed(0.5, 3, "up", fixed=True) == "0.500"


def test_directed_brackets_random_values():
    m = _load()
    rng = random.Random(20261203)
    for _ in range(400):
        x = rng.uniform(-1, 1) * 10.0 ** rng.randint(-20, 20)
        d = rng.randint(1, 8)
        up, down = Fraction(m.directed(x, d, "up")), Fraction(m.directed(x, d, "down"))
        assert down <= Fraction(x) <= up
        if up != down:
            unit = Fraction(10) ** (len(str(int(abs(up)))) - d) if abs(up) >= 1 else None
            if unit is not None:
                assert up - down <= unit


def test_sci_prints_the_exponent_of_the_rounded_value():
    m = _load()
    assert m.sci(4.2052889238651513e-14, 4, "down") == "\\ensuremath{4.205\\times10^{-14}}"
    assert m.sci(4.2052889238651513e-14, 4, "up") == "\\ensuremath{4.206\\times10^{-14}}"
    assert m.sci(9.996e-3, 2, "up") == "\\ensuremath{1.0\\times10^{-2}}"


def test_parse_macros_keeps_nested_braces_and_the_comment(tmp_path):
    m = _load()
    f = tmp_path / "numbers.tex"
    f.write_text(
        "% generated\n"
        "\\newcommand{\\VaBallW}{\\ensuremath{1.4\\times10^{-14}}}\n"
        "\\providecommand{\\CertifyEdVersion}{3.3.0}  % E6-E10 environment.json\n"
        "\\newcommand{\\CSthreeSquareStatus}{\\st{CERTIFIED}}\n",
        encoding="utf-8",
    )
    got = m.parse_macros(str(f))
    assert got["VaBallW"][0] == "\\ensuremath{1.4\\times10^{-14}}"
    assert got["CertifyEdVersion"] == ("3.3.0", "% E6-E10 environment.json")
    assert got["CSthreeSquareStatus"][0] == "\\st{CERTIFIED}"
    assert len(got) == 3


def test_an_aborted_e6_record_fails_a_check_not_the_script(tmp_path):
    """An E6 step that aborted (the 3.4.0 evidence run: its unmutated suite failed in the copy) leaves a record without a
    summary; the script reports a failed check that names the reason instead of stopping with a KeyError."""
    import json

    m = _load()
    run = tmp_path / "run_full_20261215"
    (run / "paper").mkdir(parents=True)
    (run / "paper" / "numbers.tex").write_text("\\newcommand{\\VaBallW}{1}\n", encoding="utf-8")
    steps = {"E6": {"status": "failed", "seconds": 97.0, "returncode": 1}}
    (run / "manifest.json").write_text(
        json.dumps(
            {
                "started": "2026-12-15T19:22:09",
                "finished": "2026-12-15T23:25:42",
                "environment": {"certify_ed": "3.4.0", "platform": "linux"},
                "steps": steps,
            }
        ),
        encoding="utf-8",
    )
    e6 = run / "e6_mutation_20261215_232149"
    e6.mkdir()
    (e6 / "data.json").write_text(
        json.dumps(
            {
                "sites_per_module": {"fp.py": 689},
                "baseline": {"status": "killed"},
                "_aborted": "SystemExit: baseline test run fails; aborting",
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "numbers_run.tex"
    assert m.main(str(run), str(out)) == 1
    text = out.read_text(encoding="utf-8")
    assert "% CHECK FAILED: E6 wrote its summary (the record says: SystemExit: baseline test run fails" in text
    assert "MutScoreExact" not in text
