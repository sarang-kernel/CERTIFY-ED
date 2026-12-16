"""Tests of paper/regenerate_numbers.py: the sentence on the previous runs, the list of experiments, table values."""

import importlib.util
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "paper", "regenerate_numbers.py")

pytestmark = pytest.mark.skipif(not os.path.exists(PATH), reason="the paper folder is not in this checkout")


def _load():
    spec = importlib.util.spec_from_file_location("regenerate_numbers", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(tmp_path, name, version, e6_status):
    d = tmp_path / name
    d.mkdir()
    man = {"environment": {"certify_ed": version}, "steps": {"E6": {"status": e6_status}}}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    return str(d)


def _row(exp, path, cls):
    return {"experiment": exp, "path": path, "value_A": "", "value_B": "", "class": cls, "rel_diff": "", "note": ""}


def test_the_list_of_experiments_names_ranges():
    m = _load()
    assert m.exp_list(["e0", "e1", "e2", "e3", "e4", "e5", "e7", "e8", "e9", "e10"]) == "E0 to E5 and E7 to E10"
    assert m.exp_list(["e2", "e4", "e6"]) == "E2, E4 and E6"
    assert m.exp_list(["e6"]) == "E6"
    assert m.exp_list(["e1", "e2"]) == "E1 and E2"


def test_e6_is_taken_from_the_second_previous_run(tmp_path):
    m = _load()
    run = _run(tmp_path, "run_full_20261216", "3.4.1", "ok")
    prev = _run(tmp_path, "run_full_20261215", "3.4.0", "failed")
    prev_e6 = _run(tmp_path, "run_full_20261128", "3.3.0", "ok")
    rows = [
        _row("e0", "a.status", "same"),
        _row("e2", "b", "MISMATCH"),
        _row("e4", "c", "missing"),
        _row("e6", "baseline.status", "MISMATCH"),
    ]
    rows_e6 = [_row("e0", "a.status", "same"), _row("e6", "summary.score", "explained"), _row("e6", "x", "missing")]
    s, t, t6 = m.sentence(run, prev, prev_e6, rows, rows_e6, None)
    assert t["leaves"] == 3 and t["mismatch"] == 1 and t["missing"] == 1 and t["status"] == 1
    assert t6["leaves"] == 2 and t6["mismatch"] == 0 and t6["missing"] == 1
    assert "of version 3.4.0 (\\code{run\\_full\\_20261215})" in s
    assert "since E6 aborted in that run, the E6 record was compared with that of the 3.3.0 run" in s
    assert "records of E0, E2 and E4 as a mismatch (in E2)" in s
    assert "Outside E6, every status leaf of the two runs is the same (one leaf)." in s


def test_without_a_second_run_every_record_is_compared_with_the_first(tmp_path):
    m = _load()
    run = _run(tmp_path, "r2", "3.4.1", "ok")
    prev = _run(tmp_path, "r1", "3.4.0", "ok")
    rows = [_row("e6", "baseline.status", "MISMATCH"), _row("e1", "x.status", "same")]
    s, t, t6 = m.sentence(run, prev, None, rows, [], "docs/results/R.md")
    assert t6 is None and t["mismatch"] == 1 and t["status_differ"] == 1
    assert "Of the two status leaves of the two runs, one differs." in s
    assert s.endswith("(\\code{docs/results/R.md}).")


def test_table_values_are_plain_text():
    m = _load()
    assert m.plain("\\ensuremath{3.4\\times10^{-12}}") == "3.4e-12"
    assert m.plain("6\\,391") == "6,391"
    assert m.plain("run\\_full\\_20261216") == "run_full_20261216"
    assert m.plain("x" * 80).startswith("(text of 80 characters")


def test_a_note_is_appended_to_the_sentence(tmp_path):
    m = _load()
    run = _run(tmp_path, "r2", "3.4.1", "ok")
    prev = _run(tmp_path, "r1", "3.4.0", "ok")
    rows = [_row("e2", "a.summary", "MISMATCH")]
    s, t, t6 = m.sentence(run, prev, None, rows, [], None, "The mismatch of E2 is a  reason text.")
    assert s.endswith(" The mismatch of E2 is a reason text.")


def test_hand_kept_e6_counts_are_checked_against_the_record():
    m = _load()
    run_m = {"MutN": ("64", ""), "MutKilled": ("63", ""), "MutKilledPinTable": ("26", ""), "MutTimeouts": ("0", "")}
    hand = {
        "MutRecheckRun": "26",
        "MutRecheckKilled": "14",
        "MutRecheckSurvived": "12",
        "MutRecheckTimeouts": "0",
        "MutBehaviourKilled": "51",
        "MutBehaviourSurvived": "13",
        "MutBehaviourScore": "0.796875",
    }
    hand_m = {k: (v, "") for k, v in hand.items()}
    assert all(ok for _, ok in m.check_hand(run_m, hand_m)) and len(m.check_hand(run_m, hand_m)) == 5
    hand_m["MutBehaviourKilled"] = ("52", "")
    assert not all(ok for _, ok in m.check_hand(run_m, hand_m))
    assert m.check_hand(run_m, {}) == []


def test_a_rerun_time_out_counts_as_a_kill():
    m = _load()
    # E6 counts a time-out as killed: 63 recorded kills, one of them a time-out; one re-run mutant times out.
    run_m = {"MutN": ("64", ""), "MutKilled": ("63", ""), "MutKilledPinTable": ("26", ""), "MutTimeouts": ("1", "")}
    hand = {
        "MutRecheckRun": "26",
        "MutRecheckKilled": "13",
        "MutRecheckSurvived": "12",
        "MutRecheckTimeouts": "1",
        "MutBehaviourKilled": "51",
        "MutBehaviourSurvived": "13",
        "MutBehaviourScore": "0.796875",
    }
    hand_m = {k: (v, "") for k, v in hand.items()}
    assert all(ok for _, ok in m.check_hand(run_m, hand_m))
    hand_m["MutBehaviourSurvived"] = ("12", "")
    assert not all(ok for _, ok in m.check_hand(run_m, hand_m))


def test_hand_kept_e6_values_are_checked_against_the_rerun_record(tmp_path):
    m = _load()
    run = tmp_path / "run"
    (run / "e6_mutation_1").mkdir(parents=True)
    src = {"git_commit": "abc", "source_hash": "f00"}
    (run / "manifest.json").write_text(json.dumps({"git_commit": "abc", "source": src}), encoding="utf-8")
    pin = "tests/test_e6_pin_table.py::test_every_pinned_site_resolves_on_this_tree"
    mutants = [
        {"module": "fp.py", "site": 1, "line": 10, "mutation": "Add->Sub", "status": "killed", "first_failure": pin},
        {"module": "fp.py", "site": 2, "line": 20, "mutation": "Sub->Add", "status": "killed", "first_failure": pin},
        {"module": "a.py", "site": 3, "line": 30, "mutation": "Eq->NotEq", "status": "killed", "first_failure": "t"},
    ]
    (run / "e6_mutation_1" / "data.json").write_text(json.dumps({"mutants": mutants}), encoding="utf-8")
    results = [
        dict(mutants[0], status="killed", first_failure="tests/test_fp.py::test_sum"),
        dict(mutants[1], status="survived", first_failure=None),
    ]
    record = {"provenance": src, "killed": 1, "survived": 1, "timeouts": 0, "results": results}

    def write(rec):
        (tmp_path / "rec.json").write_text(json.dumps(rec), encoding="utf-8")

    write(record)
    hand = {"MutRecheckRun": "2", "MutRecheckKilled": "1", "MutRecheckSurvived": "1", "MutRecheckTimeouts": "0"}
    hand_m = {k: (v, "") for k, v in hand.items()}
    text = "% Survivors: fp.py:20\n% Record: rec.json\n"
    checks = m.check_record(str(run), hand_m, text, root=str(tmp_path))
    assert len(checks) == 6 and all(ok for _, ok in checks)
    checks = m.check_record(str(run), hand_m, text.replace("fp.py:20", "fp.py:10"), root=str(tmp_path))
    assert [ok for _, ok in checks] == [True, True, True, True, False, True]
    rep = {"same_status_for_all": True, "killed": 1, "survived": 1, "timeouts": 0}
    write(dict(record, repeated=rep))
    checks = m.check_record(str(run), hand_m, text, root=str(tmp_path))
    assert len(checks) == 7 and all(ok for _, ok in checks)
    write(dict(record, repeated=dict(rep, same_status_for_all=False)))
    assert not m.check_record(str(run), hand_m, text, root=str(tmp_path))[-1][1]
    write(dict(record, results=[dict(results[0], first_failure=None), results[1]]))
    assert not m.check_record(str(run), hand_m, text, root=str(tmp_path))[5][1]
    write(record)
    hand_m["MutRecheckKilled"] = ("2", "")
    assert not all(ok for _, ok in m.check_record(str(run), hand_m, text, root=str(tmp_path)))
    assert m.check_record(str(run), hand_m, "% no record\n", root=str(tmp_path)) == []
    assert m.check_record(str(run), hand_m, "% Record: gone.json\n", root=str(tmp_path))[0][1] is False


def test_the_modules_of_the_survivors_are_named_in_words():
    m = _load()
    mods = ["fp.py"] * 5 + ["certify.py"] * 3 + ["checker.py"] * 2 + ["spectrum.py", "compose.py"]
    rec = {"results": [{"module": x, "status": "survived"} for x in mods] + [{"module": "z.py", "status": "killed"}]}
    assert m.survivor_modules(rec) == (
        "five in \\code{fp.py}, three in \\code{certify.py}, two in \\code{checker.py} and one each in "
        "\\code{compose.py} and \\code{spectrum.py}"
    )
    assert m.survivor_modules({"results": [{"module": "a_b.py", "status": "survived"}]}) == "one in \\code{a\\_b.py}"


def test_the_record_of_a_run_macro_is_the_note_of_the_run(tmp_path, monkeypatch):
    m = _load()
    run = _run(tmp_path, "run_full_20261216", "3.4.1", "ok")
    files = {
        "TEX": "\\PrevRunComparison \\Foo \\Bar\n",
        "NUMBERS_RUN": (
            "\\newcommand{\\Foo}{1}  % E7 |E0 + 7.5|, rounded up\n\\newcommand{\\Bar}{2}\n% checks: 1 of 1 hold\n"
        ),
        "NUMBERS_MANUAL": "\\newcommand{\\PrevRunComparison}{Against the previous run.}\n",
        "NUMBERS_MD": (
            "| `\\PrevRunComparison` | 1 | comparison | (sentence) | kept record |\n"
            "| `\\Foo` | 1 | E7 | 1 | old note |\n"
            "| `\\Bar` | 1 | E8 | 2 | old record of Bar |\n"
        ),
    }
    for const, text in files.items():
        path = tmp_path / const.lower()
        path.write_text(text, encoding="utf-8")
        monkeypatch.setattr(m, const, str(path))
    monkeypatch.setattr(m, "NUMBERS_HAND", str(tmp_path / "absent.tex"))

    class Args:
        prev, prev_e6 = run, None

    t = {"mismatch": 0, "missing": 0, "leaves": 1}
    assert m.write_numbers_md(run, files["NUMBERS_RUN"], Args, t, None) == []
    rows = (tmp_path / "numbers_md").read_text(encoding="utf-8")
    assert "| `\\Foo` | 1 | E7 | 1 | E7 \\|E0 + 7.5\\|, rounded up |" in rows
    assert "| `\\Bar` | 1 | E8 | 2 | old record of Bar |" in rows
    assert "| `\\PrevRunComparison` | 1 | comparison | (sentence) | kept record |" in rows
