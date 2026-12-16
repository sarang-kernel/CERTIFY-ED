"""E6 removes its repository copies whatever happens (experiments/e6_mutation.py).

Up to 3.2.3 the per-worker copies (mut<w>_* next to the repository) were deleted only after a complete run, with
shutil.rmtree(ignore_errors=True). A run whose baseline failed (SystemExit) kept them, and on Windows the read-only
object files of the git repository that a test creates inside each copy were silently kept even after a complete run.
"""
import os
import stat
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
sys.path.insert(0, EXP)

import e6_mutation as e6  # noqa: E402


def _read_only_tree(base):
    """A small tree shaped like a git repository whose object file is read-only, as git leaves it."""
    obj = os.path.join(base, ".git", "objects", "ab")
    os.makedirs(obj)
    path = os.path.join(obj, "cdef0123")
    with open(path, "wb") as fh:
        fh.write(b"x")
    os.chmod(path, stat.S_IREAD)
    os.chmod(obj, stat.S_IREAD | stat.S_IEXEC | stat.S_IWRITE)
    return path


def test_remove_tree_deletes_read_only_files(tmp_path):
    d = tmp_path / "mut0_abc"
    _read_only_tree(str(d))
    assert e6._remove_tree(str(d))
    assert not d.exists()


def test_handler_retries_removals_only(tmp_path, monkeypatch):
    """The rmtree handler retries a failed removal after setting the permission bits; any other failed call is left
    alone, and an error of the retry does not propagate."""
    f = tmp_path / "f"
    f.write_bytes(b"x")
    os.chmod(f, stat.S_IREAD)
    seen = []
    e6._force_writable(lambda p: seen.append(p), str(f), None)        # e.g. os.scandir: not retried
    assert seen == [] and f.exists() and not stat.S_IMODE(os.stat(f).st_mode) & stat.S_IWRITE
    e6._force_writable(os.unlink, str(f), None)
    assert not f.exists()
    d = tmp_path / "d"
    d.mkdir()
    e6._force_writable(os.rmdir, str(d), None)
    assert not d.exists()
    g = tmp_path / "g"
    g.write_bytes(b"x")

    def refuse(*_args):
        raise ValueError("refused")

    monkeypatch.setattr(e6.os, "chmod", refuse)
    e6._force_writable(os.unlink, str(g), None)                         # does not raise
    assert g.exists()


def test_remove_tree_of_a_missing_path_is_true(tmp_path):
    assert e6._remove_tree(str(tmp_path / "absent"))


def test_remove_copies_reports_what_is_left(tmp_path, monkeypatch):
    a, b = tmp_path / "mut0_a", tmp_path / "mut1_b"
    a.mkdir()
    b.mkdir()
    real = e6._remove_tree
    monkeypatch.setattr(e6, "_remove_tree", lambda p: False if p == str(b) else real(p))
    assert e6._remove_copies([str(a), str(b)]) == [str(b)]
    assert not a.exists()


def test_copies_are_removed_when_the_baseline_fails(tmp_path, monkeypatch):
    copy_dir = tmp_path / "copies"
    copy_dir.mkdir()
    monkeypatch.setenv("CERTIFY_ED_E6_COPY_DIR", str(copy_dir))
    monkeypatch.setenv("CERTIFY_RESULTS", str(tmp_path / "results"))
    monkeypatch.setattr(e6, "_tracked_files", lambda: ["pyproject.toml"])
    seen = []

    def failing_baseline(workdir, timeout):
        seen.append(workdir)
        _read_only_tree(workdir)   # a test inside the copy made a git repository
        return "killed", "tests/test_x.py::test_y", 0.0

    monkeypatch.setattr(e6, "run_tests", failing_baseline)
    monkeypatch.setattr(sys, "argv", ["e6_mutation.py", "1", "2"])
    with pytest.raises(SystemExit):
        e6.main()
    assert len(seen) == 1
    assert os.path.basename(seen[0]).startswith("mut0_")
    assert list(copy_dir.iterdir()) == []


def test_handler_does_not_chmod_a_link_target(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"x")
    os.chmod(target, stat.S_IREAD)
    link = tmp_path / "link"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        pytest.skip("symbolic links are not available here")
    e6._force_writable(os.unlink, str(link), None)
    assert not os.path.lexists(link)
    assert not stat.S_IMODE(os.stat(target).st_mode) & stat.S_IWRITE      # the target keeps its mode
    os.chmod(target, stat.S_IWRITE | stat.S_IREAD)


class _Done:
    def __init__(self, returncode, stdout):
        self.returncode, self.stdout = returncode, stdout


def test_run_tests_leaves_out_the_tests_that_read_source_text(monkeypatch, tmp_path):
    """A mutant is written back by ast.unparse, which reformats its module; the site check of the pin table then fails
    for every mutant of a module with a pinned site. E6 leaves that file out (26 of the 63 kills of the 3.4.1 run)."""
    calls = []

    def fake_run(args, **kw):
        calls.append(args)
        return outputs.pop(0)

    outputs = [_Done(1, "ERROR\n"),       # an error outside a test: the line is named as it stands
               _Done(1, "FAILED\nFAILED tests/test_x.py::test_y - AssertionError\n")]   # printed output first
    monkeypatch.setattr(e6.subprocess, "run", fake_run)
    status, first, _ = e6.run_tests(str(tmp_path), 10)
    assert "--ignore=tests/test_e6_pin_table.py" in calls[0]
    assert (status, first) == ("killed", "ERROR")
    assert e6.run_tests(str(tmp_path), 10)[:2] == ("killed", "tests/test_x.py::test_y")


def test_baseline_runs_on_the_unparsed_targets(monkeypatch, tmp_path):
    """The baseline sees the target modules as E6 writes a mutant's module (ast.unparse, unmutated), so that a test that
    depends on the formatting of the source fails the baseline instead of killing every mutant; afterwards the copy
    holds the tracked text again."""
    copy_dir = tmp_path / "copies"
    copy_dir.mkdir()
    monkeypatch.setenv("CERTIFY_ED_E6_COPY_DIR", str(copy_dir))
    monkeypatch.setenv("CERTIFY_RESULTS", str(tmp_path / "results"))     # the record of the aborted run goes there
    monkeypatch.setattr(e6, "_tracked_files", lambda: ["certify_ed/" + f for f in e6.TARGETS])
    seen = {}

    def baseline(workdir, timeout):
        for f in e6.TARGETS:
            with open(os.path.join(workdir, "certify_ed", f), encoding="utf-8") as fh:
                seen[f] = fh.read()
        seen["dir"] = workdir
        return "killed", "tests/test_x.py::test_y", 0.0

    monkeypatch.setattr(e6, "run_tests", baseline)
    monkeypatch.setattr(e6, "_remove_copies", lambda copies: [])          # keep the copy to look at it afterwards
    monkeypatch.setattr(sys, "argv", ["e6_mutation.py", "1", "1"])
    with pytest.raises(SystemExit):
        e6.main()
    pkg = os.path.join(ROOT, "certify_ed")
    for f in e6.TARGETS:
        with open(os.path.join(pkg, f), encoding="utf-8") as fh:
            tracked = fh.read()
        assert seen[f] == e6.ast.unparse(e6.ast.parse(tracked)), f
        with open(os.path.join(seen["dir"], "certify_ed", f), encoding="utf-8") as fh:
            assert fh.read() == tracked, f
