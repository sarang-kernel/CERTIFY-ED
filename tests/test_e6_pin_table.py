"""The pin table of experiments/e6_pin_check.py names sites that exist on this tree.

An entry whose source line is gone is reported by the pin check as 'site moved' and not run; this test makes such an
entry fail in the suite, before the record is regenerated for a release (as the two eigenspace.py label entries did
when the label decision moved into _label_decision).
"""
import ast
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import e6_pin_check as E  # noqa: E402  (a plain import: a missing module fails the test instead of skipping it)


@pytest.mark.parametrize("entry", E.PINNED, ids=lambda e: f"{e[0]}:{e[2]}:{e[1][:40]}")
def test_every_pinned_site_resolves_on_this_tree(entry):
    mod, text, desc, nth, _tests, _ = entry
    src = E._source(mod)
    idx = E.resolve(mod, text, desc, nth, src)
    assert idx is not None, f"site moved: {mod} {desc} {text!r}"
    lines = src.splitlines()
    # one source line with this text: a copy of the line inserted before it would move the n-th site silently
    assert sum(line.strip() == text for line in lines) == 1, f"{mod}: {text!r} is not on exactly one line"


def test_every_named_pin_test_exists():
    """Each named test is a module-level function of its file (not a comment, a method or a nested function)."""
    defined = {}
    for *_, tests, _ in E.PINNED:
        for t in tests:
            path, name = t.split("::")
            if path not in defined:
                with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
                    tree = ast.parse(fh.read())
                defined[path] = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
            assert name.split("[")[0] in defined[path], t
