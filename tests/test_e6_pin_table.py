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
E = pytest.importorskip("e6_pin_check")
from e6_mutation import describe, mutation_sites  # noqa: E402


@pytest.mark.parametrize("entry", E.PINNED, ids=lambda e: f"{e[0]}:{e[2]}:{e[1][:40]}")
def test_every_pinned_site_resolves_on_this_tree(entry):
    mod, text, desc, nth, _tests, _ = entry
    src = E._source(mod)
    idx = E.resolve(mod, text, desc, nth, src)
    assert idx is not None, f"site moved: {mod} {desc} {text!r}"
    kind, node = mutation_sites(ast.parse(src))[idx]
    assert describe(kind, node) == desc
    assert src.splitlines()[node.lineno - 1].strip() == text


def test_every_named_pin_test_exists():
    for *_, tests, _ in E.PINNED:
        for t in tests:
            path, name = t.split("::")
            with open(os.path.join(ROOT, path), encoding="utf-8") as fh:
                assert f"def {name.split('[')[0]}(" in fh.read(), t
