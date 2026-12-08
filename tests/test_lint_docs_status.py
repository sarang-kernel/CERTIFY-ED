"""The docs lint flags the claim word in prose and in code spans, except the bare word and the D-62 status name."""
import importlib.util
from pathlib import Path


def _lint():
    path = Path(__file__).resolve().parents[1] / "tools" / "lint_docs.py"
    spec = importlib.util.spec_from_file_location("lint_docs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.lint


def test_status_name_in_backticks_is_accepted():
    assert _lint()("A document gets the status `Verified under D-62` from three kinds of evidence.") == []


def test_claim_word_in_prose_is_rejected():
    for line in ("The bound is verified.", "Verified under D-62 on 8 December 2026.", "Human-verified under D-62.",
                 "The code is verified under D-62 on 8 December 2026."):
        assert [p[1] for p in _lint()(line)] == ["claim word: verified"], line


def test_claim_word_in_a_code_span_is_rejected_unless_it_is_the_status_name_or_the_word():
    lint = _lint()
    assert lint("The words `verified` and `proven` are not used.") == []
    for line in ("The bound is `Verified`.", "The code is `verified under D-62`.", "`Human-verified under D-62`"):
        assert [p[1] for p in lint(line)] == ["claim word in a code span"], line
