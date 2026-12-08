"""The docs lint accepts the status phrase of decision D-62 and still rejects a bare claim word."""
import importlib.util
from pathlib import Path


def _lint():
    path = Path(__file__).resolve().parents[1] / "tools" / "lint_docs.py"
    spec = importlib.util.spec_from_file_location("lint_docs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.lint


def test_defined_status_phrase_is_accepted():
    assert _lint()("Status: Verified under D-62 on 9 December 2026.") == []


def test_bare_claim_word_is_still_rejected():
    probs = _lint()("The bound is verified.")
    assert [p[1] for p in probs] == ["claim word: verified"]


def test_phrase_does_not_hide_a_second_claim():
    probs = _lint()("Verified under D-62, and the rest is verified too.")
    assert [p[1] for p in probs] == ["claim word: verified"]
