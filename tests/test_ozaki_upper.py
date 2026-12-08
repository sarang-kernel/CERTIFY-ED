"""D-03 (draft), Theorem R: the stored `upper` bounds the exact sum of the two norm bounds (rounded up since
2026-12-08; docs/proofs/D-03_ozaki_draft.md and its independent re-derivation)."""
from fractions import Fraction

import numpy as np

from certify_ed import ozaki


def test_upper_is_the_sum_of_the_norm_bounds_rounded_up(monkeypatch):
    # norm bounds 1 and 2^-54: their sum rounds to nearest down to 1, below the exact sum
    values = iter([1.0, 2.0 ** -54])
    monkeypatch.setattr(ozaki, "norm2_upper", lambda v: next(values))
    res = ozaki.ozaki_residual(np.diag([1.0, 2.0]), np.array([1.0]), np.array([[1.0], [0.0]]))
    assert Fraction(float(res.upper[0])) >= 1 + Fraction(1, 2 ** 54)
