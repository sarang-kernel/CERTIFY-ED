"""Outward rounding of printed numbers: decimal texts that lie on a given side of a binary64 number, compared exactly, so
that a printed interval contains what the stored one contains; and the downward quotient."""
from __future__ import annotations

import math
import re
from decimal import Decimal
from fractions import Fraction

import numpy as np

__all__ = ["div_down", "text_down", "text_interval", "text_toward", "text_up"]


def _outward(x: float, digits: int, direction: int, style: str) -> str:
    """The shortest decimal with at least `digits` digits (style 'g' or 'e') on the given side of the binary64 number
    x: direction +1, a decimal >= x; -1, a decimal <= x (compared exactly). At 17 digits the result can lie on the
    wrong side by less than one unit of the last digit; the neighbouring binary64 number is then printed."""
    x = float(x)
    if not math.isfinite(x):
        return f"{x}"
    target = Fraction(x)
    y = x
    for _ in range(4):
        text = f"{y:.{digits}{style}}"
        if (Fraction(text) - target) * direction >= 0:
            return text
        # one unit of the last printed digit further out: decimal arithmetic on the printed mantissa
        d = Decimal(text)
        exp = (d.adjusted() if d else -400) - (digits if style == "e" else digits - 1)
        z = d + direction * Decimal((0, (1,), exp))
        text = re.sub(r"e([+-])(\d)$", r"e\g<1>0\2", f"{z:.{digits}{style}}")     # the exponent as for a float
        if (Fraction(text) - target) * direction >= 0:
            return text
        y = math.nextafter(y, direction * math.inf)
    return repr(math.nextafter(x, direction * math.inf))


def text_down(x: float, digits: int = 15, style: str = "g") -> str:
    """A decimal text of x that is <= x: the lower end of a printed interval contains what the stored one contains."""
    return _outward(x, digits, -1, style)


def text_up(x: float, digits: int = 15, style: str = "g") -> str:
    """A decimal text of x that is >= x (the upper end of a printed interval, a printed bound)."""
    return _outward(x, digits, +1, style)


def text_toward(x: float, limit: float, digits: int = 15) -> str:
    """A decimal text of x on the side of `limit` and strictly before it (x itself, as repr, when no decimal of up to 17
    digits is): for a count that stays true while the end x moves towards `limit`, where the next enclosure begins."""
    x, limit = float(x), float(limit)
    if not (math.isfinite(x) and math.isfinite(limit)) or x == limit:
        return repr(x)
    direction = 1 if limit > x else -1
    for d in (digits, 15, 17):
        text = _outward(x, d, direction, "g")
        if (Fraction(limit) - Fraction(text)) * direction > 0:
            return text
    return repr(x)


def text_interval(lo: float, hi: float, digits: int = 15) -> str:
    """'[lo, hi]' with the lower end rounded down and the upper end rounded up in decimal."""
    return f"[{text_down(lo, digits)}, {text_up(hi, digits)}]"


def div_down(a, b):
    """Lower bound on the exact a / b (b != 0)."""
    return np.nextafter(np.divide(a, b), -np.inf)
