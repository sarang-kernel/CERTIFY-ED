"""The square of the Frobenius bound in enclosure._cluster_bound is a product, not a library power (3.3.1.dev0).

On the path with the BLAS Gram matrix, eta carries gamma_dot(n) ||X||_F^2 with ||X||_F^2 bounded by the square of
fro_upper(X), whose slack (1 + 5u)^2 covers the rounding of one product. A library power is covered only while it
is within about one ulp of the square; on the Windows workstation `x ** 2` differed from the correctly rounded square
by one ulp in 2 of 2000 random cases of the test below, while the product, an IEEE operation, is always correctly
rounded.
"""
import ast
import inspect
import math
import textwrap
from fractions import Fraction as F

import numpy as np

from certify_ed import enclosure
from certify_ed.fp import fro_upper


def test_the_cluster_bound_has_no_power_operator():
    tree = ast.parse(textwrap.dedent(inspect.getsource(enclosure._cluster_bound)))
    powers = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow)]
    assert not powers, [ast.unparse(n) for n in powers]


def _is_nearest(v, exact):
    d = abs(F(v) - exact)
    return all(abs(F(w) - exact) >= d for w in (math.nextafter(v, -math.inf), math.nextafter(v, math.inf)))


def test_the_product_is_the_correctly_rounded_square():
    rng = np.random.default_rng(20261128)
    for _ in range(2000):
        n, g = rng.integers(1, 40), rng.integers(1, 6)
        X = rng.standard_normal((n, g)) * 10.0 ** rng.integers(-150, 150)
        xf = float(fro_upper(X))
        assert _is_nearest(xf * xf, F(xf) ** 2)
