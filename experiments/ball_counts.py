"""Rigorous reference counts for E0: the number of eigenvalues of a stored Hermitian matrix below a shift.

A - s I = L D L^H is formed without pivoting in ball arithmetic (Arb, midpoint-radius, every rounding enclosed). When
every pivot is a ball that does not contain 0, the leading principal minors are nonzero, the factorization exists, and by
Sylvester's law of inertia the number of negative pivots is the number of eigenvalues below s. The entries of A and the
shift are taken as the exact binary numbers they are. A ball that contains 0 means that the precision is too small, that s
is an eigenvalue of A or that s is an eigenvalue of a leading principal submatrix: the precision is raised, the rows are reordered, and
the counts at the two neighbours of s are compared; if s is an eigenvalue of A nothing decides and the result is None. Nothing of certify_ed is used.
"""
import flint
import numpy as np


def _pivots(A, s, prec):
    n = A.shape[0]
    cplx = np.iscomplexobj(A)
    ball = flint.acb if cplx else flint.arb
    old = flint.ctx.prec
    flint.ctx.prec = prec
    try:
        shift = flint.arb(float(s))
        # rows of the lower triangle of the Schur complement; zeros are kept out so that sparse matrices stay cheap
        rows = [{j: (ball(complex(A[i, j])) if cplx else ball(float(A[i, j]))) for j in range(i + 1) if A[i, j] != 0}
                for i in range(n)]
        neg = 0
        for i in range(n):
            d = rows[i].get(i, ball(0))
            rows[i][i] = d - shift
        cols = [[] for _ in range(n)]
        for i in range(n):
            for j in rows[i]:
                if j < i:
                    cols[j].append(i)
        for k in range(n):
            d = rows[k][k].real if cplx else rows[k][k]
            if d.contains(0):
                return None
            neg += bool(d < 0)
            below = sorted(set(cols[k]))
            f = {i: rows[i][k] / d for i in below}
            for a, i in enumerate(below):
                ri = rows[i]
                for j in below[:a + 1]:
                    t = f[i] * (rows[j][k].conjugate() if cplx else rows[j][k])
                    if j in ri:
                        ri[j] = ri[j] - t
                    else:
                        ri[j] = -t
                        cols[j].append(i)
        return neg
    finally:
        flint.ctx.prec = old


def count_below(A, s, precisions=(128, 384, 1200), orders=3):
    """The number of eigenvalues of the Hermitian matrix A (its lower triangle, exact binary entries) below s, or None."""
    r = _count(A, s, precisions, orders)
    if r is None:                       # a singular leading minor for every order tried: the counts beside s may agree
        a = _count(A, np.nextafter(s, -np.inf), precisions, 1)
        b = _count(A, np.nextafter(s, np.inf), precisions, 1)
        r = a if a is not None and a == b else None
    return r


def _count(A, s, precisions, orders):
    A = np.asarray(A)
    if np.iscomplexobj(A) and not np.any(A.imag):
        A = A.real
    rng = np.random.default_rng(0)
    n = A.shape[0]
    for o in range(orders):
        p = np.arange(n) if o == 0 else rng.permutation(n)
        B = A[np.ix_(p, p)]
        for prec in precisions:
            r = _pivots(B, s, prec)
            if r is not None:
                return r
    return None
