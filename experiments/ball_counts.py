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


def count_below_block(A, s, block=32, tries=((256, 0), (2400, 0), (4800, 1))):
    """The number of eigenvalues below s of a real symmetric sparse or dense matrix A of dimension 10^3 to 10^4, or None.

    Haynsworth's additivity of the inertia: with A - s I = [[P, B^T], [B, C]] and P nonsingular, the number of negative
    eigenvalues is that of P plus that of C - B P^(-1) B^T. The blocks are matrices of balls (flint.arb_mat); the inertia
    of a pivot block P comes from _pivots, which also proves P nonsingular, and P^(-1) B^T from arb_mat.solve, which
    raises when it cannot prove that. No floating-point result enters. `tries`: (precision in bits, seed);
    without pivoting the balls widen from block to block, which more bits make up for, and a seed > 0 reorders the rows
    at random, which removes a singular leading block that the given order has."""
    import scipy.sparse as sp
    A0 = sp.csr_matrix(A)
    if np.iscomplexobj(A0) or (A0 != A0.T).nnz:
        raise ValueError("count_below_block: a real symmetric matrix is required")
    n = A0.shape[0]
    cuts = list(range(0, n, block)) + [n]
    m = len(cuts) - 1
    for prec, seed in tries:
        p = np.random.default_rng(seed).permutation(n) if seed else np.arange(n)
        A = A0[p][:, p].tocsr()
        old = flint.ctx.prec
        flint.ctx.prec = prec
        try:
            G = {}
            for i in range(m):
                strip = A[cuts[i]:cuts[i + 1]]
                for j in range(i + 1):
                    b = strip[:, cuts[j]:cuts[j + 1]]
                    if b.nnz or i == j:
                        G[i, j] = flint.arb_mat([[flint.arb(float(x)) for x in row] for row in b.toarray()])
                k = cuts[i + 1] - cuts[i]
                G[i, i] = G[i, i] - flint.arb_mat([[flint.arb(float(s)) if a == b else flint.arb(0) for b in range(k)]
                                                   for a in range(k)])
            neg = 0
            for k in range(m):
                P = G[k, k]
                c = _pivots_balls(P)
                if c is None:
                    break
                neg += c
                below = [i for i in range(k + 1, m) if (i, k) in G]
                half = {i: P.solve(G[i, k].transpose()) for i in below}             # P^(-1) B_i^T
                for a, j in enumerate(below):
                    for i in below[a:]:
                        U = G[i, k] * half[j]
                        G[i, j] = G[i, j] - U if (i, j) in G else -U
                for i in below:
                    del G[i, k]
                del G[k, k]
            else:
                return neg
        except ZeroDivisionError:
            pass
        finally:
            flint.ctx.prec = old
    return None


def reference_eigenvalue(A, x, lam, isolated, others_above, prec=256, steps=4):
    """A ball that holds the lowest eigenvalue of the real symmetric matrix A, far narrower than binary64 resolves.

    (lam, x) is an approximate eigenpair from any solver. x is refined by inverse iteration with binary64 solves and residuals in
    balls; then with theta = x^T A x / x^T x and r = ||A x - theta x|| / ||x||, both balls, Theorem 3 (Kato-Temple) gives
    theta - r^2/(b - theta) <= lambda_1 <= theta, where b = others_above is a lower bound on lambda_2: exactly one
    eigenvalue lies below `isolated` >= b; the caller establishes that with count_below_block. Returns an arb."""
    import scipy.linalg as la
    import scipy.sparse as sp
    M = sp.csr_matrix(A)
    n = M.shape[0]
    old = flint.ctx.prec
    flint.ctx.prec = prec
    try:
        ent = [[(int(j), flint.arb(float(v))) for j, v in zip(M.indices[M.indptr[i]:M.indptr[i + 1]],
                                                              M.data[M.indptr[i]:M.indptr[i + 1]])] for i in range(n)]
        z = np.asarray(x, dtype=float)
        # the bordered matrix [[A - lam I, z], [z^T, 0]] is well conditioned when lam is a simple eigenvalue
        lu = la.lu_factor(np.block([[M.toarray() - lam * np.eye(n), z[:, None]], [z[None, :], np.zeros((1, 1))]]))
        y = [flint.arb(float(v)) for v in z]
        for step in range(steps + 1):
            yy = sum((v * v for v in y), flint.arb(0))
            Ay = [sum((v * y[j] for j, v in row), flint.arb(0)) for row in ent]
            theta = sum((a * b for a, b in zip(y, Ay)), flint.arb(0)) / yy
            r = [a - theta * b for a, b in zip(Ay, y)]
            rr = sum((v * v for v in r), flint.arb(0)) / yy
            if step == steps:
                break
            sc = float(rr.upper().sqrt().upper()) or 1.0
            d = la.lu_solve(lu, np.concatenate([[float((v / sc).mid()) for v in r], [0.0]]))[:n]
            y = [(v - sc * float(e)).mid() for v, e in zip(y, d)]
        gap = flint.arb(float(others_above)) - theta
        if not (gap > 0 and theta < flint.arb(float(isolated)) and float(others_above) <= float(isolated)):
            raise ValueError("reference_eigenvalue: theta < others_above <= isolated does not hold")
        low = theta - rr / gap
        return low.union(theta)
    finally:
        flint.ctx.prec = old


def _pivots_balls(P):
    """The number of negative pivots of a symmetric arb_mat by L D L^T, or None when a pivot contains 0."""
    n = P.nrows()
    R = [[P[i, j] for j in range(i + 1)] for i in range(n)]
    neg = 0
    for k in range(n):
        d = R[k][k]
        if d.contains(0):
            return None
        neg += bool(d < 0)
        for i in range(k + 1, n):
            f = R[i][k] / d
            for j in range(k + 1, i + 1):
                R[i][j] = R[i][j] - f * R[j][k]
    return neg
