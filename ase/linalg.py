"""Tiny dependency-free linear algebra (dims here are ~16, so pure Python is fine)."""

import math


def zeros(n):
    return [0.0] * n


def matrix(rows, cols, rng, std):
    return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]


def matvec(m, v):
    return [sum(a * b for a, b in zip(row, v)) for row in m]


def add(*vs):
    return [sum(t) for t in zip(*vs)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def scale(v, s):
    return [x * s for x in v]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(v):
    return math.sqrt(dot(v, v))


def cosine(a, b):
    na, nb = norm(a), norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot(a, b) / (na * nb)


def tanh_vec(v):
    return [math.tanh(x) for x in v]


def spectral_radius(m, rng, iters=200):
    """Estimate |lambda_max| via growth rate of ||M^k v||^(1/k) (robust to complex pairs)."""
    v = [rng.gauss(0, 1) for _ in range(len(m))]
    log_growth = 0.0
    for _ in range(iters):
        v = matvec(m, v)
        n = norm(v)
        if n == 0.0:
            return 0.0
        log_growth += math.log(n)
        v = scale(v, 1.0 / n)
    return math.exp(log_growth / iters)


def solve(a, b):
    """Solve A x = b by Gaussian elimination with partial pivoting."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        if abs(m[col][col]) < 1e-12:
            continue
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        if abs(m[r][r]) < 1e-12:
            continue
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def lstsq(xs, ys, ridge=1e-3):
    """Ridge least squares. xs: n x p, ys: n x q. Returns W (p x q) with ys ~ xs @ W."""
    p, q = len(xs[0]), len(ys[0])
    xtx = [[sum(row[i] * row[j] for row in xs) + (ridge if i == j else 0.0)
            for j in range(p)] for i in range(p)]
    cols = []
    for k in range(q):
        xty = [sum(xr[i] * yr[k] for xr, yr in zip(xs, ys)) for i in range(p)]
        cols.append(solve(xtx, xty))
    return [[cols[k][i] for k in range(q)] for i in range(p)]
