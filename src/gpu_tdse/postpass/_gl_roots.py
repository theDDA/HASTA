"""Fast Gauss-Legendre roots and weights via njit+prange Newton iteration.

Used by the scheme-1 t-SURFF angular projection for exact quadrature in
``x = cos(theta)`` with ``N >= lmax+2`` nodes, needed up to ``lmax ~
3500`` where ``scipy.special.roots_legendre`` (banded-eigenvalue,
O(n^2) serial) is unusably slow.

Chebyshev-like asymptotic initial guess plus Newton iteration on the
3-term Legendre recurrence (O(n) per root, 3-5 iterations to machine
precision), parallelised with ``numba.prange`` over the non-negative
roots (the rest follow by symmetry). Matches scipy to ~1e-14 relative
for n <= 10k. Falls back to ``numpy.polynomial.legendre.leggauss`` when
numba is unavailable.

Returns ``(nodes, weights)`` with nodes ascending on ``[-1, 1]`` and
weights summing to 2.
"""
import threading

import numpy as np

try:
    from numba import njit, prange

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover - numba is a declared dependency
    _HAVE_NUMBA = False


_CACHE = {}
_CACHE_LOCK = threading.Lock()


if _HAVE_NUMBA:

    @njit(cache=True, fastmath=True, parallel=True)
    def _compute_legendre_nodes_weights(n):
        """Return (nodes, weights) for the nth Legendre polynomial.

        Nodes are on [-1, 1] sorted ascending; weights sum to 2.
        """
        x = np.empty(n, dtype=np.float64)
        w = np.empty(n, dtype=np.float64)
        half = n // 2
        n_f = float(n)

        if n % 2 == 1:
            x[half] = 0.0

        for k in prange(1, half + 1):
            theta = np.pi * (k - 0.25) / (n_f + 0.5)
            xk = np.cos(theta)

            Pn_prime = 1.0
            for _ in range(20):
                p0 = 1.0
                p1 = xk
                for j in range(1, n):
                    p2 = ((2.0 * j + 1.0) * xk * p1 - j * p0) / (j + 1.0)
                    p0 = p1
                    p1 = p2
                Pn_prime = n_f * (p0 - xk * p1) / (1.0 - xk * xk)
                dx = p1 / Pn_prime
                xk -= dx
                if abs(dx) < 1e-16:
                    break

            x[n - k] = xk
            x[k - 1] = -xk
            wk = 2.0 / ((1.0 - xk * xk) * Pn_prime * Pn_prime)
            w[n - k] = wk
            w[k - 1] = wk

        if n % 2 == 1:
            p0 = 1.0
            p1 = 0.0
            for j in range(1, n):
                p2 = (-j * p0) / (j + 1.0)
                p0 = p1
                p1 = p2
            Pn_prime = n_f * p0
            w[half] = 2.0 / (Pn_prime * Pn_prime)

        return x, w


def cached_roots_legendre(n):
    """Gauss-Legendre nodes/weights on [-1, 1], with module-level caching.

    Drop-in replacement for ``scipy.special.roots_legendre(n)`` /
    ``numpy.polynomial.legendre.leggauss(n)``. Returns ``(nodes, weights)``
    with nodes ascending on ``[-1, 1]`` and weights summing to 2. Thread-safe.
    """
    n = int(n)
    with _CACHE_LOCK:
        entry = _CACHE.get(n)
        if entry is not None:
            return entry
    if _HAVE_NUMBA:
        nodes, weights = _compute_legendre_nodes_weights(n)
        weights = weights * (2.0 / weights.sum())
    else:
        nodes, weights = np.polynomial.legendre.leggauss(n)
    with _CACHE_LOCK:
        _CACHE.setdefault(n, (nodes, weights))
        return _CACHE[n]
