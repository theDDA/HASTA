"""Shift-invert inverse/RQI eigensolver for the per-l Numerov tridiagonal pencil.

Solves ``A_l x = E M x`` for the lowest (or deflated) eigenpair.  Array-module
generic: works on numpy or cupy arrays via ``cupy.get_array_module`` so unit
tests run on CPU.  The tridiagonal solve for ``(A - sigma*M)`` is injected via
``make_solver`` (scipy on CPU, cuSPARSE on GPU).

Reference: replaces the imaginary-time crawl in ground_state.find_initial_state.
"""
from __future__ import annotations


def _xp(a):
    try:
        import cupy
        return cupy.get_array_module(a)
    except Exception:  # pragma: no cover - cupy absent
        import numpy
        return numpy


def _tri_spmv(bands, x):
    dl, d, du = bands
    y = d * x
    y[1:] = y[1:] + dl[1:] * x[:-1]
    y[:-1] = y[:-1] + du[:-1] * x[1:]
    return y


def _norm(x, dr, xp):
    return xp.sqrt((xp.abs(x) ** 2).sum() * dr).real


def _inner(a, b, dr, xp):
    return (xp.conj(a) * b).sum() * dr


def _deflate(x, deflate, M_bands, xp):
    """M-orthogonalise ``x`` against converged eigenvectors.

    Generalized-eigenproblem eigenvectors of ``(A, M)`` are M-orthogonal
    (``u^H M v = 0``), not Euclidean-orthogonal, so deflation must use the
    M-inner product or it fails to remove the lower-state component for a
    non-trivial mass matrix.
    """
    for u in deflate:
        Mu = _tri_spmv(M_bands, u)
        ov = (xp.conj(u) * _tri_spmv(M_bands, x)).sum()
        nn = (xp.conj(u) * Mu).sum()
        if abs(nn) > 0.0:
            x = x - (ov / nn) * u
    return x


def _rayleigh(A_bands, M_bands, x, dr, xp):
    Ax = _tri_spmv(A_bands, x)
    Mx = _tri_spmv(M_bands, x)
    num = _inner(x, Ax, dr, xp)
    den = _inner(x, Mx, dr, xp)
    return (num / den).real


def _residual(A_bands, M_bands, x, E, dr, xp):
    Ax = _tri_spmv(A_bands, x)
    Mx = _tri_spmv(M_bands, x)
    r = Ax - E * Mx
    return _norm(r, dr, xp) / (abs(E) + 1e-300)


def lowest_eigenpair(
    A_bands, M_bands, *, sigma0, x0, dr, make_solver,
    deflate=(), tol=1e-11, maxiter=100, n_fixed=1, rqi=False,
    rqi_switch_res=1e-3,
):
    """Lowest (deflated) eigenpair of the tridiagonal pencil ``A x = E M x``.

    Args:
        A_bands, M_bands: ``(lower, diag, upper)`` tuples of 1-D arrays length
            Nr (numpy or cupy, complex).
        sigma0: initial shift (float); calibration passes ``-I_p``.
        x0: seed vector (length Nr), node-correct for the target state.
        dr: radial spacing for the Euclidean inner product.
        make_solver: ``(A_bands, M_bands, sigma) -> callable(rhs)->x`` solving
            ``(A - sigma*M) x = rhs``.
        deflate: converged lower eigenvectors to Euclidean-orthogonalise out.
        tol: eigen-residual tolerance ``||A x - E M x|| / |E|``.
        maxiter: iteration cap.
        n_fixed: minimum fixed-sigma inverse-iteration steps before RQI.
        rqi: enable Rayleigh-quotient iteration once the iterate is purified.
            DEFAULT False: on the non-symmetric Numerov pencil the cuSPARSE
            near-singular solve at the RQI shift stagnates the eigen-residual
            at ~1e-3 (hydrogen 1s). Fixed-shift inverse
            iteration from a good sigma0 (seed-Rayleigh / -I_p) converges to
            ~1e-13 in ~12 iterations and is far more robust. Only enable RQI
            when sigma0 is a poor estimate and the operator is well-conditioned.
        rqi_switch_res: when rqi is enabled, only switch to RQI once the
            eigen-residual drops below this (guards against RQI locking onto a
            neighbouring eigenpair before the vector is dominated by the target).

    Returns:
        ``(E: float, x, info: dict)`` with info keys ``n_iters``, ``residual``,
        ``sigma_final``, ``singular_hits``.
    """
    xp = _xp(x0)
    x = x0.astype(xp.complex128, copy=True)
    x = _deflate(x, deflate, M_bands, xp)
    x = x / _norm(x, dr, xp)

    sigma = complex(sigma0)
    solver = make_solver(A_bands, M_bands, sigma)
    E = _rayleigh(A_bands, M_bands, x, dr, xp)
    info = {"n_iters": 0, "residual": None, "sigma_final": float(sigma.real),
            "singular_hits": 0}

    for k in range(maxiter):
        Mx = _tri_spmv(M_bands, x)
        y = solver(Mx)
        ny = _norm(y, dr, xp)
        if not bool(xp.isfinite(ny)) or float(ny) == 0.0:
            info["singular_hits"] += 1
            break
        x = y / ny
        x = _deflate(x, deflate, M_bands, xp)
        x = x / _norm(x, dr, xp)
        E = _rayleigh(A_bands, M_bands, x, dr, xp)
        res = float(_residual(A_bands, M_bands, x, E, dr, xp))
        info.update(n_iters=k + 1, residual=res, sigma_final=float(E))
        if res < tol:
            break
        # Switch to Rayleigh-quotient shifts only once the iterate is close to
        # the target mode, so RQI cannot lock onto a neighbouring eigenpair.
        if rqi and (k + 1) >= n_fixed and res < rqi_switch_res:
            sigma = complex(E)
            solver = make_solver(A_bands, M_bands, sigma)

    return float(E), x, info
