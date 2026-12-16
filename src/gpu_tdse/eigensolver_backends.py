"""GPU tridiagonal shift-invert solver for the ground-state eigensolver.

Solves ``(A - sigma*M) x = rhs`` for the Numerov tridiagonal pencil.
"""
from __future__ import annotations



def _shifted_bands(A_bands, M_bands, sigma):
    (dlA, dA, duA) = A_bands
    (dlM, dM, duM) = M_bands
    return (dlA - sigma * dlM, dA - sigma * dM, duA - sigma * duM)


def cusparse_make_solver(A_bands, M_bands, sigma):
    """GPU shift-invert solver via cuSPARSE zgtsv2StridedBatch (batch of 1).

    ``A_bands`` / ``M_bands`` are cupy 1-D arrays length Nr; ``rhs`` is a cupy
    1-D array length Nr.  Reuses TriDiagonalPreconditioner (factor-once).
    """
    import cupy as cp
    from gpu_tdse.propagator.precond_tridiag import TriDiagonalPreconditioner

    dl, d, du = _shifted_bands(A_bands, M_bands, sigma)
    lower = cp.ascontiguousarray(dl.astype(cp.complex128)[None, :])
    diag = cp.ascontiguousarray(d.astype(cp.complex128)[None, :])
    upper = cp.ascontiguousarray(du.astype(cp.complex128)[None, :])
    pre = TriDiagonalPreconditioner(lower, diag, upper)

    def solve(rhs):
        b = cp.ascontiguousarray(rhs.astype(cp.complex128)[None, :])
        return pre.apply(b)[0]

    return solve
